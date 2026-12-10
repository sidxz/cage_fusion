"""End-to-end check of the model service's routes, with the model stubbed out.

Needs only fastapi, pandas and python-calamine, not torch:

    python cage_fusion/tests/test_web.py
"""
import io
import pathlib
import sys
import types
import numpy as np
import pandas as pd

ROOT = str(pathlib.Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT)

# The package __init__ imports torch, which is not installed here. Register the
# package shells by hand so only the router and its tabular helper are executed.
for name, path in [("cage_fusion", f"{ROOT}/cage_fusion"),
                   ("cage_fusion.api", f"{ROOT}/cage_fusion/api")]:
    mod = types.ModuleType(name)
    mod.__path__ = [path]
    sys.modules[name] = mod

# --- stub the heavy model so the router imports without torch -------------
TASKS = ["aggregator", "luciferase_inhibitor", "reactive", "promiscuous"]
THRESH = [0.8158, 0.9, 0.9, 0.9]


class FakePredictor:
    def __init__(self, checkpoint_dir=None, model_file_name=None):
        self.ready = True
        self.tasks = TASKS
        self.best_thresholds = np.array(THRESH)
        self.device = "cpu"

    def predict(self, input_df, batch_size=None, plot_all_attention=False,
                attn_plot_dir=None, highlight_red=True, highlight_blue=False):
        FakePredictor.last_batch_size = batch_size
        if plot_all_attention:
            assert attn_plot_dir, "attention needs a directory"
            import os
            os.makedirs(attn_plot_dir, exist_ok=True)   # the real predictor writes here
        # "CCO" stands in for an invalid SMILES: dropped, as the featurizer does.
        keep = [i for i, s in enumerate(input_df["SMILES"]) if s != "BAD"]
        out = pd.DataFrame({
            "Original Index": keep,
            "Id": [input_df["Id"][i] for i in keep],
            "SMILES": [input_df["SMILES"][i] for i in keep],
        })
        for j, t in enumerate(TASKS):
            out[t] = [0.95 if (i + j) % 4 == 0 else 0.1 for i in keep]
            out[f"pred_class_{t}"] = (out[t] > THRESH[j]).astype(int)
        out["top_tokens"] = ""
        if plot_all_attention:
            for col in ["atom_total_contrib_base64", "overall_contrib_base64",
                        "prompt_atn_image_base64", "attention_summary_image_base64"]:
                out[col] = "iVBORw0KGgo="
        return out


stub = types.ModuleType("cage_fusion.api.predict_service")
stub.CAGEFusionPredictor = FakePredictor
sys.modules["cage_fusion.api.predict_service"] = stub

import os
import tempfile
os.environ["PRED_RES_ROOT_DIR"] = tempfile.mkdtemp(prefix="cage-fusion-test-")

from fastapi.testclient import TestClient
from cage_fusion.api import fast_router

API = "/cage-fusion-api"
ok = 0


def check(name, cond, detail=""):
    global ok
    assert cond, f"{name} FAILED {detail}"
    ok += 1
    print(f"  ok  {name}")


with TestClient(fast_router.app) as c:
    # --- the model service serves no page: it is shared with clients that have no UI,
    # and the page lives only in the nginx image (ui/)
    r = c.get("/")
    check("no page on the model API", r.status_code == 404, r.status_code)
    check("no page route registered",
          not any(getattr(route, "path", None) == "/" for route in fast_router.app.routes),
          [getattr(x, "path", x) for x in fast_router.app.routes])
    check("no static dir shipped",
          not (pathlib.Path(ROOT) / "cage_fusion" / "api" / "static").exists())

    # --- health carries the per-class thresholds the page draws
    h = c.get(f"{API}/health").json()
    check("health thresholds", h["thresholds"] == THRESH, h.get("thresholds"))
    check("health tasks", h["tasks"] == TASKS)
    check("health limits", h["max_items"] == 1000 and h["max_smiles_length"] == 600)

    # --- CSV upload: columns guessed
    csv = b"Compound_ID,Vendor,Canonical_SMILES\nX-1,Enamine,CC(=O)Oc1ccccc1C(=O)O\nX-2,ChemDiv,CCO\n"
    p = c.post(f"{API}/parse", files={"file": ("hits.csv", csv, "text/csv")}).json()
    check("parse columns", p["smiles_column"] == "Canonical_SMILES" and p["id_column"] == "Compound_ID", p)
    check("parse rows", p["n_rows"] == 2 and p["rows"][0]["Vendor"] == "Enamine")

    # --- Excel upload through the calamine engine
    buf = io.BytesIO()
    pd.DataFrame({"Compound_ID": ["A", "B"], "SMILES": ["CCO", "c1ccccc1"]}).to_excel(buf, index=False)
    x = c.post(f"{API}/parse", files={"file": ("s.xlsx", buf.getvalue(),
               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    check("xlsx parsed", x.status_code == 200 and x.json()["n_rows"] == 2, x.text[:200])

    # --- a bad file is refused with a message, not a 500
    bad = c.post(f"{API}/parse", files={"file": ("x.csv", b"", "text/csv")})
    check("empty file refused", bad.status_code == 400 and "detail" in bad.json(), bad.text[:120])

    # --- predict: thresholds echoed, invalid rows dropped by index
    body = {"items": [{"id": "A", "smiles": "CCO"}, {"id": "B", "smiles": "BAD"},
                      {"id": "C", "smiles": "c1ccccc1"}]}
    pr = c.post(f"{API}/predict", json=body)
    d = pr.json()
    check("predict ok", pr.status_code == 200, pr.text[:200])
    check("predict thresholds", d["thresholds"] == THRESH)
    check("invalid row dropped", d["n"] == 2 and {r["Original Index"] for r in d["rows"]} == {0, 2}, d["rows"])

    # --- batch_size comes from the caller and must not exceed the service's own
    service_bs = fast_router.BATCH_SIZE
    c.post(f"{API}/predict", json={"items": [{"smiles": "CCO"}], "batch_size": 999999})
    check("huge batch_size clamped", FakePredictor.last_batch_size == service_bs,
          FakePredictor.last_batch_size)
    c.post(f"{API}/predict", json={"items": [{"smiles": "CCO"}], "batch_size": 0})
    check("zero batch_size floored", FakePredictor.last_batch_size >= 1,
          FakePredictor.last_batch_size)
    c.post(f"{API}/predict", json={"items": [{"smiles": "CCO"}], "batch_size": -5})
    check("negative batch_size floored", FakePredictor.last_batch_size >= 1,
          FakePredictor.last_batch_size)
    small = min(2, service_bs)
    c.post(f"{API}/predict", json={"items": [{"smiles": "CCO"}], "batch_size": small})
    check("small batch_size kept", FakePredictor.last_batch_size == small,
          FakePredictor.last_batch_size)

    # --- limits
    many = {"items": [{"smiles": "CCO"}] * 1001}
    check("1001 refused", c.post(f"{API}/predict", json=many).status_code == 400)
    check("1000 accepted", c.post(f"{API}/predict", json={"items": [{"smiles": "CCO"}] * 1000}).status_code == 200)
    check("empty refused", c.post(f"{API}/predict", json={"items": []}).status_code == 400)
    long = {"items": [{"smiles": "C" * 601}]}
    check("long SMILES refused", c.post(f"{API}/predict", json=long).status_code == 400)
    check("bulk attention refused",
          c.post(f"{API}/predict", json={"items": [{"smiles": "CCO"}] * 11,
                                         "plot_all_attention": True}).status_code == 400)

    # --- attention: a private directory per request, removed afterwards
    before = set(os.listdir(fast_router.PRED_RES_DIR))
    a = c.post(f"{API}/predict", json={"items": [{"smiles": "CCO"}], "plot_all_attention": True})
    check("attention ok", a.status_code == 200 and a.json()["rows"][0]["overall_contrib_base64"])
    check("plot dir cleaned up", set(os.listdir(fast_router.PRED_RES_DIR)) == before,
          set(os.listdir(fast_router.PRED_RES_DIR)) - before)

print(f"\n{ok} checks passed")
