# cage_fusion/api/app.py
import os
import shutil
import uuid
from typing import List, Optional
from fastapi import FastAPI, Body, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from cage_fusion.api.predict_service import CAGEFusionPredictor
from cage_fusion.api.tabular import (
    MAX_ROWS,
    MAX_SMILES_LEN,
    guess_columns,
    read_table,
    rows_as_text,
)

CHECKPOINT_BASE_DIR = os.getenv("CHECKPOINT_DIR", "checkpoints/nuisance-pred/")
MODEL_NAME = os.getenv("MODEL_NAME", "Cross-Prompt-Phased-bert-251020")
MODEL_FILE = os.getenv("MODEL_FILE", "latest_checkpoint.pt")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "256"))

CHECKPOINT_DIR = os.path.join(CHECKPOINT_BASE_DIR, MODEL_NAME)
API_CONTROLLER_NAME = os.getenv("API_CONTROLLER_NAME", "cage-fusion-api")
PRED_RES_ROOT_DIR = os.getenv("PRED_RES_ROOT_DIR", "/pred_results")
PRED_RES_DIR = os.path.join(PRED_RES_ROOT_DIR, MODEL_NAME)
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

# Drawing an attention map is slow; a public batch must not ask for a thousand.
MAX_ATTENTION_ITEMS = int(os.getenv("MAX_ATTENTION_ITEMS", "10"))

os.makedirs(PRED_RES_DIR, exist_ok=True)

app = FastAPI(title=f"CAGE-Fusion {API_CONTROLLER_NAME}", version="1.0.0")

# CORS if you’ll hit it from browsers
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor: Optional[CAGEFusionPredictor] = None


class ItemIn(BaseModel):
    id: Optional[str] = None
    smiles: str


class PredictIn(BaseModel):
    items: List[ItemIn]
    plot_all_attention: bool = False
    batch_size: Optional[int] = None
    highlight_red: bool = True  # show positive contributions
    highlight_blue: bool = False  # show negative contributions


@app.on_event("startup")
def startup():
    global predictor
    predictor = CAGEFusionPredictor(
        checkpoint_dir=CHECKPOINT_DIR, model_file_name=MODEL_FILE
    )


@app.get(f"/{API_CONTROLLER_NAME}/health")
def health():
    if predictor is None or not predictor.ready:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {
        "ready": True,
        "service": API_CONTROLLER_NAME,
        "versionName": MODEL_NAME,
        "model_name": MODEL_NAME,
        "timestamp": pd.Timestamp.now().isoformat(),
        "checkpoint_dir": CHECKPOINT_DIR,
        "model_file": MODEL_FILE,
        "tasks": predictor.tasks,
        "thresholds": [float(t) for t in predictor.best_thresholds],
        "max_items": MAX_ROWS,
        "max_smiles_length": MAX_SMILES_LEN,
        "device": str(predictor.device),
        "version": "1.0.1",
    }


@app.get("/", include_in_schema=False)
def page():
    """The public inference page, told where this service's routes live."""
    with open(os.path.join(STATIC_DIR, "index.html"), encoding="utf-8") as fh:
        html = fh.read().replace("__API_BASE__", f"/{API_CONTROLLER_NAME}")
    return HTMLResponse(html)


@app.post(f"/{API_CONTROLLER_NAME}/parse")
async def parse(file: UploadFile = File(...)):
    """Read an uploaded CSV/TSV/Excel file and say which columns look like SMILES and IDs."""
    try:
        df = read_table(file.filename or "", await file.read())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    smiles_column, id_column = guess_columns(df)
    return {
        "filename": file.filename,
        "n_rows": len(df),
        "columns": list(df.columns),
        "smiles_column": smiles_column,
        "id_column": id_column,
        "rows": rows_as_text(df),
    }


@app.post(f"/{API_CONTROLLER_NAME}/predict")
def predict(payload: PredictIn):
    if predictor is None or not predictor.ready:
        raise HTTPException(status_code=503, detail="Model not ready")
    # Never larger than the service's own batch size: this is caller-supplied, and the
    # endpoint is public, so an unbounded value would size an allocation from outside.
    bs = max(1, min(payload.batch_size or BATCH_SIZE, BATCH_SIZE))

    # Limits: this endpoint is reachable from the public page.
    if not payload.items:
        raise HTTPException(status_code=400, detail="No structures were submitted.")
    if len(payload.items) > MAX_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MAX_ROWS} structures per request; {len(payload.items)} were sent.",
        )
    too_long = sum(len(item.smiles or "") > MAX_SMILES_LEN for item in payload.items)
    if too_long:
        raise HTTPException(
            status_code=400,
            detail=f"{too_long} SMILES exceed {MAX_SMILES_LEN} characters.",
        )
    if payload.plot_all_attention and len(payload.items) > MAX_ATTENTION_ITEMS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Attention maps are produced for at most {MAX_ATTENTION_ITEMS} "
                "structures per request."
            ),
        )

    # Each request plots into its own directory: two requests at once must not
    # read each other's images, which are named by row number.
    attn_plot_dir = (
        os.path.join(PRED_RES_DIR, uuid.uuid4().hex)
        if payload.plot_all_attention
        else None
    )
    try:
        # input df get both smiles and ids
        payload_rows = [
            {"SMILES": item.smiles, "Id": item.id} for item in payload.items
        ]
        input_df = pd.DataFrame(payload_rows)
        df = predictor.predict(
            input_df=input_df,
            batch_size=bs,
            plot_all_attention=payload.plot_all_attention,
            attn_plot_dir=attn_plot_dir,
            highlight_red=payload.highlight_red,
            highlight_blue=payload.highlight_blue,
        )
        # return JSON; big results can be CSV-ified on demand
        return {
            "model_name": MODEL_NAME,
            "time_generated": pd.Timestamp.now().isoformat(),
            "n": len(df),
            "columns": list(df.columns),
            "tasks": predictor.tasks,
            "thresholds": [float(t) for t in predictor.best_thresholds],
            "rows": df.astype(object)
            .where(pd.notna(df), None)
            .to_dict(orient="records"),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        # The images are returned base64 in the response, so the files are redundant.
        if attn_plot_dir:
            shutil.rmtree(attn_plot_dir, ignore_errors=True)
