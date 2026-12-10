"""Read an uploaded CSV/TSV/Excel file and guess which columns hold SMILES and IDs.

Used by the public inference page: a visitor drops a file, the server reports the
columns with a guess, and the visitor confirms or corrects it before predicting.
"""

import io
import re
from typing import List, Optional, Tuple

import pandas as pd

MAX_ROWS = 1000
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_SMILES_LEN = 600

# Column names that mean "this is the structure" / "this is the identifier".
_SMILES_NAMES = {"smiles", "smile", "smi", "canonicalsmiles", "isomericsmiles",
                 "smilesstring", "structure", "canonicalsmile"}
_ID_NAMES = {"id", "compoundid", "moleculeid", "molid", "cid", "name",
             "compound", "compoundname", "identifier", "molecule", "corpid"}

_NORM = re.compile(r"[^a-z0-9]")


def _norm(name: str) -> str:
    return _NORM.sub("", str(name).lower())


def _looks_like_smiles(value) -> bool:
    """A cheap shape test: no parsing, just the characters SMILES actually use."""
    if not isinstance(value, str):
        return False
    v = value.strip()
    if not 2 <= len(v) <= MAX_SMILES_LEN or " " in v:
        return False
    if not re.search(r"[A-Za-z]", v):
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9@+\-\[\]()=#$%/\\.*:~{}]+", v))


def guess_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """Return (smiles_column, id_column); either may be None when nothing fits."""
    smiles_col = next((c for c in df.columns if _norm(c) in _SMILES_NAMES), None)
    if smiles_col is None:
        # No usable name: take the column whose values look most like structures.
        best_share = 0.0
        for c in df.columns:
            sample = df[c].head(50)
            if not len(sample):
                continue
            share = sum(_looks_like_smiles(v) for v in sample) / len(sample)
            if share > best_share and share >= 0.6:
                smiles_col, best_share = c, share

    id_col = next(
        (c for c in df.columns if c != smiles_col and _norm(c) in _ID_NAMES), None
    )
    return smiles_col, id_col


def _sniff_sep(data: bytes) -> str:
    """Pick the delimiter from the header line.

    csv.Sniffer is not used: on a single-column file it happily picks a letter.
    """
    header = data.split(b"\n", 1)[0].decode("utf-8", "replace")
    counts = {sep: header.count(sep) for sep in (",", "\t", ";", "|")}
    best = max(counts, key=lambda s: counts[s])
    return best if counts[best] else ","


def read_table(filename: str, data: bytes) -> pd.DataFrame:
    """Parse an uploaded table. Raises ValueError with a message meant for the page."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )
    name = (filename or "").lower()
    try:
        if name.endswith((".xlsx", ".xlsm", ".xls", ".ods")):
            # calamine reads every Excel flavour and is maintained; see environment.yml.
            df = pd.read_excel(io.BytesIO(data), engine="calamine", sheet_name=0)
        else:
            df = pd.read_csv(
                io.BytesIO(data), sep=_sniff_sep(data), dtype=str,
                keep_default_na=False, nrows=MAX_ROWS + 1,
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read this file: {exc}") from exc

    if df.empty:
        raise ValueError("The file has no rows.")
    if len(df) > MAX_ROWS:
        raise ValueError(
            f"The file has more than {MAX_ROWS} rows. Split it and submit each part."
        )
    df.columns = [str(c) for c in df.columns]
    return df


def rows_as_text(df: pd.DataFrame) -> List[dict]:
    """Every cell as a string, so the page can echo the file back in a download."""
    return (
        df.astype(object)
        .where(pd.notna(df), None)
        .map(lambda v: "" if v is None else str(v))
        .to_dict(orient="records")
    )


def _demo() -> None:
    """Self-check: run `python -m cage_fusion.api.tabular`."""
    csv = b"Compound_ID,Vendor,Canonical_SMILES\nX-1,Enamine,CC(=O)Oc1ccccc1C(=O)O\n"
    df = read_table("hits.csv", csv)
    assert guess_columns(df) == ("Canonical_SMILES", "Compound_ID"), guess_columns(df)

    # No helpful names: the structure column is found by the shape of its values.
    df2 = read_table("x.csv", b"a,b\nfoo bar,CC(=O)Oc1ccccc1C(=O)O\nbaz qux,c1ccccc1\n")
    assert guess_columns(df2)[0] == "b", guess_columns(df2)

    # A single unnamed column of structures, no IDs.
    df3 = read_table("x.csv", b"structure\nCCO\nc1ccccc1\n")
    assert guess_columns(df3) == ("structure", None), guess_columns(df3)

    # Tab-separated, sniffed.
    df4 = read_table("x.txt", b"id\tsmiles\nA\tCCO\n")
    assert guess_columns(df4) == ("smiles", "id"), guess_columns(df4)
    assert rows_as_text(df4) == [{"id": "A", "smiles": "CCO"}]

    for bad, why in [(b"", "empty"), (b"a,b\n" + b"1,CCO\n" * (MAX_ROWS + 1), "too many")]:
        try:
            read_table("x.csv", bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {why} file")

    assert _looks_like_smiles("CC(=O)Oc1ccccc1C(=O)O")
    assert not _looks_like_smiles("some compound name")
    assert not _looks_like_smiles("123.45")
    print("tabular self-check OK")


if __name__ == "__main__":
    _demo()
