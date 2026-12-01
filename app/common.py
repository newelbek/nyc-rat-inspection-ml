"""Shared loading for every page. Columns are always selected BY NAME."""
import json
from pathlib import Path
import joblib, pandas as pd, streamlit as st
A = Path(__file__).parent / "assets"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

@st.cache_data
def sample():
    d = pd.read_parquet(A / "sample.parquet"); d["d"] = pd.to_datetime(d["d"]); return d
@st.cache_resource
def bundle(): return joblib.load(A / "final.joblib")
@st.cache_data
def csv(name, **k): return pd.read_csv(A / name, **k)
@st.cache_data
def summary(): return json.loads((A / "summary.json").read_text())
def ready():
    missing = [f for f in ("sample.parquet", "final.joblib", "summary.json") if not (A / f).exists()]
    if missing: st.error("Missing app files: " + ", ".join(missing) + ". Run the notebook first."); st.stop()
def align(df, b):
    """Return exactly the trained features, in trained order, with trained category levels."""
    x = df[b["features"]].copy()
    for c in b["features"]:
        x[c] = pd.Categorical(x[c].astype("string").fillna("NA"), categories=b["levels"][c]) if c in b["cat"] else pd.to_numeric(x[c], errors="coerce").astype("float32")
    return x
def predict(df, b):
    raw = b["model"].predict_proba(align(df, b))[:, 1]
    return raw, b["iso"].predict(raw)
