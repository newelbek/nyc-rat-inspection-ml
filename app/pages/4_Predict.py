import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import pandas as pd, streamlit as st
from common import *
st.set_page_config(page_title="Predict", layout="wide"); ready(); st.title("Predict a property")
d, b = sample(), bundle(); st.caption(f"Final model: {b['name']}. Threshold {b['threshold']:.2f} (best F1 on 2025).")
a, u = st.tabs(["One property", "CSV upload"])
with a:
    v = d[d.yr == 2025].reset_index(drop=True); i = a.number_input("Start from 2025 inspection number", 0, len(v)-1, 0); row = v.iloc[[int(i)]].copy()
    a.caption(f"Neighbourhood: {row.nta.iloc[0]}, {row.borough.astype(str).iloc[0]}. Change the main inputs below; the rest keep their recorded values.")
    c = a.columns(3)
    for j, (f, lab) in enumerate([("p_fall", "Earlier rat failures here"), ("p_nall", "Earlier inspections here"), ("p_since_fail", "Days since last failure"), ("b_rate365", "Block failure rate, past year"), ("cp_c365", "311 complaints here, past year"), ("cb_c90", "311 complaints on block, 90 days"), ("age", "Building age"), ("unitsres", "Residential units"), ("numfloors", "Floors")]):
        val = row[f].iloc[0]; x = c[j % 3].number_input(lab, value=float(0 if pd.isna(val) else val), key=f"{f}{i}", min_value=0.0)
        if not (pd.isna(val) and x == 0): row[f] = x
    row["p_rateall"] = row.p_fall/row.p_nall if row.p_nall.iloc[0] else float("nan"); row["first_visit"] = float(row.p_nall.iloc[0] == 0)
    _, p = predict(row, b); a.metric("Chance of finding rats", f"{p[0]:.0%}"); a.progress(float(p[0]))
    a.write("**Flag for inspection**" if p[0] >= b["threshold"] else "**Below the threshold**"); a.caption(f"What the 2025 inspection actually found: {'rats' if v.y.iloc[int(i)] else 'no rats'}.")
with u:
    u.download_button("Download a template", d[d.yr == 2025].head(5)[b["features"]].to_csv(index=False), "template.csv")
    f = u.file_uploader("CSV with the model's columns", type="csv")
    if f:
        x = pd.read_csv(f); miss = [k for k in b["features"] if k not in x]
        if miss: u.error("Missing columns: " + ", ".join(miss[:10]))
        else: x["chance"] = predict(x, b)[1]; x["flag"] = x.chance >= b["threshold"]; u.dataframe(x.sort_values("chance", ascending=False), width="stretch")
