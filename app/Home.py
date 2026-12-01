import streamlit as st
from common import *
st.set_page_config(page_title="NYC rat inspections", page_icon="🏙️", layout="wide"); ready()
s, b = summary(), bundle(); t = s["test"]
st.title("Which NYC properties will fail a rat inspection?")
st.write("The model ranks properties by the chance that an **initial** inspection finds rats, using only what is known before the visit.")
m, base = t[s["final"]], t["Baseline"]
c = st.columns(4)
c[0].metric("Final model", s["final"]); c[1].metric("2026 test PR-AUC", f"{m['PR_AUC']:.3f}", f"{m['PR_AUC']-base['PR_AUC']:+.3f} vs baseline")
c[2].metric("Top-10% visits that find rats", f"{m['P@10%']:.0%}"); c[3].metric("2026 base rate", f"{s['test_rate']:.0%}")
st.markdown("""
| Page | What you can do |
|---|---|
| Data exploration | Filter and plot the data |
| Preprocessing | Compare ways to fill, cap and scale values |
| Train models | Train and tune models live on a sample |
| Predict | Score one property or a CSV |
| Evaluation | See the 2026 test results and try thresholds |
""")
st.caption("Sources: NYC Open Data (Rodent Inspection, 311) and PLUTO 26v3 (NYC Department of City Planning). Probabilities describe inspections the city chose to make, so a high score is not a claim about every building.")
