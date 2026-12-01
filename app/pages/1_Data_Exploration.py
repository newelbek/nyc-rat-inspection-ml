import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, plotly.express as px, streamlit as st
from common import *
st.set_page_config(page_title="Data exploration", layout="wide"); ready(); st.title("Data exploration")
d = sample(); st.caption(f"Random sample of {len(d):,} inspections from 2012 to 2025. The 2026 test year is not shown.")
f = st.columns(3); boro = f[0].multiselect("Borough", sorted(d.borough.astype(str).unique())); lo, hi = int(d.yr.min()), int(d.yr.max())
yrs = f[1].slider("Years", lo, hi, (lo, hi)); q = d[d.yr.between(*yrs)]
if boro: q = q[q.borough.astype(str).isin(boro)]
if q.empty: st.warning("No rows match."); st.stop()
c = st.columns(3); c[0].metric("Rows", f"{len(q):,}"); c[1].metric("Rat rate", f"{q.y.mean():.1%}"); c[2].metric("Neighbourhoods", q.nta.nunique())
num = [x for x in bundle()["num"] if x in q]
t1, t2, t3, t4, t5 = st.tabs(["Over time", "Distribution", "Relationship", "Map", "Summary and correlation"])
g = q.groupby("yr", as_index=False).y.mean(); g["% with rats"] = 100*g.y
t1.plotly_chart(px.line(g, x="yr", y="% with rats", markers=True, color_discrete_sequence=[BLUE], title="Rat rate by year").update_yaxes(rangemode="tozero"), width="stretch")
v = t2.selectbox("Variable", num, index=num.index("age") if "age" in num else 0); logx = t2.checkbox("log10(value + 1)", False)
h = q[[v, "y"]].dropna().copy(); h[v] = np.log10(h[v].clip(lower=0)+1) if logx else h[v]; h["result"] = h.y.map({0: "no rats", 1: "rats"})
t2.plotly_chart(px.histogram(h, x=v, color="result", barmode="overlay", opacity=.6, histnorm="percent", nbins=50, color_discrete_map={"no rats": BLUE, "rats": ORANGE}), width="stretch")
t2.plotly_chart(px.box(h, x="result", y=v, color="result", color_discrete_map={"no rats": BLUE, "rats": ORANGE}, points=False), width="stretch")
w = t3.selectbox("Compare the rat rate by", ["b_rate365", "cb_c90", "cp_c365", "p_fall", "age", "mon", "borough", "landuse"]); z = q[[w, "y"]].dropna().copy()
if z[w].dtype.kind == "f": z[w] = z[w].clip(upper=z[w].quantile(.98)).rank(method="first", pct=True).mul(10).clip(upper=9.99).astype(int) + 1; lab = f"{w} (tenths, 10 = highest)"
else: lab = w
r = z.groupby(w, observed=True).y.agg(["mean", "size"]).reset_index(); r["% with rats"] = 100*r["mean"]
t3.plotly_chart(px.bar(r, x=w, y="% with rats", hover_data=["size"], color_discrete_sequence=[BLUE], labels={w: lab}), width="stretch")
mp = q.dropna(subset=["lat", "lon"]); mp = mp[(mp.lat > 40.4)].sample(min(4000, len(mp)), random_state=1); mp["result"] = mp.y.map({0: "no rats", 1: "rats"})
t4.plotly_chart(px.scatter_map(mp, lat="lat", lon="lon", color="result", color_discrete_map={"no rats": BLUE, "rats": ORANGE}, opacity=.5, zoom=9, height=560), width="stretch")
t5.dataframe(q[num].describe().T.round(2), width="stretch")
pick = t5.multiselect("Correlation columns", num, default=[x for x in ("p_rateall", "b_rate365", "cb_c365", "age", "unitsres", "numfloors") if x in num])
if len(pick) > 1: t5.plotly_chart(px.imshow(q[pick + ["y"]].corr(method="spearman").round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale=["#257de0", "#f5f5f5", "#f47230"]), width="stretch")
