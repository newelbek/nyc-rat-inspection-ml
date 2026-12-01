import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from common import *
st.set_page_config(page_title="Preprocessing", layout="wide"); ready(); st.title("Preprocessing choices")
st.subheader("What cleaning removed"); cl = csv("cleaning_log.csv"); st.dataframe(cl, width="stretch", hide_index=True)
d = sample(); num = bundle()["num"]; st.subheader("Try the choices on one variable")
c = st.columns(4); v = c[0].selectbox("Variable", num, index=num.index("bldgarea") if "bldgarea" in num else 0)
imp = c[1].selectbox("Missing values", ["median", "mean", "most_frequent"]); cap = c[2].selectbox("Outliers", ["cap at 1-99%", "cap at 5-95%", "none"]); sc = c[3].selectbox("Scaling", ["standard", "robust", "min-max", "none"])
tr = st.selectbox("Transform", ["arcsinh", "none"])
raw = d[v].astype(float); x = SimpleImputer(strategy=imp).fit_transform(raw.to_frame())
if cap != "none": a = (1, 99) if "1-99" in cap else (5, 95); x = np.clip(x, *np.percentile(x, a))
if tr == "arcsinh": x = np.arcsinh(x)
if sc != "none": x = {"standard": StandardScaler(), "robust": RobustScaler(), "min-max": MinMaxScaler()}[sc].fit_transform(x)
x = x.ravel(); k = st.columns(4); k[0].metric("Missing", f"{raw.isna().mean():.1%}"); k[1].metric("Skew before", f"{raw.skew():.2f}"); k[2].metric("Skew after", f"{pd.Series(x).skew():.2f}"); k[3].metric("Max after", f"{x.max():.2f}")
a, b = st.columns(2); a.plotly_chart(px.histogram(raw.dropna(), nbins=50, color_discrete_sequence=[BLUE], title="Before").update_layout(showlegend=False), width="stretch"); b.plotly_chart(px.histogram(x, nbins=50, color_discrete_sequence=[AQUA], title="After").update_layout(showlegend=False), width="stretch")
st.info("In the notebook these steps sit inside a pipeline, so they learn from training data only. Tree models skip scaling because they use order only.")
