import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from sklearn.metrics import precision_recall_curve
from common import *
st.set_page_config(page_title="Evaluation", layout="wide"); ready(); st.title("Evaluation on 2026 (unseen test year)")
st.dataframe(csv("test_results.csv", index_col=0).round(4), width="stretch"); t = pd.read_parquet(A/"test_predictions.parquet"); y, p = t.y.to_numpy(), t.pc.to_numpy()
st.subheader("Choose a threshold"); h = st.slider("Flag when the chance is at least", .05, .9, float(round(bundle()["threshold"], 2)), .01); f = p >= h
tp, fp, fn, tn = int((f & (y == 1)).sum()), int((f & (y == 0)).sum()), int((~f & (y == 1)).sum()), int((~f & (y == 0)).sum())
c = st.columns(5); c[0].metric("Accuracy", f"{(tp+tn)/len(y):.1%}", help=f"Always saying no scores {1-y.mean():.1%}"); c[1].metric("Precision", f"{tp/max(tp+fp,1):.1%}"); c[2].metric("Recall (TPR)", f"{tp/max(tp+fn,1):.1%}"); c[3].metric("TNR", f"{tn/max(tn+fp,1):.1%}"); c[4].metric("Flagged", f"{f.mean():.1%}")
a, b = st.columns(2); a.plotly_chart(px.imshow([[tn, fp], [fn, tp]], x=["pred. no", "pred. rats"], y=["no rats", "rats"], text_auto=",d", color_continuous_scale=["#eef4fd", BLUE], title="Confusion matrix"), width="stretch")
pr, rc, _ = precision_recall_curve(y, p); k = np.linspace(0, len(pr)-1, 600).astype(int); fig = go.Figure(go.Scatter(x=rc[k], y=pr[k], line=dict(color=BLUE, width=2), name="model")); fig.add_hline(y=y.mean(), line_dash="dash", annotation_text="base rate"); fig.update_layout(title="Precision-recall, 2026", xaxis_title="recall", yaxis_title="precision"); b.plotly_chart(fig, width="stretch")
st.subheader("Visit the riskiest first"); o = np.argsort(-p); x = np.arange(1, len(y)+1)/len(y); cum = y[o].cumsum()/y.sum(); k = np.linspace(0, len(y)-1, 400).astype(int)
fig = go.Figure([go.Scatter(x=100*x[k], y=100*cum[k], name="model", line=dict(color=BLUE, width=2)), go.Scatter(x=[0, 100], y=[0, 100], name="random order", line=dict(color="#888", dash="dash"))]); fig.update_layout(xaxis_title="% of inspections visited", yaxis_title="% of rat cases found"); st.plotly_chart(fig, width="stretch")
st.subheader("By borough"); g = t.assign(flag=f).groupby("borough", observed=True).apply(lambda g: pd.Series({"rows": len(g), "rat rate": g.y.mean(), "mean prediction": g.pc.mean(), "recall": (g.flag & (g.y == 1)).sum()/max(g.y.sum(), 1)}), include_groups=False); st.dataframe(g.round(3), width="stretch")
st.subheader("What the model uses"); s = csv("shap_importance.csv", index_col=0).head(15).iloc[::-1]; st.plotly_chart(px.bar(x=s.iloc[:, 0], y=s.index, orientation="h", color_discrete_sequence=[BLUE], labels={"x": "mean |SHAP|", "y": ""}), width="stretch"); st.caption("SHAP shows what the model uses, not causes.")
