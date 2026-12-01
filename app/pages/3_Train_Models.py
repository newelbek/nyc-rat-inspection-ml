import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import time, numpy as np, pandas as pd, plotly.express as px, streamlit as st
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from common import *
st.set_page_config(page_title="Train models", layout="wide"); ready(); st.title("Train models live")
st.write("Trains on the sample from 2012-2024 and scores on 2025. Numbers are lower than the notebook because the sample is small.")
d, b = sample(), bundle(); c = st.columns(3); name = c[0].selectbox("Model", ["Logistic Regression", "Naive Bayes", "Decision Tree", "Random Forest", "LightGBM"])
n = c[1].slider("Training rows", 2000, int((d.yr <= 2024).sum()), min(15000, int((d.yr <= 2024).sum())), 1000); bal = c[2].checkbox("Class weights (imbalance)", False)
if name == "Logistic Regression": C = st.select_slider("C", [.001, .01, .1, 1.0, 10.0], .1)
elif name in ("Decision Tree", "Random Forest"): depth = st.slider("Max depth", 2, 20, 8)
elif name == "LightGBM": trees, leaves = st.slider("Trees", 50, 500, 200, 50), st.slider("Leaves", 7, 127, 31)
if st.button("Train", type="primary"):
    tr = d[d.yr <= 2024].sample(n, random_state=1); va = d[d.yr == 2025]; num, cat = b["num"], b["cat"]; w = "balanced" if bal else None
    prep = ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), cat)])
    X, V = align(tr, b), align(va, b); t0 = time.time()
    if name == "LightGBM": m = LGBMClassifier(n_estimators=trees, num_leaves=leaves, learning_rate=.05, class_weight=w, verbose=-1, n_jobs=2)
    else:
        e = {"Logistic Regression": lambda: LogisticRegression(C=C, max_iter=300, class_weight=w), "Naive Bayes": lambda: GaussianNB(var_smoothing=1e-2), "Decision Tree": lambda: DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, class_weight=w), "Random Forest": lambda: RandomForestClassifier(150, max_depth=depth, min_samples_leaf=10, class_weight=w, n_jobs=2)}[name]()
        m = make_pipeline(prep, e); 
        for q in (X, V): q[cat] = q[cat].astype(str)
    if name == "Naive Bayes" and bal: st.caption("Naive Bayes ignores class weights.")
    with st.spinner("Training..."): m.fit(X, tr.y); p = m.predict_proba(V)[:, 1]
    r = {"model": name, "rows": n, "weights": bal, "PR-AUC": average_precision_score(va.y, p), "ROC-AUC": roc_auc_score(va.y, p), "rats in top 10%": va.y.to_numpy()[np.argsort(-p)[:len(p)//10]].mean(), "seconds": time.time()-t0}
    st.session_state.setdefault("runs", []).append(r)
if st.session_state.get("runs"):
    t = pd.DataFrame(st.session_state.runs); st.dataframe(t.round(3), width="stretch")
    t["run"] = [f"{i+1}. {m}" for i, m in enumerate(t.model)]; st.plotly_chart(px.bar(t, x="PR-AUC", y="run", orientation="h", color_discrete_sequence=[BLUE], title="PR-AUC on 2025"), width="stretch")
    if st.button("Clear runs"): st.session_state.runs = []; st.rerun()
st.subheader("Full-data comparison from the notebook"); st.dataframe(csv("validation_comparison.csv", index_col=0).round(4), width="stretch")
