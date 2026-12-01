"""Train and compare models. Train 2012-2024, validate 2025, test 2026 (opened once at the end)."""
import json, time, warnings, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
import lightgbm as lgb
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; RNG = 42
CAT = ["borough", "landuse", "bldgclass", "ownertype", "mon", "dow", "proxcode", "bsmtcode"]
DROP = ["y", "d", "ts", "bbl", "nta", "zip", "yr"]

def load():
    df = pd.read_parquet(ROOT/"data/processed/model.parquet")
    df = df[df.yr >= 2012].reset_index(drop=True)
    built = df.yearbuilt.where(df.yearbuilt.between(1800, 2026))
    df["age"] = (df.yr - built).clip(lower=0); df["alt_since"] = (df.yr - df.yearalter1.where(df.yearalter1 > 1800)).clip(lower=0)
    df = df.drop(columns=["yearbuilt", "yearalter1"])
    for a in ("p", "b", "n"):
        df[f"{a}_rate365"] = df[f"{a}_f365"] / df[f"{a}_n365"].replace(0, np.nan)
    df["p_rateall"] = df.p_fall / df.p_nall.replace(0, np.nan)
    ang = 2*np.pi*df.mon/12; df["msin"], df["mcos"] = np.sin(ang), np.cos(ang)
    for c in df.columns:
        if c in CAT: df[c] = df[c].astype("string").fillna("NA").astype("category")
        elif c not in DROP: df[c] = df[c].astype("float32")
    return df
def at_k(y, p, frac=.1):
    k = int(len(y)*frac); return y[np.argsort(-p)[:k]].mean()
def scores(y, p):
    return dict(pr_auc=average_precision_score(y,p), roc_auc=roc_auc_score(y,p), p_at_10pct=at_k(y,p), brier=brier_score_loss(y,np.clip(p,0,1)))

def main():
    df = load(); X = df.drop(columns=[c for c in DROP if c in df]); y = df.y.to_numpy().astype(int)
    tr, va, te = (df.yr<=2024).to_numpy(), (df.yr==2025).to_numpy(), (df.yr==2026).to_numpy()
    num = [c for c in X if c not in CAT]
    print("rows", tr.sum(), va.sum(), te.sum(), "features", X.shape[1], "rates", y[tr].mean(), y[va].mean(), flush=True)
    rng = np.random.default_rng(RNG); idx = np.flatnonzero(tr)
    sub = lambda n: np.sort(rng.choice(idx, min(n, len(idx)), replace=False))
    def prep(): return ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=200, sparse_output=False, dtype=np.float32), CAT)])
    tree_prep = lambda: ColumnTransformer([("n", SimpleImputer(strategy="median"), num), ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)])
    jobs = {
     "LogisticRegression": (Pipeline([("p",prep()),("m",LogisticRegression(max_iter=300,C=.1,class_weight="balanced"))]), 400_000),
     "GaussianNB": (Pipeline([("p",prep()),("m",GaussianNB(var_smoothing=1e-2))]), 400_000),
     "KNN": (Pipeline([("p",prep()),("m",KNeighborsClassifier(75,n_jobs=4))]), 40_000),
     "LinearSVM": (Pipeline([("p",prep()),("m",CalibratedClassifierCV(SGDClassifier(loss="hinge",alpha=1e-4,class_weight="balanced",random_state=RNG),cv=3))]), 300_000),
     "DecisionTree": (Pipeline([("p",tree_prep()),("m",DecisionTreeClassifier(max_depth=10,min_samples_leaf=200,random_state=RNG))]), 1_000_000),
     "RandomForest": (Pipeline([("p",tree_prep()),("m",RandomForestClassifier(200,max_depth=18,min_samples_leaf=20,max_features=.3,n_jobs=6,max_samples=.3,random_state=RNG))]), 600_000),
     "MLP": (Pipeline([("p",prep()),("m",MLPClassifier((64,32),early_stopping=True,max_iter=25,batch_size=1024,random_state=RNG))]), 300_000),
    }
    res, P = {}, {}
    vx, vy = X[va], y[va]
    base = df.p_rateall[va].fillna(y[tr].mean()).to_numpy()
    res["Baseline: own past rate"] = scores(vy, base); print("baseline", res["Baseline: own past rate"], flush=True)
    for name,(m,n) in jobs.items():
        t=time.time(); i=sub(n); m.fit(X.iloc[i], y[i]); p=m.predict_proba(vx)[:,1]
        res[name]=scores(vy,p); P[name]=p; res[name]["train_rows"]=len(i); res[name]["sec"]=round(time.time()-t); print(name,res[name],flush=True)
        joblib.dump(m, ROOT/f"models/{name}.joblib", compress=3); del m
    best=None
    for lr,leaves,mcs in [(.05,63,200),(.05,127,500),(.05,31,200)]:
        t=time.time(); m=lgb.LGBMClassifier(n_estimators=1500,learning_rate=lr,num_leaves=leaves,min_child_samples=mcs,subsample=.8,subsample_freq=1,colsample_bytree=.7,reg_lambda=5,n_jobs=6,random_state=RNG,verbose=-1)
        m.fit(X[tr],y[tr],eval_set=[(vx,vy)],eval_metric="average_precision",callbacks=[lgb.early_stopping(60,verbose=False)])
        p=m.predict_proba(vx)[:,1]; s=scores(vy,p); s.update(leaves=leaves,trees=m.best_iteration_,sec=round(time.time()-t),train_rows=int(tr.sum())); print("LGBM",s,flush=True)
        if best is None or s["pr_auc"]>best[0]: best=(s["pr_auc"],m,s,p)
    res["LightGBM"]=best[2]; P["LightGBM"]=best[3]; joblib.dump(best[1], ROOT/"models/LightGBM.joblib")
    imp=pd.Series(best[1].booster_.feature_importance("gain"),X.columns).sort_values(ascending=False); print((imp/imp.sum()).head(20).round(4).to_string())
    # ablation: how much does each group of features add?
    groups={"PLUTO only":[c for c in X if not c.startswith(("p_","b_","n_"))],"history only":[c for c in X if c.startswith(("p_","b_","n_"))]}
    for g,cols in groups.items():
        m=lgb.LGBMClassifier(n_estimators=400,learning_rate=.05,num_leaves=63,min_child_samples=200,n_jobs=6,verbose=-1,random_state=RNG).fit(X.loc[tr,cols],y[tr])
        res["Ablation: "+g]=scores(vy,m.predict_proba(X.loc[va,cols])[:,1]); print(g,res["Ablation: "+g],flush=True)
    json.dump(res,open(ROOT/"reports/validation_results.json","w"),indent=1,default=float)
if __name__=="__main__": main()
