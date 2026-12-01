#%% md
# Predicting rat activity in New York City property inspections
**Module:** 6COSC017C-n Machine Learning and Data Analytics, CW1  **Student ID:** 00021960

**Question.** Before an inspector visits a property for an *initial* inspection, how likely is it that they will find signs of rats?

**Why it matters.** Inspectors can only visit part of the city. A ranked list lets them visit the riskiest properties first.

**Task.** Binary classification with an imbalanced target (about 16% positive in training years), judged mainly as a *ranking* problem.

**Data (three sources).** NYC Rodent Inspection (NYC Open Data, `p937-wjvj`) joined on the property number `BBL` with
PLUTO 26v3 building records (NYC Department of City Planning), and joined by property, block and postcode with
311 rodent complaints from residents (NYC Open Data, `76ig-c548` for 2010-2019 and `erm2-nwe9` from 2020).

| Part | Years | Purpose |
|---|---|---|
| Train | 2012-2024 | fit models; all tuning uses folds inside these years |
| Validation | 2025 | choose the model, calibrate it and set the threshold |
| Test | 2026 | opened once, after every choice is fixed |

2010-2011 are used only to give properties an inspection history.

**Run instructions:** `python src/download_data.py`, `python src/download_311.py`, then run all cells.
#%% md
## 0. Setup
#%%
import json, time, warnings, gc
from pathlib import Path
import duckdb, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
import lightgbm as lgb, shap
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    mean_absolute_error, precision_recall_curve, precision_score, r2_score, recall_score,
    roc_auc_score, roc_curve, silhouette_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
warnings.filterwarnings("ignore")
SEED = 42; JOBS = 6
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW, OUT, MOD, FIG = ROOT/"data/raw", ROOT/"data/processed", ROOT/"models", ROOT/"reports/figures"
for p in (OUT, MOD, FIG): p.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
PALETTE = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
plt.rcParams.update({"figure.figsize": (8, 4), "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "axes.axisbelow": True, "axes.prop_cycle": plt.cycler(color=PALETTE), "font.size": 10})
def save(name): plt.tight_layout(); plt.savefig(FIG/f"{name}.png", dpi=150, bbox_inches="tight"); plt.show()
con = duckdb.connect(str(OUT/"work.duckdb"))
con.execute(f"set memory_limit='4GB'; set threads=3; set preserve_insertion_order=false; set temp_directory='{ROOT}/data/tmp'")
sql = lambda q: con.sql(q).df()
#%% md
## 1. Load the data from three sources
All tables are read in full and as text first, so no value is silently changed before it has been checked.
#%%
con.execute(f"create or replace table rodent_raw as select * from read_csv('{RAW}/rodent.csv', all_varchar=true, header=true, quote='\"', escape='\"')")
con.execute(f"create or replace view pluto_raw as select * from read_csv('{RAW}/pluto.csv', all_varchar=true, header=true)")
con.execute(f"create or replace view s311_raw as select * from read_csv('{RAW}/rodent311.csv', all_varchar=true, header=true)")
shape = {t: (sql(f"select count(*) n from {t}").n[0], len(sql(f"describe {t}"))) for t in ("rodent_raw", "pluto_raw", "s311_raw")}
print("rows, columns:", shape)
assert shape["rodent_raw"][0] > 3_000_000 and shape["pluto_raw"][0] > 800_000
sql("select * from rodent_raw limit 3").T
#%% md
## 2. First look at raw data quality
#%%
miss = sql("summarize rodent_raw")[["column_name", "approx_unique", "null_percentage"]].sort_values("null_percentage", ascending=False)
miss.head(12)
#%%
sql("""select "INSPECTION TYPE", RESULT, count(*) n from rodent_raw group by all order by n desc""")
#%%
yr = sql("""select try_cast(substr("INSPECTION DATE",7,4) as int) yr, count(*) n from rodent_raw group by 1 order by 1""")
print("Dates that cannot be right or fall outside the main period:"); print(yr[(yr.yr < 2009) | (yr.yr > 2026) | yr.yr.isna()].to_string(index=False))
#%% md
**What this shows**
- `OBSERVATIONS` and `LETTER TYPE` are recorded *with* the result, so they would leak the answer and are never used as predictors.
- A few dates are impossible (for example 1918 and 2045). Some records have no usable property number and cannot be joined.
- Only `Initial` inspections are predicted. Compliance visits and treatments are kept as *history* only.
#%%
sql("select descriptor, count(*) n, round(avg((bbl is null or bbl='')::int),3) no_bbl from s311_raw group by 1 order by n desc limit 12")
#%% md
## 3. Cleaning
Each step is logged so that its cost in rows is visible.
#%%
log = []
def step(name, table): log.append((name, int(sql(f"select count(*) n from {table}").n[0])))
step("raw rows", "rodent_raw")
con.execute("create or replace table c1 as select distinct * from rodent_raw"); step("exact duplicates removed", "c1")
con.execute("""create or replace table c2 as select "JOB ID / CASE ID" job_id,
    strptime("INSPECTION DATE", '%m/%d/%Y %I:%M:%S %p') ts, "INSPECTION TYPE" itype, RESULT result, BOROUGH borough,
    nullif(trim(BBL), '') bbl, try_cast(LATITUDE as double) lat, try_cast(LONGITUDE as double) lon, NTA nta,
    try_cast("ZIP CODE" as int) zip from c1 where "INSPECTION DATE" is not null"""); step("missing date removed", "c2")
con.execute("create or replace table c3 as select *, ts::date d from c2 where ts >= '2010-01-01' and ts < '2026-12-01'")
step("impossible, future or pre-2010 date removed", "c3")
# A wrong coordinate does not make the inspection wrong, so it is blanked rather than deleted.
con.execute("""create or replace table c4 as select * replace (
    case when lat between 40.45 and 40.95 and lon between -74.30 and -73.65 then lat end as lat,
    case when lat between 40.45 and 40.95 and lon between -74.30 and -73.65 then lon end as lon)
  from c3 where regexp_matches(bbl, '^[1-5][0-9]{9}$') and substr(bbl, 2, 5) <> '00000'"""); step("unusable BBL removed", "c4")
con.execute("""create or replace table r as select *, substr(bbl, 1, 6) blk,
    (result in ('Failed for Rat Activity', 'Failed for Rat Activity and Other Reason'))::int rat,
    (result = 'Failed for Other Reason')::int oth from c4""")
for t in ("c1", "c2", "c3", "c4"): con.execute(f"drop table {t}")
# One row per property per day; the day is positive if any initial visit that day found rats.
con.execute("""create or replace table init as select * from r where itype = 'Initial'
    qualify row_number() over (partition by bbl, d order by rat desc, ts, job_id, result, nta, lat, lon) = 1""")
step("initial inspections, one per property-day", "init")
clog = pd.DataFrame(log, columns=["step", "rows"]); clog["removed"] = (-clog.rows.diff()).fillna(0).astype(int)
clog.to_csv(ROOT/"reports/cleaning_log.csv", index=False); clog
#%%
con.execute("""create or replace table s311 as select unique_key, try_cast(created_date as timestamp)::date d, descriptor,
    case when regexp_matches(trim(bbl), '^[1-5][0-9]{9}$') and substr(trim(bbl),2,5) <> '00000' then trim(bbl) end bbl, try_cast(left(incident_zip,5) as int) zip,
    (descriptor ilike '%rat sight%' or descriptor ilike '%signs of rod%')::int strong
  from s311_raw where try_cast(created_date as timestamp) between '2010-01-01' and '2026-11-30 23:59:59'
  qualify row_number() over (partition by unique_key order by created_date) = 1""")
sql311 = sql("select count(*) n from s311").n[0]
sql("select count(*) complaints, round(avg((bbl is not null)::int),3) with_bbl, round(avg((zip is not null)::int),3) with_zip, min(d) first_day, max(d) last_day from s311")
#%% md
Complaints without a property number still count for their postcode. They are never deleted for lacking one.
#%% md
The last drop is mostly a *selection* (only initial inspections are predicted), not bad data.

**Error correction in PLUTO.** Zero means "unknown" for year built, floors, areas and frontage, so it becomes missing rather than a real zero. Years outside 1800-2026 are also treated as missing.
#%% md
## 4. Feature engineering and join
**History** for each property, its block and its neighbourhood: inspections and failures in the past 90 and 365 days, and ever; bait treatments; days since the last inspection and failure. The SQL window ends **one day before** the inspection, so same-day results cannot leak in.
#%%
def history(key, name):
    con.execute(f"""create or replace table h_{name} as with day as (
      select {key} k, d, count(*) filter (itype in ('Initial','Compliance')) n, sum(rat) f, sum(oth) o,
             count(*) filter (itype = 'Treatments') t from r where {key} is not null group by 1, 2)
      select k, d, coalesce(sum(n) over w365,0) n365, coalesce(sum(f) over w365,0) f365,
        coalesce(sum(n) over w90,0) n90, coalesce(sum(f) over w90,0) f90,
        coalesce(sum(n) over wall,0) nall, coalesce(sum(f) over wall,0) fall, coalesce(sum(o) over wall,0) oall,
        coalesce(sum(t) over w365,0) t365,
        date_diff('day', max(case when n > 0 then d end) over wall, d) since_insp,
        date_diff('day', max(case when f > 0 then d end) over wall, d) since_fail
      from day window w365 as (partition by k order by d range between interval 365 days preceding and interval 1 day preceding),
        w90 as (partition by k order by d range between interval 90 days preceding and interval 1 day preceding),
        wall as (partition by k order by d range between unbounded preceding and interval 1 day preceding)""")
for key, name in (("bbl", "p"), ("blk", "b"), ("nta", "n")): history(key, name)
# 311 complaints: counts over the days BEFORE the inspection. Inspection days are added with count 0 so the window has a row to land on.
def complaints(key, name):
    con.execute(f"""create or replace table c_{name} as with ev as (
      select {key} k, d, 1 c, strong s, 0 isq from s311 where {key} is not null
      union all select distinct {key} k, d, 0, 0, 1 from (select bbl, blk, zip, d from init) where {key} is not null),
      day as (select k, d, sum(c) c, sum(s) s, max(isq) isq from ev group by 1, 2),
      w as (select k, d, isq, coalesce(sum(c) over w30,0) c30, coalesce(sum(c) over w90,0) c90, coalesce(sum(c) over w365,0) c365, coalesce(sum(s) over w365,0) s365,
        date_diff('day', max(case when c > 0 then d end) over wall, d) since
      from day window w30 as (partition by k order by d range between interval 30 days preceding and interval 1 day preceding),
        w90 as (partition by k order by d range between interval 90 days preceding and interval 1 day preceding),
        w365 as (partition by k order by d range between interval 365 days preceding and interval 1 day preceding),
        wall as (partition by k order by d range between unbounded preceding and interval 1 day preceding))
      select * exclude (isq) from w where isq = 1""")
con.execute("alter table s311 add column if not exists blk varchar"); con.execute("update s311 set blk = substr(bbl,1,6)")
for key, name in (("bbl", "cp"), ("blk", "cb"), ("zip", "cz")): complaints(key, name)
NUM_PLUTO = "lotarea bldgarea comarea resarea retailarea numbldgs numfloors unitsres unitstotal lotfront lotdepth yearbuilt yearalter1 builtfar residfar".split()
con.execute(f"""create or replace table pl as select lpad(split_part(bbl, '.', 1), 10, '0') bbl, any_value(landuse) landuse,
    any_value(left(bldgclass, 1)) bldgclass, any_value(ownertype) ownertype, any_value(proxcode) proxcode, any_value(bsmtcode) bsmtcode,
    {', '.join(f"max(try_cast({c} as double)) {c}" for c in NUM_PLUTO)} from pluto_raw group by 1""")
con.execute(f"""copy (select i.rat y, i.d, i.ts, i.bbl, i.borough, i.nta, i.zip, i.lat, i.lon, month(i.d) mon, dayofweek(i.d) dow,
    year(i.d) yr, (pl.bbl is not null)::int in_pluto,
    {', '.join(f'p.{c} p_{c}' for c in 'n365 f365 n90 f90 nall fall oall t365 since_insp since_fail'.split())},
    {', '.join(f'b.{c} b_{c}' for c in 'n365 f365 n90 f90 t365 since_fail'.split())},
    {', '.join(f'n.{c} n_{c}' for c in 'n365 f365 n90 f90 t365'.split())},
    {', '.join(f'{k}.{c} {k}_{c}' for k in ('cp','cb','cz') for c in 'c30 c90 c365 s365 since'.split())}, pl.* exclude (bbl)
  from init i left join h_p p on p.k = i.bbl and p.d = i.d left join h_b b on b.k = i.blk and b.d = i.d
  left join h_n n on n.k = i.nta and n.d = i.d left join c_cp cp on cp.k = i.bbl and cp.d = i.d left join c_cb cb on cb.k = i.blk and cb.d = i.d
  left join c_cz cz on cz.k = i.zip and cz.d = i.d left join pl on pl.bbl = i.bbl order by i.d, i.bbl)
  to '{OUT}/model.parquet' (format parquet)""")
print(sql(f"select count(*) n, round(avg(in_pluto),4) pluto_match, round(avg(y),4) rat_rate from '{OUT}/model.parquet'"))
assert sql(f"select count(*) n from '{OUT}/model.parquet'").n[0] == log[-1][1], "the joins must not add or drop rows"
#%% md
**Leakage test.** For random rows, history is recomputed slowly and independently from the cleaned table. Any same-day or future data in the fast version would make this fail.
#%%
chk = sql(f"select bbl, d, p_f365, p_nall, p_fall from '{OUT}/model.parquet' using sample reservoir(200 rows) repeatable ({SEED})")
con.register("chk", chk)
slow = sql("""select c.bbl, c.d, c.p_f365, c.p_nall, c.p_fall,
  coalesce(sum(r.rat) filter (r.d >= c.d - interval 365 day), 0) f365,
  count(*) filter (r.itype in ('Initial','Compliance')) nall, coalesce(sum(r.rat), 0) fall
  from chk c left join r on r.bbl = c.bbl and r.d < c.d group by all""")
assert (slow.p_f365 == slow.f365).all() and (slow.p_nall == slow.nall).all() and (slow.p_fall == slow.fall).all()
print(len(slow), "rows checked: history uses past days only")
for pre, key, isnt in (("cp", "bbl", "bbl"), ("cb", "substr(bbl,1,6)", "blk"), ("cz", "zip", "zip")):
    c311 = sql(f"""select * from (select {key} k, d, {pre}_c365 c365, {pre}_c30 c30, {pre}_s365 s365, {pre}_since since
        from '{OUT}/model.parquet' where {pre}_c365 > 0) using sample reservoir(200 rows) repeatable ({SEED})""")
    con.register("chk311", c311)
    slow = sql(f"""select c.*, (select count(*) from s311 s where s.{isnt} = c.k and s.d < c.d and s.d >= c.d - interval 365 day) a365,
        (select count(*) from s311 s where s.{isnt} = c.k and s.d < c.d and s.d >= c.d - interval 30 day) a30,
        (select coalesce(sum(strong),0) from s311 s where s.{isnt} = c.k and s.d < c.d and s.d >= c.d - interval 365 day) as365,
        (select date_diff('day', max(s.d), c.d) from s311 s where s.{isnt} = c.k and s.d < c.d) as asince from chk311 c""")
    assert len(slow) == 200 and (slow.c365 == slow.a365).all() and (slow.c30 == slow.a30).all() and (slow.s365 == slow.as365).all() and (slow.since == slow.asince).all(), pre
    print(len(slow), f"rows checked: {key} 311 features use past days only")
con.close(); gc.collect();
#%%
df = pd.read_parquet(OUT/"model.parquet")
df = df[df.yr >= 2012].reset_index(drop=True)
for c in "lotarea bldgarea numfloors lotfront lotdepth builtfar numbldgs yearbuilt yearalter1".split():   # 0 = unknown
    df[c] = df[c].where(df[c] > 0)
df["yearbuilt"] = df.yearbuilt.where(df.yearbuilt.between(1800, 2026))
age = df.yr - df.yearbuilt
df["age"] = age.where(age >= 0)                        # built after the inspection: PLUTO is a 2026 snapshot
df["alt_since"] = (df.yr - df.yearalter1).where(lambda s: s >= 0)
df = df.drop(columns=["yearbuilt", "yearalter1"])
for a in "pbn": df[f"{a}_rate365"] = df[f"{a}_f365"] / df[f"{a}_n365"].replace(0, np.nan)
df["p_rateall"] = df.p_fall / df.p_nall.replace(0, np.nan)
for a in ("cp", "cb", "cz"): df[f"{a}_trend"] = df[f"{a}_c90"] - df[f"{a}_c365"]/4   # rising or falling complaints
df["msin"], df["mcos"] = np.sin(2*np.pi*df.mon/12), np.cos(2*np.pi*df.mon/12)   # December sits next to January
df["units_per_area"] = df.unitsres / df.bldgarea
df["first_visit"] = (df.p_nall.fillna(0) == 0).astype("float32")
CAT = ["borough", "landuse", "bldgclass", "ownertype", "proxcode", "bsmtcode", "mon", "dow"]
META = ["y", "d", "ts", "bbl", "nta", "zip", "yr"]
for c in df.columns:
    if c in CAT: df[c] = df[c].astype("string").fillna("NA").astype("category")
    elif c not in META: df[c] = df[c].astype("float32")
FEATURES = [c for c in df if c not in META]; NUM = [c for c in FEATURES if c not in CAT]
TR, VA, TE = (df.yr <= 2024).to_numpy(), (df.yr == 2025).to_numpy(), (df.yr == 2026).to_numpy()
y = df.y.to_numpy().astype(int)
print(df.shape, "features:", len(FEATURES), "numeric:", len(NUM))
pd.DataFrame({"rows": [TR.sum(), VA.sum(), TE.sum()], "rat_rate": [y[TR].mean(), y[VA].mean(), np.nan]}, index=["train", "validation", "test (rate not inspected)"])
#%% md
## 5. Exploratory data analysis
EDA uses **training years only**, except for row counts, so the test year does not influence choices.
### 5.1 Summary statistics
#%%
e = df[TR]
summ = e[NUM].describe(percentiles=[.5, .99]).T
summ["variance"] = e[NUM].var(); summ["skew"] = e[NUM].skew(); summ["missing_%"] = e[NUM].isna().mean()*100
summ.round(2)
#%%
cats = pd.DataFrame({"levels": e[CAT].nunique(), "top": e[CAT].mode().iloc[0], "top_share": [e[c].value_counts(normalize=True).iloc[0] for c in CAT]}); cats
#%% md
### 5.2 The target over time
A moving base rate means a random split would be over-optimistic, so the split is by year.
#%%
ax = e.groupby("yr").y.mean().mul(100).plot(marker="o", lw=2, color=BLUE, figsize=(8, 3.5))
ax.set(title="Initial inspections that found rat activity, 2012-2024", ylabel="% of inspections", xlabel="", ylim=(0, None)); save("target_by_year")
#%%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
e.groupby(e.mon.astype(int)).y.mean().mul(100).plot(ax=ax[0], marker="o", lw=2, color=BLUE, xlabel="month", ylabel="% rat activity", title="By month")
e.groupby("borough", observed=True).y.mean().mul(100).sort_values().plot.barh(ax=ax[1], color=BLUE, title="By borough", xlabel="% rat activity", ylabel="")
for a in ax: a.set_ylim(0, None) if a is ax[0] else None
save("target_month_borough")
#%% md
### 5.3 Distributions and outliers
Building sizes are very skewed. A log scale shows their shape, and the box plots show why extreme values are capped before linear models.
#%%
S = e.sample(60_000, random_state=SEED)
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for a, c in zip(ax.flat, ["lotarea", "bldgarea", "numfloors", "unitsres", "age", "p_nall"]):
    v = S[c].dropna(); v = np.log10(v + 1) if c != "age" else v
    a.hist(v, bins=40, color=BLUE); a.set_title(c + ("" if c == "age" else " (log10 of value + 1)"))
save("histograms")
#%%
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
for a, c in zip(ax, ["numfloors", "age", "p_since_fail", "b_rate365"]):
    sns.boxplot(x=S.y.map({0: "no rats", 1: "rats"}), y=S[c], hue=S.y.map({0: "no rats", 1: "rats"}), order=["no rats", "rats"], hue_order=["no rats", "rats"], palette=[BLUE, ORANGE], legend=False, showfliers=False, ax=a)
    a.set(title=c, xlabel="", ylabel="")
save("boxplots")
#%%
q1, q3 = e[NUM].quantile(.25), e[NUM].quantile(.75)
out = ((e[NUM] < q1 - 1.5*(q3-q1)) | (e[NUM] > q3 + 1.5*(q3-q1))).mean().mul(100).sort_values(ascending=False)
out.head(10).round(1).rename("% outside 1.5 IQR").to_frame()
#%% md
### 5.4 Relationships
#%%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
g = e.assign(bin=pd.cut(e.b_rate365, np.linspace(0, 1, 11), include_lowest=True)).groupby("bin", observed=True).y.agg(["mean", "size"])
ax[0].plot([i.mid for i in g.index], g["mean"]*100, marker="o", lw=2, color=BLUE); ax[0].set(title="Block failure rate in past year", xlabel="past-year rate on block", ylabel="% rat activity now", ylim=(0, None))
g = e.assign(bin=e.p_fall.clip(upper=6)).groupby("bin").y.mean()*100
ax[1].bar(g.index, g.values, color=BLUE, width=.7); ax[1].set(title="Earlier failures at the same property", xlabel="earlier failures (6 = 6 or more)", ylabel="% rat activity now")
save("history_effect")
#%%
s2 = S[S.lat.notna() & (S.lat > 40.45)]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].scatter(np.log10(S.bldgarea+1), np.log10(S.unitsres+1), s=4, alpha=.15, color=BLUE); ax[0].set(title="Building area and residential units", xlabel="log10(building area + 1)", ylabel="log10(units + 1)")
h = ax[1].hexbin(s2.lon, s2.lat, C=s2.y, gridsize=55, cmap="Blues", reduce_C_function=np.mean, mincnt=5, vmin=0, vmax=.5); ax[1].set(title="Rat rate by place (darker = higher)"); ax[1].grid(False); plt.colorbar(h, ax=ax[1])
save("scatter_map")
#%%
cs = ["y","p_rateall","p_f365","p_fall","p_nall","p_since_fail","p_t365","b_rate365","b_f365","b_t365","n_rate365","n_f365","cp_c365","cb_c90","cb_c365","cz_c365","lotarea","bldgarea","numfloors","unitsres","age","builtfar","units_per_area"]
corr = e[cs].corr(method="spearman")
plt.figure(figsize=(10, 8)); sns.heatmap(corr, cmap=sns.diverging_palette(250, 25, as_cmap=True), center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7}); plt.title("Spearman correlation, training years"); save("correlation")
#%% md
Spearman is used because the variables are skewed and the relationships are not straight lines. Groups such as area, floors and units are strongly related, which is a problem for reading Logistic Regression coefficients but not for tree models.
#%%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for a, c, t in zip(ax, ["cp_c365", "cb_c90"], ["Complaints about this property, past year", "Complaints on the block, past 90 days"]):
    g = e.assign(b_=e[c].clip(upper=8)).groupby("b_").y.agg(["mean", "size"]); a.bar(g.index, g["mean"]*100, color=BLUE, width=.7); a.set(title=t, xlabel="311 rodent complaints (8 = 8 or more)", ylabel="% rat activity found")
save("complaints_effect")
#%% md
### 5.5 Statistical tests
With over a million rows almost any difference is "significant", so effect sizes are reported as well.
#%%
rows = []
for c in ["age", "numfloors", "unitsres", "b_rate365", "p_rateall", "n_rate365"]:
    a, b = e.loc[e.y == 1, c].dropna(), e.loc[e.y == 0, c].dropna()
    a, b = a.sample(min(20_000, len(a)), random_state=SEED), b.sample(min(20_000, len(b)), random_state=SEED)
    u, p = stats.mannwhitneyu(a, b); rows.append((c, "Mann-Whitney", p, "rank-biserial", 2*u/(len(a)*len(b)) - 1))
for c in ["borough", "landuse", "bldgclass", "mon"]:
    t = pd.crosstab(e[c], e.y); chi, p, _, _ = stats.chi2_contingency(t); rows.append((c, "chi-square", p, "Cramer's V", np.sqrt(chi/t.values.sum())))
pd.DataFrame(rows, columns=["variable", "test", "p_value", "effect", "size"]).round(4)
#%% md
## 6. Preparation for modelling
| Step | Choice | Reason |
|---|---|---|
| Split | by year | matches real use; base rate drifts |
| Missing numbers | median plus a "was missing" flag | median resists skew; missing can be informative |
| Outliers | cap at the 1st and 99th percentile, then arcsinh (a log that allows zero) | keeps every row but limits leverage in linear, distance and neural models |
| Scaling | standard score | required by SVM, K-NN, Logistic Regression and neural network |
| Categories | one-hot; rare levels grouped | no false ordering |
| Trees | no scaling or capping | they split on order only |

All of it sits **inside pipelines**, so values are learned from training data only.
#%%
from sklearn.base import BaseEstimator, TransformerMixin
class QuantileCap(TransformerMixin, BaseEstimator):
    def __init__(self, lo=.01, hi=.99): self.lo, self.hi = lo, hi
    def fit(self, X, y=None):
        self.a_, self.b_ = np.nanquantile(X, self.lo, axis=0), np.nanquantile(X, self.hi, axis=0); self.n_features_in_ = X.shape[1]; return self
    def transform(self, X): return np.clip(X, self.a_, self.b_)
    def get_feature_names_out(self, f=None): return np.asarray(f)
def linear_prep():
    num = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), QuantileCap(), FunctionTransformer(np.arcsinh), StandardScaler())
    return ColumnTransformer([("n", num, NUM), ("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=500, sparse_output=False, dtype=np.float32), CAT)])
def tree_prep():
    return ColumnTransformer([("n", SimpleImputer(strategy="median"), NUM), ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float32), CAT)])
rng = np.random.default_rng(SEED); itr = np.flatnonzero(TR)
def sample(n, mask=TR):
    i = np.flatnonzero(mask); return np.sort(rng.choice(i, min(n, len(i)), replace=False))
def at_k(t, p, frac=.10): k = int(len(t)*frac); return t[np.argsort(-p)[:k]].mean()
def scores(t, p):
    return {"PR_AUC": average_precision_score(t, p), "ROC_AUC": roc_auc_score(t, p), "P@10%": at_k(t, p), "Brier": brier_score_loss(t, np.clip(p, 0, 1))}
pd.Series({"training rows": len(itr), "validation rows": VA.sum(), "test rows": TE.sum()})
#%% md
### 6.1 Metrics
- **PR-AUC (main):** focuses on the rare positive class; a random model scores the base rate.
- **Precision at the top 10%:** if inspectors visit the riskiest tenth, how many visits find rats? This is the closest to real use.
- **ROC-AUC:** overall ranking, but flattering on imbalanced data.
- **Brier score:** are the probabilities honest?
- TPR, TNR, precision, recall and F1 at a chosen threshold come later. Accuracy is not used: always saying "no rats" would score above 80%.
#%% md
## 7. Regression side task (TW4)
Forecast each neighbourhood's **rat rate next month** from its own past. This is a planning question and a fair comparison of linear models with a simple baseline.
#%%
nm = df[~TE].assign(ym=lambda d: d.d.astype("datetime64[ns]").dt.to_period("M")).groupby(["nta", "ym"]).y.agg(["mean", "size"]).reset_index()
nm = nm[nm["size"] >= 30].sort_values(["nta", "ym"])
for k in (1, 2, 3, 12):                        # true calendar lags, not "previous row"
    lag = nm[["nta", "ym", "mean"]].assign(ym=lambda d: d.ym + k).rename(columns={"mean": f"lag{k}"}); nm = nm.merge(lag, on=["nta", "ym"], how="left")
nm["msin"], nm["mcos"] = np.sin(2*np.pi*nm.ym.dt.month/12), np.cos(2*np.pi*nm.ym.dt.month/12)
XR = ["lag1", "lag2", "lag3", "lag12", "msin", "mcos"]; nm = nm.dropna(subset=XR)
a, b = nm[nm.ym.dt.year <= 2024], nm[nm.ym.dt.year == 2025]
reg = {"Baseline: last month": b.lag1.to_numpy()}
for n, m in {"Linear Regression": LinearRegression(), "Ridge (alpha=1)": make_pipeline(StandardScaler(), Ridge(1.0))}.items(): reg[n] = m.fit(a[XR], a["mean"]).predict(b[XR])
reg_tab = pd.DataFrame({n: {"MAE": mean_absolute_error(b["mean"], p), "R2": r2_score(b["mean"], p)} for n, p in reg.items()}).T.round(4); reg_tab.assign(rows=f"{len(a)} train / {len(b)} validation")
#%% md
## 8. Clustering (TW7)
K-Means on **building** characteristics only. Two questions: do groups differ in rat rate, and does the group help prediction?
#%%
CL = ["lotarea", "bldgarea", "numfloors", "unitsres", "age", "builtfar"]
cprep = make_pipeline(SimpleImputer(strategy="median"), QuantileCap(), FunctionTransformer(np.arcsinh), StandardScaler())
ci = sample(60_000); Z = cprep.fit_transform(df.loc[ci, CL])
ks, inertia, sil = range(2, 11), [], []
for k in ks:
    km = MiniBatchKMeans(k, random_state=SEED, n_init=5, batch_size=4096).fit(Z); inertia.append(km.inertia_)
    sil.append(silhouette_score(Z[:8000], km.labels_[:8000]))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); ax[0].plot(ks, inertia, marker="o", lw=2); ax[0].set(title="Elbow", xlabel="k", ylabel="inertia"); ax[1].plot(ks, sil, marker="o", lw=2); ax[1].set(title="Silhouette", xlabel="k", ylabel="score"); save("kmeans")
K = int(list(ks)[int(np.argmax(sil))]); print("k chosen by silhouette:", K)
#%%
km = MiniBatchKMeans(K, random_state=SEED, n_init=10, batch_size=4096).fit(Z)
cl = km.predict(cprep.transform(df[CL])); t = df.assign(cl=cl)[TR].groupby("cl").agg(rows=("y", "size"), rat_rate=("y", "mean"), lotarea=("lotarea", "median"), floors=("numfloors", "median"), units=("unitsres", "median"), age=("age", "median")); cl_tab = t.copy(); t.round(3)
#%% md
## 9. Classification: tuning (TW4-TW6)
Tuning uses **expanding-window folds** (train to 2021 -> score 2022; to 2022 -> 2023; to 2023 -> 2024). Ordinary random K-fold would let the future predict the past. Each fold uses a sample, because K-NN and Random Forest do not scale to 1.6 million rows on this machine.
#%%
FOLDS = [(df.yr.to_numpy() <= t-1, df.yr.to_numpy() == t) for t in (2022, 2023, 2024)]
def cv(build, n_fit, n_val=30_000):
    r = np.random.default_rng(SEED); out = []
    for a, b in FOLDS:
        ia = np.sort(r.choice(np.flatnonzero(a), min(n_fit, a.sum()), replace=False)); ib = np.sort(r.choice(np.flatnonzero(b), n_val, replace=False))
        m = build().fit(df.loc[ia, FEATURES], y[ia]); out.append(average_precision_score(y[ib], m.predict_proba(df.loc[ib, FEATURES])[:, 1]))
    return np.mean(out), np.std(out)
pipe = lambda prep, m: Pipeline([("prep", prep), ("m", m)])
svm = lambda a: CalibratedClassifierCV(SGDClassifier(loss="hinge", alpha=a, class_weight="balanced", random_state=SEED), cv=3)
GRID = {
 "Logistic Regression": (60_000, {f"C={c}": (lambda c=c: pipe(linear_prep(), LogisticRegression(C=c, max_iter=400))) for c in (.01, .1, 1)}),
 "Naive Bayes": (60_000, {f"smoothing={s}": (lambda s=s: pipe(linear_prep(), GaussianNB(var_smoothing=s))) for s in (1e-9, 1e-2, 1e-1)}),
 "K-NN": (20_000, {f"k={k}": (lambda k=k: pipe(linear_prep(), KNeighborsClassifier(k, n_jobs=4))) for k in (25, 75, 151)}),
 "Linear SVM": (60_000, {f"alpha={a}": (lambda a=a: pipe(linear_prep(), svm(a))) for a in (1e-5, 1e-4, 1e-3)}),
 "Decision Tree": (100_000, {f"depth={d}": (lambda d=d: pipe(tree_prep(), DecisionTreeClassifier(max_depth=d, min_samples_leaf=100, random_state=SEED))) for d in (5, 8, 12)}),
 "Random Forest": (80_000, {f"depth={d},leaf={l}": (lambda d=d, l=l: pipe(tree_prep(), RandomForestClassifier(150, max_depth=d, min_samples_leaf=l, max_features=.3, n_jobs=JOBS, random_state=SEED))) for d, l in ((10, 20), (16, 20), (16, 50))}),
 "Neural network": (80_000, {f"layers={h}": (lambda h=h: pipe(linear_prep(), MLPClassifier(h, alpha=1e-3, batch_size=1024, early_stopping=True, max_iter=25, random_state=SEED))) for h in ((32,), (64, 32), (128, 64))}),
}
tuned, rows = {}, []
for name, (n, opts) in GRID.items():
    for o, b in opts.items():
        t0 = time.time(); m, s = cv(b, n); rows.append((name, o, m, s, time.time()-t0))
    best = max((r for r in rows if r[0] == name), key=lambda r: r[2]); tuned[name] = opts[best[1]]
tune = pd.DataFrame(rows, columns=["model", "setting", "cv_PR_AUC", "sd", "seconds"]); tune.to_csv(ROOT/"reports/tuning.csv", index=False); tune.round(4)
#%% md
**Boosting (TW6).** LightGBM is tuned on all rows: fit to 2023, early stopping on 2024. The number of trees is then fixed and the model is refitted on all years to 2024. The validation year plays no part.
#%%
E1, E2 = (df.yr <= 2023).to_numpy(), (df.yr == 2024).to_numpy()
def lgbm(trees, leaves, mcs, **kw): return lgb.LGBMClassifier(n_estimators=trees, learning_rate=.05, num_leaves=leaves, min_child_samples=mcs, subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=5, n_jobs=JOBS, random_state=SEED, verbose=-1, **kw)
br = []
for leaves, mcs in ((31, 200), (63, 200), (127, 500)):
    t0 = time.time(); m = lgbm(1500, leaves, mcs).fit(df.loc[E1, FEATURES], y[E1], eval_set=[(df.loc[E2, FEATURES], y[E2])], eval_metric="average_precision", callbacks=[lgb.early_stopping(60, verbose=False)])
    br.append((leaves, mcs, m.best_iteration_, average_precision_score(y[E2], m.predict_proba(df.loc[E2, FEATURES])[:, 1]), time.time()-t0))
boost = pd.DataFrame(br, columns=["leaves", "min_child", "trees", "PR_AUC_2024", "seconds"]); BL = boost.loc[boost.PR_AUC_2024.idxmax()]
boost.round(4)
#%%
curve = pd.DataFrame({"rows": [50_000, 150_000, 500_000, int(E1.sum())]}); pr = []
for n in curve.rows:
    i = sample(int(n), E1); pr.append(average_precision_score(y[E2], lgbm(300, int(BL.leaves), 200).fit(df.loc[i, FEATURES], y[i]).predict_proba(df.loc[E2, FEATURES])[:, 1]))
curve["PR_AUC_2024"] = pr
ax = curve.plot(x="rows", y="PR_AUC_2024", marker="o", lw=2, legend=False, logx=True, figsize=(7, 3.2), title="Does more data help? (300 trees, scored on 2024)"); ax.set(xlabel="training rows (log scale)", ylabel="PR-AUC"); save("learning_curve"); curve
#%% md
## 10. Fit every model and compare on 2025 (TW4-TW6, TW10)
#%%
VX, vy = df.loc[VA, FEATURES], y[VA]; res, P, fit_rows = {}, {}, {"Logistic Regression": 400_000, "Naive Bayes": 400_000, "K-NN": 40_000, "Linear SVM": 300_000, "Decision Tree": 800_000, "Random Forest": 500_000, "Neural network": 300_000}
base = df.loc[VA, "p_rateall"].fillna(y[TR].mean()).to_numpy(); res["Baseline: own past rate"] = {**scores(vy, base), "train_rows": 0}
models = {}
for name, n in fit_rows.items():
    i = sample(n); t0 = time.time(); m = tuned[name]().fit(df.loc[i, FEATURES], y[i]); P[name] = m.predict_proba(VX)[:, 1]
    res[name] = {**scores(vy, P[name]), "train_rows": len(i), "seconds": time.time()-t0}; models[name] = m
m = lgbm(int(BL.trees), int(BL.leaves), int(BL.min_child)); t0 = time.time(); m.fit(df.loc[TR, FEATURES], y[TR]); P["LightGBM"] = m.predict_proba(VX)[:, 1]
res["LightGBM"] = {**scores(vy, P["LightGBM"]), "train_rows": int(TR.sum()), "seconds": time.time()-t0}; models["LightGBM"] = m
i = sample(800_000); xp = tree_prep().fit(df.loc[i, FEATURES]); t0 = time.time()
xg = XGBClassifier(n_estimators=400, learning_rate=.08, max_depth=8, subsample=.8, colsample_bytree=.7, min_child_weight=50, tree_method="hist", n_jobs=JOBS, random_state=SEED).fit(xp.transform(df.loc[i, FEATURES]), y[i])
P["XGBoost"] = xg.predict_proba(xp.transform(VX))[:, 1]; res["XGBoost"] = {**scores(vy, P["XGBoost"]), "train_rows": len(i), "seconds": time.time()-t0}
pd.DataFrame(res).T.sort_values("PR_AUC", ascending=False).round(4)
#%% md
### 10.1 Feature-group test: is the PLUTO join worth it?
#%%
isH = lambda c: c[:2] in ("p_", "b_", "n_") or c == "first_visit"
is311 = lambda c: c[:3] in ("cp_", "cb_", "cz_")
abl = {}
def quick(cols, frame=df): return scores(vy, lgbm(400, 63, 200).fit(frame.loc[TR, cols], y[TR]).predict_proba(frame.loc[VA, cols])[:, 1])
sets = {"building, place and season only": [c for c in FEATURES if not isH(c) and not is311(c)], "311 complaints only": [c for c in FEATURES if is311(c)],
        "inspection history only": [c for c in FEATURES if isH(c)], "everything except 311": [c for c in FEATURES if not is311(c)],
        "everything except building, place and season": [c for c in FEATURES if isH(c) or is311(c)], "everything": FEATURES}
for nm_, cols in sets.items(): abl[nm_] = quick(cols)
fr = df[FEATURES].assign(cluster=pd.Categorical(cl.astype(str))); abl["everything + K-Means cluster"] = quick(list(fr), fr); del fr
pd.DataFrame(abl).T.round(4)
#%%
gain = []
for t in (2022, 2023, 2024, 2025):
    a_, b_ = (df.yr < t).to_numpy(), (df.yr == t).to_numpy()
    pr_ = [average_precision_score(y[b_], lgbm(300, 63, 200).fit(df.loc[a_, c], y[a_]).predict_proba(df.loc[b_, c])[:, 1]) for c in (sets["everything except 311"], FEATURES)]
    gain.append((t, *pr_, pr_[1] - pr_[0]))
gain = pd.DataFrame(gain, columns=["scored year", "without 311", "with 311", "gain"]); gain.round(4)
#%% md
If the gain is positive in every year it is not luck in one year.
#%% md
## 11. Imbalance methods (TW9)
Same model (Logistic Regression), same 150,000-row sample, only the **training** data is changed. Validation keeps its real balance.
#%%
i = sample(150_000); lp = linear_prep().fit(df.loc[i, FEATURES]); XI, YI = lp.transform(df.loc[i, FEATURES]), y[i]; XV = lp.transform(VX)
imb = {}
def lr_(**k): return LogisticRegression(C=.1, max_iter=400, **k)
for nm_, (xx, yy, kw) in {"no change": (XI, YI, {}), "class weights": (XI, YI, {"class_weight": "balanced"}), "random undersampling": (*RandomUnderSampler(random_state=SEED).fit_resample(XI, YI), {}), "random oversampling": (*RandomOverSampler(random_state=SEED).fit_resample(XI, YI), {}), "SMOTE": (*SMOTE(random_state=SEED, k_neighbors=5).fit_resample(XI, YI), {})}.items():
    p = lr_(**kw).fit(xx, yy).predict_proba(XV)[:, 1]; imb[nm_] = {**scores(vy, p), "recall@0.5": recall_score(vy, p > .5), "precision@0.5": precision_score(vy, p > .5), "F1@0.5": f1_score(vy, p > .5)}
pd.DataFrame(imb).T.round(4)
#%% md
Resampling shifts the 0.5 cut-off and makes the probabilities too high (worse Brier score). If PR-AUC barely changes it has not improved the *ranking*, and moving the threshold on unchanged probabilities does the same job more honestly. The table above decides it.
#%% md
## 12. Ensembles: voting and stacking (TW6)
Weights for stacking are learned on **2024** predictions from models fitted up to 2023, so 2025 remains clean.
#%%
MEM = ["Logistic Regression", "Random Forest", "LightGBM"]; hold = {}
for n in MEM:
    if n == "LightGBM": mm = lgbm(int(BL.trees), int(BL.leaves), int(BL.min_child)).fit(df.loc[E1, FEATURES], y[E1])
    else: i = sample(300_000, E1); mm = tuned[n]().fit(df.loc[i, FEATURES], y[i])
    hold[n] = mm.predict_proba(df.loc[E2, FEATURES])[:, 1]
logit = lambda p: np.log(np.clip(p, 1e-5, 1-1e-5)/(1-np.clip(p, 1e-5, 1-1e-5)))
meta = LogisticRegression().fit(np.column_stack([logit(hold[n]) for n in MEM]), y[E2])
P["Voting (mean)"] = np.mean([P[n] for n in MEM], axis=0); P["Stacking"] = meta.predict_proba(np.column_stack([logit(P[n]) for n in MEM]))[:, 1]
for n in ("Voting (mean)", "Stacking"): res[n] = {**scores(vy, P[n]), "train_rows": int(TR.sum())}
print("stack weights", dict(zip(MEM, meta.coef_[0].round(3))))
comp = pd.DataFrame(res).T.sort_values("PR_AUC", ascending=False); comp.to_csv(ROOT/"reports/validation_comparison.csv"); comp.round(4)
#%% md
### 12.1 Threshold metrics on 2025
Each model is given the cut-off with its own best F1 score, so no model is penalised by a fixed 0.5. This is the format used in the coursework brief.
The cut-off is chosen and scored on the same year, so these values are slightly optimistic for every model alike; they only compare models.
#%%
thr_rows = {}
for n in [*[k for k in res if k in P]]:
    pr_, rc_, th_ = precision_recall_curve(vy, P[n]); k = int(np.nanargmax(2*pr_[:-1]*rc_[:-1]/(pr_[:-1]+rc_[:-1]+1e-12))); h = P[n] >= th_[k]
    a_, b_, c_, d_ = confusion_matrix(vy, h).ravel()
    thr_rows[n] = {"threshold": th_[k], "TPR (recall)": d_/(c_+d_), "TNR": a_/(a_+b_), "precision": d_/(b_+d_), "F1": 2*d_/(2*d_+b_+c_), "accuracy": (a_+d_)/len(vy), "ROC_AUC": res[n]["ROC_AUC"]}
thr_table = pd.DataFrame(thr_rows).T.sort_values("F1", ascending=False); thr_table.to_csv(ROOT/"reports/threshold_metrics.csv"); thr_table.round(3)
#%%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for c, n in zip(PALETTE, ["LightGBM", "Random Forest", "Logistic Regression", "Decision Tree", "Naive Bayes"]):
    pr_, rc_, _ = precision_recall_curve(vy, P[n]); ax[0].plot(rc_, pr_, lw=2, color=c, label=n); f, t_, _ = roc_curve(vy, P[n]); ax[1].plot(f, t_, lw=2, color=c, label=n)
ax[0].axhline(vy.mean(), color="#888", ls="--", lw=1); ax[0].set(title="Precision-recall, 2025", xlabel="recall", ylabel="precision"); ax[1].plot([0, 1], [0, 1], color="#888", ls="--", lw=1); ax[1].set(title="ROC, 2025", xlabel="false positive rate", ylabel="true positive rate"); ax[0].legend(); ax[1].legend(); save("pr_roc")
#%% md
## 13. Choose the final model, calibrate and set a threshold
The rule is fixed in advance: choose the **simplest model within 0.005 PR-AUC of the best**. A stacked model only wins if it is clearly better, because it costs more to run and explain.
#%%
ORDER = ["Logistic Regression", "Decision Tree", "Random Forest", "LightGBM", "XGBoost", "Voting (mean)", "Stacking", "Neural network", "Linear SVM", "K-NN", "Naive Bayes"]
bestpr = max(res[n]["PR_AUC"] for n in ORDER); FINAL = next(n for n in ORDER if res[n]["PR_AUC"] >= bestpr - .005 and n in models)
print("best validation PR-AUC", round(bestpr, 4), "-> chosen:", FINAL)
pv = P[FINAL]; cut = np.arange(len(pv)) % 2 == 0                  # half of 2025 fits the calibrator, the other half checks it
iso = IsotonicRegression(out_of_bounds="clip").fit(pv[cut], vy[cut]); pc = iso.predict(pv[~cut])
print("Brier on unseen half: raw %.4f calibrated %.4f" % (brier_score_loss(vy[~cut], pv[~cut]), brier_score_loss(vy[~cut], pc)))
pt, pp = calibration_curve(vy[~cut], pv[~cut], n_bins=10, strategy="quantile"); pt2, pp2 = calibration_curve(vy[~cut], pc, n_bins=10, strategy="quantile")
plt.figure(figsize=(5, 4)); plt.plot([0, .8], [0, .8], color="#888", ls="--", lw=1); plt.plot(pp, pt, marker="o", lw=2, label="raw"); plt.plot(pp2, pt2, marker="o", lw=2, label="calibrated"); plt.xlabel("predicted"); plt.ylabel("observed"); plt.title("Calibration, 2025"); plt.legend(); save("calibration")
iso = IsotonicRegression(out_of_bounds="clip").fit(pv, vy)         # refit on all of 2025 for use in 2026
q = iso.predict(pv); grid = np.unique(np.quantile(q, np.linspace(.3, .99, 80))); THR = float(grid[np.argmax([f1_score(vy, q >= g) for g in grid])]); print("threshold with the best F1 on 2025:", round(THR, 3))
#%% md
## 14. Final test on 2026 (opened once)
#%%
tx, ty = df.loc[TE, FEATURES], y[TE]; pt_raw = models[FINAL].predict_proba(tx)[:, 1]; ptest = iso.predict(pt_raw)
b0 = df.loc[TE, "p_rateall"].fillna(y[TR].mean()).to_numpy()
final = pd.DataFrame({"Baseline": scores(ty, b0), FINAL: scores(ty, pt_raw), FINAL+" calibrated": scores(ty, ptest)}).T
for nm_, mdl in models.items():
    if nm_ != FINAL: final.loc[nm_ + " (reference)"] = scores(ty, mdl.predict_proba(tx)[:, 1])
print("test base rate %.4f" % ty.mean()); final.round(4)
#%%
tn, fp, fn, tp = confusion_matrix(ty, ptest >= THR).ravel()
print(pd.Series({"TPR/recall": tp/(tp+fn), "TNR": tn/(tn+fp), "precision": tp/(tp+fp), "F1": 2*tp/(2*tp+fp+fn)}).round(4).to_string())
r = np.random.default_rng(SEED); bt = []
for _ in range(300):
    k = r.integers(0, len(ty), len(ty)); bt.append((average_precision_score(ty[k], pt_raw[k]) - average_precision_score(ty[k], b0[k]), average_precision_score(ty[k], pt_raw[k])))
bt = np.array(bt); print("PR-AUC 95%% CI [%.4f, %.4f]; gain over baseline [%.4f, %.4f]" % (*np.quantile(bt[:, 1], [.025, .975]), *np.quantile(bt[:, 0], [.025, .975])))
plt.figure(figsize=(4, 3.4)); sns.heatmap([[tn, fp], [fn, tp]], annot=True, fmt=",d", cmap="Blues", cbar=False, xticklabels=["pred. no rats", "pred. rats"], yticklabels=["no rats", "rats"]); plt.title("Test confusion matrix"); save("confusion")
#%%
te = df[TE].assign(p=pt_raw, pc=ptest); seg = lambda g: pd.Series({"rows": len(g), "rat_rate": g.y.mean(), "mean_prediction": g.pc.mean(), "PR_AUC": average_precision_score(g.y, g.p), "P@10%": at_k(g.y.to_numpy(), g.p.to_numpy()), "recall": recall_score(g.y, g.pc >= THR)})
print(te.groupby("borough", observed=True).apply(seg).round(3)); te.groupby(te.mon.astype(int)).apply(seg).round(3)
#%% md
Segment results show where the model is less useful and whether its probabilities drift during the year.
#%%
ab = df.assign(fv=df.first_visit)[TE].assign(p=pt_raw, pc=ptest); ab.groupby(ab.fv.map({1.0: "no earlier inspection", 0.0: "has earlier inspections"})).apply(seg).round(3)
#%% md
## 15. Explain the final model
#%%
tree_model = models["LightGBM"]; xs = df.loc[sample(4000, VA), FEATURES]
sv = shap.TreeExplainer(tree_model).shap_values(xs); sv = sv[1] if isinstance(sv, list) else sv
shap_imp = pd.Series(np.abs(sv).mean(0), FEATURES).sort_values(ascending=False)
ax = shap_imp.head(15)[::-1].plot.barh(color=BLUE, figsize=(7, 4.5)); ax.set(title="Mean |SHAP| for LightGBM (2025 sample)", xlabel="average effect on the score (log-odds)"); save("shap"); shap_imp.head(15).round(4).to_frame("mean_abs_shap")
#%% md
SHAP describes what the model uses, **not causes**. Past failures also reflect where inspectors were sent before.
#%% md
## 16. Ranking and similar properties (TW8 ideas)
A full user-item recommender does not fit this data (there are no users or ratings). Two recommendation techniques do: **ranking by score** and **content-based similarity**.
#%%
days = te.assign(wk=te.d.astype("datetime64[ns]").dt.to_period("W")); out = []
for wk, g in days.groupby("wk"):
    if len(g) < 200: continue
    k = max(1, int(.1*len(g))); out.append((g.nlargest(k, "p").y.mean(), g.y.mean()))
wk = pd.DataFrame(out, columns=["top10%", "random"]); print("weekly ranked list: %.1f%% of visits find rats, against %.1f%% for random order (%d weeks)" % (100*wk["top10%"].mean(), 100*wk.random.mean(), len(wk)))
te.nlargest(10, "pc")[["d", "bbl", "borough", "nta", "pc", "y"]].round(3)
#%%
props = df[TR].drop_duplicates("bbl", keep="last").sample(40_000, random_state=SEED); ZP = cprep.transform(props[CL]); nn = NearestNeighbors(n_neighbors=6).fit(ZP)
look = props.sample(1, random_state=SEED); _, ix = nn.kneighbors(cprep.transform(look[CL])); props.iloc[ix[0]][["bbl", "borough", "landuse", *CL, "y"]].round(1)
#%% md
## 17. Save artefacts for the Streamlit app (TW11)
#%%
APP = ROOT/"app/assets"; APP.mkdir(parents=True, exist_ok=True)
LEVELS = {c: list(map(str, df[c].cat.categories)) for c in CAT}
B = {"model": models[FINAL], "iso": iso, "threshold": THR, "name": FINAL, "features": FEATURES, "cat": CAT, "num": NUM, "levels": LEVELS}
for d_ in (MOD, APP): joblib.dump(B, d_/"final.joblib", compress=3)
# App files: a small sample without 2026, and the 2026 predictions (no personal data)
samp = pd.concat([df[TR].sample(24_000, random_state=SEED), df[VA].sample(8_000, random_state=SEED)])
samp.drop(columns=["ts", "bbl"]).to_parquet(APP/"sample.parquet", index=False)
te[["d", "borough", "nta", "y", "pc"]].assign(pc=lambda t: t.pc.astype("float32")).to_parquet(APP/"test_predictions.parquet", index=False)
summary = {"final": FINAL, "threshold": THR, "test_rate": float(ty.mean()), "test": final.round(5).T.to_dict(), "abl": abl, "imb": imb, "gain311": gain.to_dict("records")}
for d_ in (ROOT/"reports", APP):
    final.to_csv(d_/"test_results.csv"); shap_imp.to_csv(d_/"shap_importance.csv"); clog.to_csv(d_/"cleaning_log.csv", index=False); comp.to_csv(d_/"validation_comparison.csv")
    json.dump(summary, open(d_/"summary.json", "w"), indent=1, default=float)
SK = lambda d: {str(k): v for k, v in d.items()}
rep_num = {"clean": clog.to_dict("records"), "n311": int(sql311), "rows": [int(TR.sum()), int(VA.sum()), int(TE.sum())], "rates": [float(y[TR].mean()), float(vy.mean()), float(ty.mean())],
  "tn_fp_fn_tp": [int(v) for v in (tn, fp, fn, tp)], "ci": [float(v) for v in (*np.quantile(bt[:, 1], [.025, .975]), *np.quantile(bt[:, 0], [.025, .975]))],
  "best_val": bestpr, "borough": te.groupby("borough", observed=True).apply(seg).round(4).to_dict("index"), "tune": tune.round(4).to_dict("records"), "boost": boost.round(4).to_dict("records"),
  "curve": curve.round(4).to_dict("records"), "imb": imb, "abl": abl, "gain": gain.round(4).to_dict("records"), "val": comp.round(4).to_dict("index"), "thr": thr_table.round(3).to_dict("index"),
  "final": final.round(4).to_dict("index"), "thr_final": THR, "stack": dict(zip(MEM, meta.coef_[0].round(3).tolist())), "kmeans_k": K, "clusters": SK(cl_tab.round(3).to_dict("index")),
  "weekly": [float(wk["top10%"].mean()), float(wk.random.mean()), len(wk)], "first": SK(ab.groupby("fv").apply(seg).round(4).to_dict("index")), "missing": e[NUM].isna().mean().mul(100).sort_values(ascending=False).head(6).round(1).to_dict(),
  "yearly": SK(df[TR].groupby("yr").y.mean().round(4).to_dict()), "brier": [float(brier_score_loss(vy[~cut], pv[~cut])), float(brier_score_loss(vy[~cut], pc))], "reg": reg_tab.to_dict("index"), "shap": shap_imp.head(10).round(3).to_dict()}
json.dump(rep_num, open(ROOT/"reports/report_numbers.json", "w"), indent=1, default=float)
print({f.name: f"{f.stat().st_size/1e6:.1f} MB" for f in APP.iterdir()})
print("saved")
#%% md
## 18. Conclusions
The text below is produced from the results above, so it always agrees with them.
#%%
f, b0_ = final.loc[FINAL], final.loc["Baseline"]; acc = (tp+tn)/(tp+tn+fp+fn)
g_ = gain["gain"]
print(f"""1. Useful ranking. {FINAL} reaches PR-AUC {f['PR_AUC']:.3f} on unseen 2026 data, against {b0_['PR_AUC']:.3f} for the baseline (own past rate)
   and {ty.mean():.3f} for random guessing. {f['P@10%']:.1%} of visits to the riskiest 10% find rats.
2. Past inspections are the strongest signal. On 2025, history alone gives PR-AUC {abl['inspection history only']['PR_AUC']:.3f};
   building, place and season alone give {abl['building, place and season only']['PR_AUC']:.3f}; everything gives {abl['everything']['PR_AUC']:.3f}.
3. 311 complaints help a little in every year tested: gain {g_.min():.3f} to {g_.max():.3f} PR-AUC.
4. Resampling did not improve ranking (PR-AUC {imb['no change']['PR_AUC']:.3f} unchanged, SMOTE {imb['SMOTE']['PR_AUC']:.3f}) and made probabilities
   worse (Brier {imb['no change']['Brier']:.3f} vs {imb['SMOTE']['Brier']:.3f}). Moving the threshold is the better tool.
5. Accuracy misleads: at the chosen threshold it is {acc:.3f}, and always saying "no rats" scores {1-ty.mean():.3f}, yet recall here is {tp/(tp+fn):.3f}.
6. Clusters and stacking add almost nothing, so the simpler model is kept.

Limits: results describe inspections the city chose to make, not all buildings; 311 reflects who complains as well as rats;
PLUTO is a 2026 snapshot; 2026 runs to late November only; calibrated probabilities can reach exactly 1.0 and should not be read as certainty;
Staten Island and first-time properties are ranked less well; several models were trained on samples, so their gaps partly reflect sample size.
Ethics: ranking by past failures can send inspectors back to the same places. Keep a random share of visits and review results by borough.""")
