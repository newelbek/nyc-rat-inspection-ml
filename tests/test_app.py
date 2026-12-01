"""Smoke tests: every page loads without errors, and the saved model matches its reported score."""
import glob, sys
from pathlib import Path
import pandas as pd, pytest
from streamlit.testing.v1 import AppTest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"app"))
@pytest.mark.parametrize("f", ["app/Home.py"] + sorted(glob.glob(str(ROOT/"app/pages/*.py"))))
def test_page(f):
    a = AppTest.from_file(str(ROOT/f) if not f.startswith("/") else f, default_timeout=120).run()
    assert not a.exception and not a.error
def test_train_button():
    a = AppTest.from_file(str(ROOT/"app/pages/3_Train_Models.py"), default_timeout=300).run()
    for m in ("Logistic Regression", "Naive Bayes", "Decision Tree", "Random Forest", "LightGBM"):
        a.selectbox[0].set_value(m).run(); a.button[0].click().run(); assert not a.exception, m
def test_predict_matches_scores():
    import common, joblib
    from sklearn.metrics import average_precision_score
    b = joblib.load(ROOT/"app/assets/final.joblib"); d = pd.read_parquet(ROOT/"app/assets/sample.parquet"); v = d[d.yr == 2025]
    raw, cal = common.predict(v, b); print("2025 sample PR-AUC", average_precision_score(v.y, raw))
    assert abs(average_precision_score(v.y, raw) - .5645) < .03 and cal.min() >= 0 and cal.max() <= 1
def test_column_order_does_not_matter():
    import common, joblib, numpy as np
    b = joblib.load(ROOT/"app/assets/final.joblib"); d = pd.read_parquet(ROOT/"app/assets/sample.parquet").head(200)
    assert np.allclose(common.predict(d, b)[0], common.predict(d[d.columns[::-1]], b)[0])
def test_no_2026_in_sample(): assert pd.read_parquet(ROOT/"app/assets/sample.parquet").yr.max() == 2025
