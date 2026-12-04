"""Tests for the SHAP explanation of the deployed XGBoost (research/shap_xgb.py, task 30).

Helpers run in-process; anything that loads XGBoost runs in a fresh interpreter (tests/conftest.py).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.shap_xgb import FAMILIES, age_band_table, collapse, family, family_importance, importance, source_feature


@pytest.mark.parametrize("feature, expected", [
    ("age", "age"), ("sex", "demographics and vitals"), ("insurance_type", "demographics and vitals"),
    ("bmi", "demographics and vitals"), ("charlson_index", "diagnoses"), ("baseline_condition_count", "diagnoses"),
    ("baseline_dx_copd", "diagnoses"), ("baseline_visit_count", "utilization"), ("baseline_visit_type_count", "utilization"),
    ("baseline_specialty_count", "utilization"), ("prior_mean_los", "utilization"), ("medication_count", "medications"),
    ("med_indication_asthma", "medications"), ("lab_max_bnp", "labs"),
])
def test_family(feature, expected):
    assert family(feature) == expected


def test_every_real_feature_maps_to_one_source():
    sources = ["age", "sex", "smoking_status", "insurance_type", "baseline_visit_count", "baseline_visit_type_count"]
    names = ["numeric__age", "numeric__baseline_visit_count", "numeric__baseline_visit_type_count",
             "categorical__sex_F", "categorical__smoking_status_Never", "categorical__insurance_type_Medicare"]
    assert [source_feature(n, sources) for n in names] == [
        "age", "baseline_visit_count", "baseline_visit_type_count", "sex", "smoking_status", "insurance_type"]
    with pytest.raises(ValueError):
        source_feature("numeric__unknown", sources)


def test_collapse_sums_one_hot_columns_and_keeps_row_totals():
    contribs = np.array([[0.5, 0.1, -0.2], [-0.3, 0.0, 0.4]])
    out = collapse(contribs, ["numeric__age", "categorical__sex_F", "categorical__sex_M"], ["age", "sex"])
    assert list(out.columns) == ["age", "sex"]
    np.testing.assert_allclose(out["sex"], [-0.1, 0.4])
    np.testing.assert_allclose(out.sum(axis=1), contribs.sum(axis=1))


def test_importance_ranks_and_shares():
    values = pd.DataFrame({"age": [1.0, -1.0], "lab_max_bnp": [0.1, -0.3], "sex": [0.0, 0.0]})
    table = importance(values)
    assert table["feature"].tolist() == ["age", "lab_max_bnp", "sex"]
    assert table["rank"].tolist() == [1, 2, 3]
    assert table["share"].sum() == pytest.approx(1.0)
    fam = family_importance(table).set_index("family")
    assert list(fam.index) == FAMILIES
    assert fam.loc["age", "share"] == pytest.approx(1 / 1.2)
    assert fam.loc["medications", "share"] == 0


def test_age_band_table():
    values = pd.DataFrame({"age": [-1.0, -1.0, 1.0], "lab_max_bnp": [0.0, 0.2, 0.0]})
    out = age_band_table(values, margin=np.array([-2.0, -1.0, 1.0]), risk=np.array([0.1, 0.45, 0.7]),
                         age=pd.Series([30, 40, 85])).set_index("age_band")
    assert out.loc["<50", "n"] == 2 and out.loc["80+", "n"] == 1 and out.loc["50-64", "n"] == 0
    assert out.loc["<50", "shap_age"] == pytest.approx(-1.0)
    assert out.loc["<50", "shap_labs"] == pytest.approx(0.1)
    assert out.loc["<50", "share_within_0_1_of_half"] == pytest.approx(0.5)
    assert out.loc["80+", "mean_risk"] == pytest.approx(0.7)


def test_tree_shap_adds_up_on_a_real_calibrated_pipeline():
    """Fit the repo's calibrated XGBoost on toy data and check additivity and the unwrap, in a subprocess."""
    code = """
import numpy as np, pandas as pd, sys
sys.path.insert(0, '.')
from tests.test_calibration import make_fake_features
from research.calibration import calibration_splits, fit_calibrated_xgboost
from research.shap_xgb import inner_pipeline, tree_shap
features = make_fake_features(n=600)
splits = calibration_splits(features, 'multimorbidity_progression')
base, calibrated = fit_calibrated_xgboost(splits)
X_test, _ = splits['test']
pipe = inner_pipeline(calibrated)
assert pipe is base
values, margin = tree_shap(pipe, X_test)
assert sorted(values.columns) == sorted(X_test.columns), values.columns
raw = pipe.predict_proba(X_test)[:, 1]
np.testing.assert_allclose(1 / (1 + np.exp(-margin)), raw, atol=1e-5)
assert values['signal'].abs().mean() == values.abs().mean().max()
print('ok')
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("ok")


def test_age_band_splits_diagnoses_and_intervals_bracket_the_estimate():
    rng = np.random.default_rng(0)
    n = 800
    values = pd.DataFrame({"age": rng.normal(size=n), "charlson_index": rng.normal(size=n),
                           "baseline_condition_count": rng.normal(size=n), "baseline_dx_copd": rng.normal(size=n)})
    margin, risk, age = values.sum(axis=1).to_numpy(), rng.random(n), pd.Series(rng.integers(20, 95, n))
    from research.shap_xgb import age_band_intervals
    point = age_band_table(values, margin, risk, age).set_index("age_band")
    parts = point[["shap_diagnoses: charlson_index", "shap_diagnoses: condition_count", "shap_diagnoses: dx flags"]]
    np.testing.assert_allclose(parts.sum(axis=1), point["shap_diagnoses"])
    ci = age_band_intervals(values, margin, risk, age, n_boot=50).set_index("age_band")
    for col in ["mean_risk", "shap_age", "share_within_0_1_of_half"]:
        assert ((ci[f"{col}_ci_low"] <= point[col]) & (point[col] <= ci[f"{col}_ci_high"])).all()
