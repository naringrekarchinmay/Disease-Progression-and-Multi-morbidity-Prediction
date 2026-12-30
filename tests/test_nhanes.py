"""Tests for the NHANES lab values (research/nhanes.py). Hand-built data; no download needed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import nhanes


def test_egfr_matches_the_published_equation():
    # At creatinine = kappa both power terms are 1, so eGFR = 142 x 0.9938^age (x 1.012 for women).
    got = nhanes.egfr_2021([0.7, 0.9, 1.8], [50, 50, 50], np.array([True, False, False]))
    base = 142 * 0.9938**50
    np.testing.assert_allclose(got, [base * 1.012, base, base * 2**-1.2])


def test_past_criterion_needs_every_test():
    d = pd.DataFrame({"glucose_fasting": [126, 100, 100, np.nan], "HbA1c": [5.0, 6.5, 6.4, 9.0],
                      "eGFR": [59.9, 60, np.nan, 90], "LDL": [160, 159, np.nan, 100]})
    assert nhanes.past_criterion(d, "type2_diabetes").tolist()[:3] == [1, 1, 0]
    assert np.isnan(nhanes.past_criterion(d, "type2_diabetes").iloc[3])
    assert nhanes.past_criterion(d, "chronic_kidney_disease").tolist()[:2] == [1, 0]
    assert nhanes.past_criterion(d, "hyperlipidemia").tolist()[:2] == [1, 0]


def test_standardise_gives_each_cell_its_target_share():
    d = pd.DataFrame({"age": [30, 30, 85, 85], "female": [True, True, False, False], "w": [1.0, 3.0, 5.0, 5.0]})
    target = pd.Series({"0F": 0.75, "5M": 0.25})
    w = nhanes.standardise(d, "w", target)
    assert w[:2].sum() / w.sum() == pytest.approx(0.75)
    assert w[1] / w[0] == pytest.approx(3)  # survey weights still count inside a cell


def test_within_person_ignores_unpaired_results():
    out = nhanes.within_person(pd.Series([100.0, 100.0, np.nan]), pd.Series([102.0, 98.0, 500.0]))
    assert out["n_pairs"] == 2
    assert out["within_sd"] == pytest.approx(np.sqrt(2))


def test_read_fixed_takes_positions_from_the_input_statement(tmp_path, monkeypatch):
    monkeypatch.setattr(nhanes, "RAW_DIR", tmp_path)
    (tmp_path / "x.sas").write_text("  LENGTH\n   SEQN  7\n   T  3\n  INPUT\n   SEQN  1-3\n   T  4\n   V  5-7\n")
    (tmp_path / "x.dat").write_text("0011126\n0022 99\n")
    out = nhanes.read_fixed("x", {"SEQN": "SEQN", "T": "told", "V": "v"})
    assert out.index.tolist() == [1, 2]
    assert out["told"].tolist() == [1, 2] and out["v"].tolist() == [126, 99]


def test_committed_table_reproduces_published_figures():
    checks = pd.read_csv(nhanes.CHECKS_CSV)
    dm = checks[(checks["sample"] == "2021 to 2023") & (checks["condition"] == "type2_diabetes")].iloc[0]
    assert dm["told"] == pytest.approx(0.113, abs=0.002)  # NCHS Data Brief 516
    assert dm["undiagnosed"] == pytest.approx(0.045, abs=0.002)
    labs = pd.read_csv(nhanes.LABS_CSV, index_col="test_name")
    assert labs.loc["glucose_fasting", "within_cv"] == pytest.approx(0.057, abs=0.004)  # Selvin et al. (2007)
    assert labs.loc["HbA1c", "within_cv"] == pytest.approx(0.036, abs=0.004)
