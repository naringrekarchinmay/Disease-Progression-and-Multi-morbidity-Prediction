"""Tests for the task 31 helpers (research/lab_version_paths.py, research/lab_version_ci.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import hparam_paths, seed_paths
from research import lab_version_ci as ci
from research.lab_version_paths import OUT_DIR, predictions_path


def test_original_version_points_at_the_existing_task_24_and_29_files():
    assert predictions_path("original", "default", "GRU", 42) == seed_paths.predictions_path("GRU", 42)
    assert predictions_path("original", "tuned", "XGBoost", 3) == hparam_paths.predictions_path("XGBoost", 3)
    assert predictions_path("panel_w", "tuned", "Transformer", 1) == OUT_DIR / "panel_w" / "tuned" / "transformer_seed1.parquet"


@pytest.mark.parametrize("lo, hi, expected", [(0.001, 0.01, "holds (XGBoost ahead)"), (-0.01, 0.01, "no difference"),
                                               (-0.02, -0.001, "reversed (sequence model ahead)")])
def test_decision_rule(lo, hi, expected):
    assert ci.decision(lo, hi) == expected


def test_load_refuses_mismatched_labels(tmp_path, monkeypatch):
    ids = [f"p{i}" for i in range(6)]
    y = np.array([0, 1, 0, 1, 1, 0])
    for m in ci.MODELS:
        labels = y if m != "GRU" else 1 - y
        pd.DataFrame({"patient_id": ids, "y_true": labels, "y_score": np.linspace(0, 1, 6)}).to_parquet(tmp_path / f"{m}.parquet")
    monkeypatch.setattr(ci, "predictions_path", lambda v, s, m, seed: tmp_path / f"{m}.parquet")
    with pytest.raises(AssertionError):
        ci.load("panel", "default", 42)


def test_scoring_picks_the_better_sequence_model_and_applies_the_rule(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 2, n)
    signal = y + rng.normal(0, 1, n)
    scores = {"XGBoost": signal, "GRU": signal + rng.normal(0, 3, n), "Transformer": signal + rng.normal(0, 0.5, n)}
    for m, s in scores.items():
        pd.DataFrame({"patient_id": [f"p{i}" for i in range(n)], "y_true": y,
                      "y_score": 1 / (1 + np.exp(-s))}).to_parquet(tmp_path / f"{m}.parquet")
    monkeypatch.setattr(ci, "predictions_path", lambda v, s, m, seed: tmp_path / f"{m}.parquet")
    rows = pd.DataFrame(ci.score_version("panel", "default", ci.bootstrap_indices(n, n_boot=200)))
    rule = rows[rows.comparison.str.startswith("RQ1 rule")].iloc[0]
    assert "(Transformer)" in rule.comparison
    assert rule.decision == ci.decision(rule.ci_low, rule.ci_high)
