"""Tests for simulator version 2 (research/simulator_v2.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import simulator as sim
from research import simulator_v2 as v2


def _params():
    labs = pd.DataFrame({"healthy_mean": 1.0, "healthy_sd": 1.0, "diagnosed_mean": 2.0, "floor": 0.0},
                        index=pd.Index(["glucose_fasting", "HbA1c", "creatinine", "eGFR", "LDL",
                                        "total_cholesterol", "BNP"], name="test_name"))
    return sim.SimulatorParams(labs=labs, incidence={}, med_rate={}, med_pool=pd.DataFrame())


def test_only_the_six_tests_change_and_the_input_is_not_mutated():
    base, real = _params(), pd.read_csv(v2.LABS_CSV, index_col="test_name")
    new = v2.nhanes_params(base)
    assert (base.labs["healthy_mean"] == 1).all()
    pd.testing.assert_series_equal(new.labs.loc["BNP"], base.labs.loc["BNP"])
    assert new.labs["healthy_sd"].drop("BNP").to_dict() == real["within_sd"].to_dict()
    assert new.labs["diagnosed_mean"].drop("BNP").to_dict() == real["undiagnosed_mean"].to_dict()
    assert v2.nhanes_params(base, "between").labs["healthy_sd"].drop("BNP").to_dict() == real["healthy_sd"].to_dict()


def test_undiagnosed_share_counts_only_conditions_that_have_begun():
    d = pd.DataFrame({"condition": "type2_diabetes", "onset_month": [10, 20, 30, 70, float("nan")],
                      "diagnosis_month": [15, 65, float("nan"), 80, float("nan")]})
    assert v2.undiagnosed_share(d, 60)["type2_diabetes"] == pytest.approx(2 / 3)


def test_a_win_needs_both_intervals_and_every_level():
    rows = [("base", True, True), ("W x0.5", True, False)]
    t = pd.DataFrame([{"factor": f, "beta": b, "lambda": 200.0, "reward": "all conditions", "adaptive_wins": a,
                       "wins_by_replicate_interval": r or b == 1.0} for f, a, r in rows for b in (0.5, 1.0)])
    got = v2.robust(t)[200.0].droplevel("reward")
    assert not got[0.5] and got[1.0]


def test_committed_results_match_the_notes():
    main = pd.read_csv(v2.rp.TABLES_DIR / "simulator_v2.csv")
    main = main[main["reward"] != "break-even vs never"]
    assert not main.loc[(main["beta"] == 0) & (main["lambda"] <= 200), "adaptive_wins"].astype(bool).any()
    got = v2.robust(main)
    assert got.loc[("all conditions", 1.0), 200.0] and got.loc[("without hyperlipidemia", 1.0), 200.0]
    assert not got.loc[("all conditions", 0.5), 200.0]
    checks = pd.read_csv(v2.rp.TABLES_DIR / "simulator_v2_validation.csv")
    assert (checks.loc[checks["scored"] & (checks["beta"] == 0), "passed"] == 1).all()
