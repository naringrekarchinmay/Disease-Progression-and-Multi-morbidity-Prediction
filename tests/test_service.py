"""Tests for the prediction service (service/).

The service runs in its own process because it loads XGBoost (see conftest.py).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.data import features_path, load_clean_data
from research.lead_time import UNIVERSAL_PANEL
from service.features import REFERENCE_RANGES, Admission, Medication, Patient, to_features
from service.smoke import CASES
from src.data_cleaning import make_condition_events
from src.features import TARGET_COLUMNS

CUTOFF = pd.Timestamp("2021-12-31")
ONE_CONDITION = CASES[0]["request"]


def requests_from_raw(ids: list[str]) -> dict[str, dict]:
    """Training patients written as service requests, from the raw tables up to the cutoff."""
    data = load_clean_data("panel")
    def rows(table, date_col):
        part = table[table["patient_id"].isin(ids) & (table[date_col] <= CUTOFF)]
        return part.assign(**{date_col: part[date_col].dt.strftime("%Y-%m-%d")})
    def by_patient(table, columns):
        return {pid: g[columns].to_dict("records") for pid, g in table.groupby("patient_id")}

    diagnoses = by_patient(rows(make_condition_events(data["diagnoses"]), "visit_date"),
                           ["visit_date", "condition", "visit_type", "provider_specialty"])
    labs = rows(data["lab_results"], "test_date")
    labs = labs.assign(visit=labs.groupby(["patient_id", "test_date", "test_name"]).cumcount())
    labs = labs.pivot(index=["patient_id", "test_date", "visit"], columns="test_name", values="value").reset_index()
    labs = by_patient(labs, ["test_date", *UNIVERSAL_PANEL])
    medications = by_patient(rows(data["medications"], "start_date"), list(Medication.model_fields))
    admissions = by_patient(rows(data["outcomes"], "admission_date"), list(Admission.model_fields))
    records = ["diagnoses", "lab_visits", "medications", "admissions"]
    patients = data["patients"].set_index("patient_id").loc[ids]
    patients = patients[[c for c in Patient.model_fields if c not in [*records, "as_of"]]].to_dict("index")
    return {pid: {"as_of": "2021-12-31", **patients[pid], "diagnoses": diagnoses.get(pid, []),
                  "lab_visits": labs.get(pid, []), "medications": medications.get(pid, []),
                  "admissions": admissions.get(pid, [])} for pid in ids}


def test_features_match_the_training_table():
    if not features_path("panel").exists() or not (ROOT / "data" / "lab_results.csv").exists():
        pytest.skip("needs the raw CSVs and the panel feature table")
    table = pd.read_csv(features_path("panel"))
    table = table[table["baseline_condition_count"] < 2].sample(300, random_state=0).set_index("patient_id")
    assert (table["lab_test_count"] == 0).any() and (table["medication_count"] == 0).any()
    assert set(table["baseline_condition_count"]) == {0, 1} and (table["prior_hospitalization_count"] > 0).any()
    columns = [c for c in table.columns if c not in TARGET_COLUMNS]
    for pid, request in requests_from_raw(list(table.index)).items():
        row = to_features(Patient(**request), columns).iloc[0]
        pd.testing.assert_series_equal(row, table.loc[pid, columns], check_names=False, check_index_type=False,
                                       check_dtype=False, rtol=1e-9, atol=1e-9)


def test_lab_tests_are_the_universal_panel():
    assert set(REFERENCE_RANGES) == set(UNIVERSAL_PANEL)


DIAGNOSIS, LAB_VISIT, MEDICATION = (ONE_CONDITION[k][0] for k in ["diagnoses", "lab_visits", "medications"])


@pytest.mark.parametrize("change, message", [
    ({"diagnoses": [DIAGNOSIS, {**DIAGNOSIS, "condition": "asthma"}]}, "at most one condition"),
    ({"diagnoses": [{**DIAGNOSIS, "condition": "gout"}]}, "Input should be"),
    ({"diagnoses": [{**DIAGNOSIS, "visit_date": "2022-01-01"}]}, "no later than as_of"),
    ({"diagnoses": [{**DIAGNOSIS, "visit_date": "2017-12-31"}]}, "must be dated after"),
    ({"diagnoses": []}, "not among the diagnoses"),
    ({"medications": [{**MEDICATION, "start_date": "2018-01-05"}]}, "starts before its diagnosis"),
    ({"lab_visits": [{**LAB_VISIT, "glucose_fasting": 5.6}]}, "greater than or equal to 40"),
    ({"lab_visits": [{**LAB_VISIT, "sodium": float("nan")}]}, "finite number"),
    ({"smoking_status": "sometimes"}, "Input should be"),
    ({"hba1c": 6.1}, "Extra inputs"),
])
def test_rejects_what_the_model_was_not_trained_for(change, message):
    with pytest.raises(ValidationError, match=message):
        Patient(**{**ONE_CONDITION, **change})


def test_running_service_returns_the_expected_risks():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "service.app:app", "--port", port], cwd=ROOT,
                              env={**os.environ, "OMP_NUM_THREADS": "1"})
    try:
        subprocess.run([sys.executable, "-m", "service.smoke", f"http://127.0.0.1:{port}"], cwd=ROOT, check=True,
                       timeout=90)
    finally:
        server.terminate()
        server.wait(timeout=10)
