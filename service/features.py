"""Request format of the prediction service, and its conversion to the model's features.

The features come from the function that built the training table (src/features.py), so a patient sent
to the service is scored on the same inputs as in training. Requests the model was not trained for are
rejected: two or more conditions, records outside the four-year history, or medication started before
its condition was diagnosed (research/leak_notes.md). This module does not load the model.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.features import TARGET_COLUMNS, build_patient_features

HISTORY_YEARS = 4  # training used records from 2018 to 2021
HORIZON_YEARS = 3  # and predicted 2022 to 2024

Condition = Literal[
    "anxiety", "asthma", "atrial_fibrillation", "chronic_kidney_disease", "copd", "coronary_artery_disease",
    "depression", "heart_failure", "hyperlipidemia", "hypertension", "hypothyroidism", "obesity",
    "osteoarthritis", "type1_diabetes", "type2_diabetes",
]
# The training data has no medication for these two.
NO_MEDICATION = {"obesity", "type1_diabetes"}

# The eight tests drawn at every training visit, with the data's reference ranges.
REFERENCE_RANGES = {
    "ALT": (7.0, 56.0), "AST": (10.0, 40.0), "WBC": (4.5, 11.0), "creatinine": (0.6, 1.2),
    "glucose_fasting": (70.0, 99.0), "hemoglobin": (12.0, 17.5), "potassium": (3.5, 5.0), "sodium": (136.0, 145.0),
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Diagnosis(Strict):
    visit_date: date
    condition: Condition
    visit_type: Literal["telehealth", "outpatient", "emergency", "inpatient"]
    provider_specialty: Literal["internal_medicine", "nephrology", "endocrinology", "family_medicine",
                                "cardiology", "pulmonology", "psychiatry"]


class LabVisit(Strict):
    """All eight tests, in US units. The limits catch values sent in other units."""
    test_date: date
    ALT: float = Field(ge=1, le=1000, description="U/L")
    AST: float = Field(ge=1, le=1000, description="U/L")
    WBC: float = Field(ge=1, le=50, description="K/uL")
    creatinine: float = Field(ge=0.2, le=20, description="mg/dL")
    glucose_fasting: float = Field(ge=40, le=600, description="mg/dL")
    hemoglobin: float = Field(ge=4, le=25, description="g/dL")
    potassium: float = Field(ge=2, le=8, description="mEq/L")
    sodium: float = Field(ge=110, le=170, description="mEq/L")


class Medication(Strict):
    medication: str = Field(min_length=1, max_length=100)
    indication: Condition
    start_date: date
    duration_days: int = Field(ge=1, le=365)
    adherence_pct: float = Field(ge=0, le=100)
    is_generic: bool


class Admission(Strict):
    admission_date: date
    length_of_stay_days: int = Field(ge=1, le=365)
    icu_admission: bool
    readmitted_30d: bool


class Patient(Strict):
    as_of: date = Field(ge=date(1900, 1, 1), le=date(2100, 1, 1), description="Risk is predicted from this date.")
    age: int = Field(ge=18, le=110, description="The training ages are undated and taken as age at the end of 2024.")
    sex: Literal["F", "M"]
    bmi: float = Field(ge=10, le=80)
    systolic_bp: int = Field(ge=60, le=260)
    diastolic_bp: int = Field(ge=30, le=160)
    heart_rate: int = Field(ge=30, le=220)
    temperature_f: float = Field(ge=90, le=110)
    smoking_status: Literal["never", "former", "current"]
    alcohol_use: Literal["none", "light", "moderate", "heavy"]
    exercise_level: Literal["sedentary", "light", "moderate", "vigorous"]
    insurance_type: Literal["commercial", "medicaid", "medicare", "uninsured", "tricare"]
    charlson_index: int = Field(ge=0, le=37, description="In the training data this undated score already reflects "
                                "later diagnoses, so a score known today is likely to give too low a risk.")
    diagnoses: Annotated[list[Diagnosis], Field(max_length=200)] = []
    lab_visits: Annotated[list[LabVisit], Field(max_length=200)] = []
    medications: Annotated[list[Medication], Field(max_length=200)] = []
    admissions: Annotated[list[Admission], Field(max_length=200)] = []

    @model_validator(mode="after")
    def check_history(self) -> Patient:
        start = (pd.Timestamp(self.as_of) - pd.DateOffset(years=HISTORY_YEARS)).date()
        dates = ([d.visit_date for d in self.diagnoses] + [v.test_date for v in self.lab_visits]
                 + [m.start_date for m in self.medications] + [a.admission_date for a in self.admissions])
        if any(not start < day <= self.as_of for day in dates):
            raise ValueError(f"every record must be dated after {start} and no later than as_of ({self.as_of})")
        if len({d.condition for d in self.diagnoses}) > 1:
            raise ValueError("the model only covers patients with at most one condition so far")
        first_diagnosis = min((d.visit_date for d in self.diagnoses), default=None)
        for med in self.medications:
            if med.indication in NO_MEDICATION:
                raise ValueError(f"the training data has no medication for {med.indication}")
            if first_diagnosis is None or med.indication != self.diagnoses[0].condition:
                raise ValueError(f"medication for {med.indication}, which is not among the diagnoses")
            if med.start_date < first_diagnosis:
                raise ValueError(f"medication for {med.indication} starts before its diagnosis")
        return self


def to_features(patient: Patient, columns: list[str]) -> pd.DataFrame:
    """One feature row, in the model's column order."""
    def table(rows: list[dict], names: list[str]) -> pd.DataFrame:
        return pd.DataFrame([{"patient_id": "request", **row} for row in rows], columns=["patient_id", *names])

    records = {"diagnoses", "lab_visits", "medications", "admissions"}
    labs = []
    for visit in patient.lab_visits:
        for test, (low, high) in REFERENCE_RANGES.items():
            value = getattr(visit, test)
            labs.append({"test_date": visit.test_date, "test_name": test, "value": value,
                         "is_abnormal": int(not low <= value <= high),
                         "delta_from_normal": round(value - (low + high) / 2, 3)})
    features = build_patient_features(
        patients=table([patient.model_dump(exclude=records | {"as_of"})],
                       [name for name in Patient.model_fields if name not in records | {"as_of"}]),
        diagnoses=table([{**d.model_dump(exclude={"condition"}), "primary_diagnosis": d.condition}
                         for d in patient.diagnoses],
                        ["visit_date", "visit_type", "primary_diagnosis", "primary_icd10", "secondary_diagnoses",
                         "secondary_icd10s", "provider_specialty"]),
        lab_results=table(labs, ["test_date", "test_name", "value", "is_abnormal", "delta_from_normal"]),
        medications=table([m.model_dump() for m in patient.medications], list(Medication.model_fields)),
        outcomes=table([a.model_dump() for a in patient.admissions], list(Admission.model_fields)),
        cutoff_date=str(patient.as_of),
        horizon_end=str(patient.as_of),
    ).drop(columns=["patient_id", *TARGET_COLUMNS])

    # A flag column exists here only for the condition sent. As in the training table, the other flags are 0
    # when the patient has any record of that kind and missing when there is none.
    row = features.reindex(columns=columns)
    for prefix, rows in [("baseline_dx_", patient.diagnoses), ("med_indication_", patient.medications)]:
        flags = [c for c in columns if c.startswith(prefix)]
        row[flags] = row[flags].fillna(0) if rows else np.nan
    return row
