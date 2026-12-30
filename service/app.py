"""Prediction service: the risk that a patient with at most one condition reaches two within three years.

    uvicorn service.app:app

The model is the calibrated XGBoost of research/lab_constraint.py ("panel" labs), unchanged. This module
loads XGBoost, so it must never import torch.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from service.features import HORIZON_YEARS, Patient, to_features

NOTICE = ("Trained on synthetic patients. Not clinical evidence and not for use in care. In this data, patients with "
          "no condition yet progress more often than patients with one, which is an artifact of how it was generated.")

model = joblib.load(Path(__file__).with_name("model.joblib"))
app = FastAPI(title="Multimorbidity risk (synthetic data)", description=NOTICE)


class Prediction(BaseModel):
    risk: float
    predicted_until: date
    notice: str = NOTICE


@app.exception_handler(RequestValidationError)
def refuse(request: Request, error: RequestValidationError) -> JSONResponse:
    # The default answer repeats the input, which exposes patient data and fails on NaN.
    return JSONResponse({"detail": [{k: e[k] for k in ("type", "loc", "msg")} for e in error.errors()]}, 422)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(patient: Patient) -> Prediction:
    risk = model.predict_proba(to_features(patient, list(model.feature_names_in_)))[0, 1]
    until = pd.Timestamp(patient.as_of) + pd.DateOffset(years=HORIZON_YEARS)
    return Prediction(risk=float(risk), predicted_until=until.date())
