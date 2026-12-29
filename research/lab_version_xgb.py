"""XGBoost seeds on the panel lab versions (ISEM 735, task 31). Protocol: research/lab_version_models_notes.md.

Default = weighted XGBoost + isotonic (`fit_calibrated_xgboost`), as in Table 2's default column.
Tuned = task 29's best settings, unweighted, + isotonic, as `research.hparam_xgb.refit`.

    python -m research.lab_version_xgb

This module loads XGBoost, so it must never import torch.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from research.calibration import calibration_splits, fit_calibrated_xgboost
from research.data import load_features
from research.hparam_paths import load_best
from research.hparam_xgb import make_xgboost
from research.lab_version_paths import PANEL_VERSIONS, predictions_path
from research.scheduling import TARGET, baseline_path
from research.seed_paths import SEEDS


def fit_one(setting: str, splits: dict, seed: int):
    if setting == "default":
        return fit_calibrated_xgboost(splits, seed=seed)[1]
    X_fit, y_fit = splits["fit"]
    X_val, y_val = splits["validation"]
    base = make_xgboost(X_fit, load_best("XGBoost"), seed).fit(X_fit, y_fit)
    return CalibratedClassifierCV(FrozenEstimator(base), method="isotonic").fit(X_val, y_val)


def main() -> None:
    start = time.perf_counter()
    for version in PANEL_VERSIONS:
        features = load_features(lab_version=version)
        splits = calibration_splits(features, TARGET)
        X_test, y_test = splits["test"]
        ids = features.loc[X_test.index, "patient_id"]
        for setting in ["default", "tuned"]:
            for seed in SEEDS:
                path = predictions_path(version, setting, "XGBoost", seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                score = fit_one(setting, splits, seed).predict_proba(X_test)[:, 1]
                pd.DataFrame({"patient_id": ids, "y_true": y_test, "y_score": score}).to_parquet(path, index=False)
        # Protocol check 1: default seed 42 reproduces the saved task 23 predictions.
        saved = pd.read_parquet(baseline_path(version))
        new = pd.read_parquet(predictions_path(version, "default", "XGBoost", 42))
        assert saved["patient_id"].tolist() == new["patient_id"].tolist()
        gap = float(np.abs(saved["y_score"].to_numpy() - new["y_score"].to_numpy()).max())
        print(f"{version}: XGBoost default seed 42 vs task 23, max gap {gap:.2e} | "
              f"{time.perf_counter() - start:.0f}s", flush=True)
        assert gap < 1e-9


if __name__ == "__main__":
    main()
