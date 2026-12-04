"""Paths shared by the task 31 modules (research/lab_version_models_notes.md).

research/lab_version_torch.py and research/lab_version_xgb.py run in separate processes, so this module
imports neither torch nor XGBoost.
"""

from __future__ import annotations

import run_pipeline as rp
from research import hparam_paths, seed_paths

PANEL_VERSIONS = ["panel", "panel_w"]
ALL_VERSIONS = ["original", *PANEL_VERSIONS]
SETTINGS = ["default", "tuned"]
MODELS = ["XGBoost", "GRU", "Transformer"]
SEQUENCE_MODELS = ["GRU", "Transformer"]
OUT_DIR = rp.PROJECT_ROOT / "data" / "processed" / "lab_version_predictions"


def sequences_path(lab_version: str):
    return rp.PROJECT_ROOT / "data" / "processed" / f"sequences_{lab_version}.parquet"


def predictions_path(lab_version: str, setting: str, model: str, seed: int):
    """Original-version predictions are the existing task 24 / task 29 files."""
    if lab_version == "original":
        module = seed_paths if setting == "default" else hparam_paths
        return module.predictions_path(model, seed)
    return OUT_DIR / lab_version / setting / f"{model.lower()}_seed{seed}.parquet"
