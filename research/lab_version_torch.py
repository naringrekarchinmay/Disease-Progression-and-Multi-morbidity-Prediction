"""GRU and Transformer on the panel lab versions (ISEM 735, task 31). Protocol: research/lab_version_models_notes.md.

    python -m research.lab_version_torch            # check, then both panel versions
    python -m research.lab_version_torch --check    # only the reproduction check on the original version

This module uses torch, so it must never load XGBoost.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from research.data import SEQUENCES_PATH, load_clean_data, load_features
from research.gru_model import predict_proba, sequence_splits, split_tensors, training_vocabulary
from research.hparam_paths import DEFAULTS, load_best
from research.hparam_torch import fit
from research.lab_version_paths import PANEL_VERSIONS, SEQUENCE_MODELS, SETTINGS, predictions_path, sequences_path
from research.seed_paths import SEEDS
from research.seed_paths import predictions_path as task24_path


def build_or_load_sequences(lab_version: str) -> pd.DataFrame:
    """Event sequences for a lab version, built with the same builder as sequences_leakfree.parquet."""
    if lab_version == "original":
        return pd.read_parquet(SEQUENCES_PATH, columns=["patient_id", "date", "token"])
    path = sequences_path(lab_version)
    if not path.exists():
        from src.sequences import build_sequences

        events = build_sequences(load_clean_data(lab_version))
        events.to_parquet(path, index=False)
    return pd.read_parquet(path, columns=["patient_id", "date", "token"])


def prepare(lab_version: str, reference_splits: dict | None = None) -> dict:
    features = load_features(lab_version=lab_version)
    events = build_or_load_sequences(lab_version)
    splits = sequence_splits(features)
    if reference_splits is not None:
        for name, (ids, y) in reference_splits.items():
            assert splits[name][0] == ids and (splits[name][1] == y).all(), f"{lab_version}: {name} split differs"
    fit_ids, _ = splits["fit"]
    token_to_id = training_vocabulary(events, fit_ids)
    fit_rows = features.set_index("patient_id").loc[fit_ids]
    age_mean, age_std = float(fit_rows["age"].mean()), float(fit_rows["age"].std())
    vocab_size = max(token_to_id.values()) + 1
    tensors = {name: split_tensors(features, events, ids, token_to_id, vocab_size, age_mean, age_std)
               for name, (ids, _) in splits.items()}
    lab_tokens = sum(t.startswith("LAB:") for t in token_to_id)
    print(f"{lab_version}: {len(events):,} events, vocabulary {vocab_size} ({lab_tokens} lab tokens)", flush=True)
    return {"splits": splits, "tensors": tensors, "vocab_size": vocab_size}


def params_for(model: str, setting: str) -> dict:
    return dict(DEFAULTS[model]) if setting == "default" else load_best(model)


def run_one(model: str, setting: str, data: dict, seed: int) -> pd.DataFrame:
    trained, history = fit(model, params_for(model, setting), data, seed)
    test_ids, y_test = data["splits"]["test"]
    out = pd.DataFrame({"patient_id": test_ids, "y_true": y_test,
                        "y_score": predict_proba(trained, data["tensors"]["test"])})
    out.attrs["epochs"] = len(history)
    return out


def reproduction_check(data: dict) -> None:
    """Protocol check 2: GRU default seed 42 through this code path reproduces task 24's file."""
    new = run_one("GRU", "default", data, 42)
    old = pd.read_parquet(task24_path("GRU", 42))
    assert new["patient_id"].tolist() == old["patient_id"].tolist()
    gap = float(np.abs(new["y_score"].to_numpy() - old["y_score"].to_numpy()).max())
    print(f"check: GRU default seed 42 on original, max gap to task 24 = {gap:.2e}", flush=True)
    assert gap < 1e-6, "the new code path does not reproduce task 24's GRU"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only run the reproduction check")
    args = parser.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)
    start = time.perf_counter()
    original = prepare("original")
    reproduction_check(original)
    if args.check:
        return
    for version in PANEL_VERSIONS:
        data = prepare(version, reference_splits=original["splits"])
        for setting in SETTINGS:
            for model in SEQUENCE_MODELS:
                for seed in SEEDS:
                    path = predictions_path(version, setting, model, seed)
                    if path.exists():
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    out = run_one(model, setting, data, seed)
                    out.to_parquet(path, index=False)
                    print(f"  {version} {setting} {model} seed {seed}: {out.attrs['epochs']} epochs | "
                          f"{time.perf_counter() - start:.0f}s", flush=True)
    print(f"total {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
