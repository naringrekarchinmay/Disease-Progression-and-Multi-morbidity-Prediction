"""Score XGBoost, GRU and Transformer under each lab version (ISEM 735, task 31).

Reads the predictions written by research/lab_version_torch.py and research/lab_version_xgb.py (and, for the
original version, tasks 24 and 29), and applies the task 29 RQ1 rule per version. Protocol:
research/lab_version_models_notes.md. Loads neither torch nor XGBoost.

    python -m research.lab_version_ci
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

import run_pipeline as rp
from research.calibration import write_results
from research.lab_version_paths import ALL_VERSIONS, MODELS, SETTINGS, predictions_path
from research.scheduling import TARGET
from research.seed_paths import SEEDS
from research.stats_ci import bootstrap_indices, bootstrap_metrics, delong, paired_difference, summarize


def load(version: str, setting: str, seed: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    frames = {m: pd.read_parquet(predictions_path(version, setting, m, seed)).set_index("patient_id") for m in MODELS}
    ids = frames["XGBoost"].index
    y = frames["XGBoost"]["y_true"].to_numpy()
    for m, f in frames.items():
        assert len(f) == len(ids) and (f.loc[ids, "y_true"].to_numpy() == y).all(), f"{version} {setting} {m}"
    return y, {m: frames[m].loc[ids, "y_score"].to_numpy() for m in MODELS}


def decision(lo: float, hi: float) -> str:
    if lo > 0:
        return "holds (XGBoost ahead)"
    if hi < 0:
        return "reversed (sequence model ahead)"
    return "no difference"


def score_version(version: str, setting: str, idx: np.ndarray) -> list[dict]:
    y, s = load(version, setting, 42)
    rows = []
    for metric, fn in [("roc_auc", roc_auc_score), ("brier", brier_score_loss)]:
        boot = bootstrap_metrics(y, s, idx, metric)
        for m in MODELS:
            rows.append({"lab_version": version, "setting": setting, "comparison": m, "metric": metric,
                         **summarize(fn(y, s[m]), boot[m].to_numpy())})
    for b in ["GRU", "Transformer"]:
        d = delong(y, s["XGBoost"], s[b])
        rows.append({"lab_version": version, "setting": setting, "comparison": f"XGBoost - {b}", "metric": "roc_auc",
                     **paired_difference(y, s["XGBoost"], s[b], idx), "delong_p": d["p_value"]})
    better = max(["GRU", "Transformer"], key=lambda m: roc_auc_score(y, s[m]))
    d = next(r for r in rows if r["comparison"] == f"XGBoost - {better}")
    rows.append({**d, "comparison": f"RQ1 rule: XGBoost - better sequence model ({better})",
                 "decision": decision(d["ci_low"], d["ci_high"])})
    return rows


def seed_rows(version: str, setting: str) -> list[dict]:
    out = []
    for seed in SEEDS:
        y, s = load(version, setting, seed)
        out.append({"lab_version": version, "setting": setting, "seed": seed,
                    **{f"{m} roc_auc": roc_auc_score(y, s[m]) for m in MODELS}})
    return out


def main() -> None:
    start = time.perf_counter()
    n = len(load("original", "default", 42)[0])
    idx = bootstrap_indices(n)
    rows, seeds = [], []
    for version in ALL_VERSIONS:
        for setting in SETTINGS:
            rows += score_version(version, setting, idx)
            seeds += seed_rows(version, setting)
            print(f"{version} {setting} scored | {time.perf_counter() - start:.0f}s", flush=True)
    table = pd.DataFrame(rows)
    seed_table = pd.DataFrame(seeds)
    for m in ["GRU", "Transformer"]:
        seed_table[f"XGBoost - {m}"] = seed_table["XGBoost roc_auc"] - seed_table[f"{m} roc_auc"]
    rp.save_metrics(table, rp.TABLES_DIR / "lab_version_models.csv")
    rp.save_metrics(seed_table, rp.TABLES_DIR / "lab_version_seeds.csv")

    with pd.option_context("display.width", 220, "display.max_columns", 20):
        auc = table[(table.metric == "roc_auc") & table.comparison.isin(MODELS)]
        print(auc.pivot_table(index=["setting", "comparison"], columns="lab_version", values="estimate")
              [ALL_VERSIONS].round(4))
        diffs = table[table.comparison.str.startswith(("XGBoost -", "RQ1"))]
        print(diffs[["lab_version", "setting", "comparison", "estimate", "ci_low", "ci_high", "delong_p", "decision"]]
              .round(4).to_string(index=False))
        agg = seed_table.groupby(["lab_version", "setting"]).agg(
            gru_sd=("GRU roc_auc", "std"), transformer_sd=("Transformer roc_auc", "std"),
            xgb_ahead_of_gru=("XGBoost - GRU", lambda x: int((x > 0).sum())),
            xgb_ahead_of_transformer=("XGBoost - Transformer", lambda x: int((x > 0).sum())))
        print(agg.round(4))

    log = table.assign(target=TARGET, model=table["lab_version"] + " " + table["setting"] + " " + table["comparison"]
                       + " " + table["metric"])
    write_results(log, task="31", seed=rp.RANDOM_STATE, metrics=["estimate", "ci_low", "ci_high"],
                  notes="three models per lab version, default and task 29 tuned settings; 2,000-resample paired "
                        "bootstrap; seeds in outputs/tables/lab_version_seeds.csv")
    print(f"total {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
