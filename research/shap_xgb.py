"""SHAP explanations for the deployed XGBoost (ISEM 735, task 30). Protocol: research/shap_notes.md.

Explains the saved calibrated multimorbidity model for each lab version, on the full test split, with
exact TreeSHAP from XGBoost's own `pred_contribs`. Values are log-odds of the inner (uncalibrated,
class-weighted) model; isotonic calibration is monotone, so signs and rankings carry over.

    python -m research.shap_xgb

This module loads XGBoost, so it must never import torch.
"""

from __future__ import annotations

import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_pipeline as rp
from research.calibration import calibration_splits, fit_calibrated_xgboost, write_results
from research.data import load_features
from research.equity import AGE_BINS, AGE_LABELS
from research.scheduling import TARGET, baseline_path, model_path
from research.seed_paths import SEEDS

LAB_VERSIONS = ["original", "panel", "panel_w"]
FAMILIES = ["age", "demographics and vitals", "diagnoses", "utilization", "medications", "labs"]
CATEGORICAL = ["sex", "smoking_status", "alcohol_use", "exercise_level", "insurance_type"]
AMBIGUITY_WIDTH = 0.1
TOP_K = 10


def family(feature: str) -> str:
    """Feature family of a source column (protocol section 1)."""
    if feature == "age":
        return "age"
    if feature.startswith("lab_"):
        return "labs"
    if feature.startswith(("medication_", "med_indication_")):
        return "medications"
    if feature.startswith(("baseline_dx_",)) or feature in ("charlson_index", "baseline_condition_count"):
        return "diagnoses"
    if feature.startswith(("baseline_visit", "baseline_specialty", "prior_")):
        return "utilization"
    return "demographics and vitals"


def source_feature(transformed_name: str, sources: list[str]) -> str:
    """Map a ColumnTransformer output name ('numeric__age', 'categorical__sex_F') to its source column."""
    name = transformed_name.split("__", 1)[-1]
    if name in sources:
        return name
    matches = [s for s in sources if name.startswith(s + "_")]
    if len(matches) != 1:
        raise ValueError(f"cannot map {transformed_name!r} to one source column: {matches}")
    return matches[0]


def collapse(contribs: np.ndarray, transformed_names: list[str], sources: list[str]) -> pd.DataFrame:
    """Sum per-column SHAP values (bias column excluded) back to source features."""
    mapped = [source_feature(n, sources) for n in transformed_names]
    frame = pd.DataFrame(contribs, columns=transformed_names)
    return frame.T.groupby(mapped, sort=False).sum().T


def importance(shap_values: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature, its share of the total and its rank (1 = largest)."""
    mean_abs = shap_values.abs().mean()
    table = pd.DataFrame({"feature": mean_abs.index, "mean_abs_shap": mean_abs.to_numpy()})
    table["family"] = table["feature"].map(family)
    table["share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    table["rank"] = table["mean_abs_shap"].rank(ascending=False, method="first").astype(int)
    return table.sort_values("rank").reset_index(drop=True)


def family_importance(features: pd.DataFrame) -> pd.DataFrame:
    """Sum of per-feature mean |SHAP| by family (the share of attribution each family holds)."""
    fam = features.groupby("family", as_index=False)[["mean_abs_shap", "share"]].sum()
    return fam.set_index("family").reindex(FAMILIES).fillna(0).reset_index()


DIAGNOSIS_PARTS = {"charlson_index": ["charlson_index"], "condition_count": ["baseline_condition_count"]}
N_BOOT = 500


def age_band_table(shap_values: pd.DataFrame, margin: np.ndarray, risk: np.ndarray, age: pd.Series) -> pd.DataFrame:
    """Per age band: mean signed SHAP by family (diagnoses also split into Charlson, condition count and the
    dx flags), mean margin, mean calibrated risk, share near 50%."""
    by_family = shap_values.T.groupby(shap_values.columns.map(family)).sum().T.reindex(columns=FAMILIES, fill_value=0)
    for part, cols in DIAGNOSIS_PARTS.items():
        by_family[f"diagnoses: {part}"] = shap_values.reindex(columns=cols, fill_value=0).sum(axis=1)
    dx_flags = [c for c in shap_values.columns if c.startswith("baseline_dx_")]
    by_family["diagnoses: dx flags"] = shap_values[dx_flags].sum(axis=1) if dx_flags else 0.0
    band = pd.cut(age.to_numpy(), AGE_BINS, labels=AGE_LABELS)
    frame = by_family.assign(age_band=band, margin=margin, risk=risk,
                             near_half=(np.abs(risk - 0.5) <= AMBIGUITY_WIDTH).astype(float))
    parts = [c for c in by_family.columns if c not in FAMILIES]
    out = frame.groupby("age_band", observed=False).agg(
        n=("margin", "size"), mean_margin=("margin", "mean"), mean_risk=("risk", "mean"),
        share_within_0_1_of_half=("near_half", "mean"),
        **{f"shap_{f}": (f, "mean") for f in FAMILIES + parts})
    return out.reset_index()


def age_band_intervals(shap_values: pd.DataFrame, margin: np.ndarray, risk: np.ndarray, age: pd.Series,
                       n_boot: int = N_BOOT, seed: int = rp.RANDOM_STATE) -> pd.DataFrame:
    """Patient-bootstrap 95% percentile intervals for every column of `age_band_table`."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(margin), len(margin))
        draws.append(age_band_table(shap_values.iloc[rows].reset_index(drop=True), margin[rows], risk[rows],
                                    age.iloc[rows].reset_index(drop=True)))
    d = pd.concat(draws).drop(columns="n")
    low = d.groupby("age_band", observed=False).quantile(0.025).add_suffix("_ci_low")
    high = d.groupby("age_band", observed=False).quantile(0.975).add_suffix("_ci_high")
    return low.join(high).reset_index()


def inner_pipeline(calibrated):
    """The fitted preprocess + XGBoost pipeline inside CalibratedClassifierCV(FrozenEstimator(...))."""
    assert len(calibrated.calibrated_classifiers_) == 1
    return calibrated.calibrated_classifiers_[0].estimator.estimator


def tree_shap(pipeline, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Exact TreeSHAP per source feature and the margin; asserts contributions add up to the margin."""
    import xgboost as xgb

    pre, model = pipeline.named_steps["preprocess"], pipeline.named_steps["model"]
    Xt = pre.transform(X)
    names = list(pre.get_feature_names_out())
    dm = xgb.DMatrix(Xt, feature_names=None)
    booster = model.get_booster()
    contribs = booster.predict(dm, pred_contribs=True)
    margin = booster.predict(dm, output_margin=True)
    gap = np.abs(contribs.sum(axis=1) - margin).max()
    assert gap < 1e-4, f"SHAP values do not add up to the margin (max gap {gap:.2e})"
    return collapse(contribs[:, :-1], names, list(X.columns)), margin


def check_saved_predictions(calibrated, X_test: pd.DataFrame, patient_ids: pd.Series, lab_version: str) -> np.ndarray:
    """The loaded model must reproduce its saved test predictions for the same patients, in order."""
    saved = pd.read_parquet(baseline_path(lab_version))
    assert saved["patient_id"].tolist() == patient_ids.tolist(), f"{lab_version}: test patients differ"
    risk = calibrated.predict_proba(X_test)[:, 1]
    gap = np.abs(risk - saved["y_score"].to_numpy()).max()
    assert gap < 1e-9, f"{lab_version}: loaded model differs from saved predictions (max gap {gap:.2e})"
    return risk


def seed_ranks(splits, X_test: pd.DataFrame) -> pd.DataFrame:
    """Feature ranks for calibrated XGBoost refitted with each model seed on the same split."""
    rows = []
    for seed in SEEDS:
        _, calibrated = fit_calibrated_xgboost(splits, seed=seed)
        values, _ = tree_shap(inner_pipeline(calibrated), X_test)
        rows.append(importance(values)[["feature", "rank"]].assign(seed=seed))
    return pd.concat(rows, ignore_index=True)


def plot_beeswarm(values: pd.DataFrame, X: pd.DataFrame, path, top_n: int = 15) -> None:
    import shap

    order = values.abs().mean().sort_values(ascending=False).index[:top_n]
    shown = X[order].copy()
    for col in shown.columns:  # categorical features have no single colour value
        if not pd.api.types.is_numeric_dtype(shown[col]):
            shown[col] = np.nan
    shap.summary_plot(values[order].to_numpy(), shown.astype(float).to_numpy(), feature_names=list(order),
                      show=False, max_display=top_n, plot_size=(7, 6))
    plt.title("SHAP values, calibrated XGBoost (original lab version, test split)", fontsize=10)
    plt.xlabel("SHAP value (log-odds of the uncalibrated model)")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_families(families: pd.DataFrame, path) -> None:
    pivot = families.pivot(index="family", columns="lab_version", values="share").reindex(FAMILIES)[LAB_VERSIONS]
    ax = pivot.plot.barh(figsize=(7, 4.5), color=["#4C72B0", "#DD8452", "#55A868"], width=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Share of total mean |SHAP|")
    ax.set_ylabel("")
    ax.set_title("Where the deployed XGBoost's attribution goes, by lab version", fontsize=10)
    ax.legend(title="Lab version", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    start = time.perf_counter()
    feature_rows, family_rows = [], []
    for lab_version in LAB_VERSIONS:
        features = load_features(lab_version=lab_version)
        splits = calibration_splits(features, TARGET)
        X_test, _ = splits["test"]
        calibrated = joblib.load(model_path(lab_version))
        risk = check_saved_predictions(calibrated, X_test, features.loc[X_test.index, "patient_id"], lab_version)
        values, margin = tree_shap(inner_pipeline(calibrated), X_test)
        table = importance(values)

        ranks = seed_ranks(splits, X_test)
        spread = ranks.groupby("feature")["rank"].agg(rank_min_seed="min", rank_max_seed="max").reset_index()
        table = table.merge(spread, on="feature", how="left")
        top42 = set(table.nsmallest(TOP_K, "rank")["feature"])
        overlap = {s: len(top42 & set(ranks[(ranks["seed"] == s) & (ranks["rank"] <= TOP_K)]["feature"]))
                   for s in SEEDS}
        table["top10_overlap_min_seed"] = min(overlap.values())
        feature_rows.append(table.assign(lab_version=lab_version))
        family_rows.append(family_importance(table).assign(lab_version=lab_version))
        print(f"{lab_version}: n={len(X_test):,} | top-{TOP_K} overlap with seed 42 by seed {overlap} | "
              f"{time.perf_counter() - start:.0f}s", flush=True)
        print(table.head(12)[["rank", "feature", "family", "share", "rank_min_seed", "rank_max_seed"]]
              .round(3).to_string(index=False))

        if lab_version == "original":
            bands = age_band_table(values, margin, risk, X_test["age"])
            bands = bands.merge(age_band_intervals(values, margin, risk, X_test["age"]), on="age_band")
            base_value = float(np.mean(margin - values.sum(axis=1).to_numpy()))
            iso = calibrated.calibrated_classifiers_[0].calibrators[0]
            grid = np.linspace(-3, 3, 6001)
            crossing = grid[np.argmax(iso.predict(1 / (1 + np.exp(-grid))) >= 0.5)]  # isotonic reads raw probability
            print(f"SHAP base value {base_value:.3f}; calibrated risk first reaches 50% at margin {crossing:.3f}")
            rp.save_metrics(bands, rp.TABLES_DIR / "shap_xgb_age_bands.csv")
            with pd.option_context("display.width", 220):
                print(bands.round(3).to_string(index=False))
            plot_beeswarm(values, X_test, rp.FIGURES_DIR / "shap_xgb_beeswarm_original.png")

    features_table = pd.concat(feature_rows, ignore_index=True)
    families = pd.concat(family_rows, ignore_index=True)
    rp.save_metrics(features_table, rp.TABLES_DIR / "shap_xgb_features.csv")
    rp.save_metrics(families, rp.TABLES_DIR / "shap_xgb_families.csv")
    plot_families(families, rp.FIGURES_DIR / "shap_xgb_families.png")
    with pd.option_context("display.width", 200):
        print(families.pivot(index="family", columns="lab_version", values="share").reindex(FAMILIES).round(3))

    log = families.assign(target=TARGET, model="XGBoost SHAP family=" + families["family"]
                          + " lab_version=" + families["lab_version"])
    write_results(log, task="30", seed=rp.RANDOM_STATE, metrics=["share"],
                  notes="share of total mean |SHAP| (TreeSHAP, log-odds of inner XGBoost) on the full test split; "
                        "saved seed-42 calibrated models")
    print(f"total {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
