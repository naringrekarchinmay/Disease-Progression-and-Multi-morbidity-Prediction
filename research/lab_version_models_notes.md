# Sequence models under the panel lab versions (ISEM 735, task 31)

Section 1 was written and committed **before any model was trained**. Results go in section 2 and
deviations in section 3.

## 1. Protocol (fixed before running)

**Why.** Task 23 built two lab versions without the test-ordering leak: `panel`, the eight tests drawn at
every visit, and `panel_w`, that panel with linked labs older than the window W replaced
(research/data.py). XGBoost was checked under all three versions. The GRU and Transformer were trained only
on `original`, which the final report lists as a limitation (Results, Limitations). RQ1 compares the
three models, so the question is whether XGBoost's lead holds once no model can read the leak.

**Data.** For each panel version:
- Sequences are rebuilt from `load_clean_data(lab_version)` with `src.sequences.build_sequences`, the same
  builder as `sequences_leakfree.parquet`. Lab tokens are `LAB:<test>:<low|normal|high>`, so `panel` drops
  the other tests and `panel_w` also changes some levels.
- Static inputs (age, sex), the split (`calibration_splits`, seed 42) and the labels are unchanged. The
  script asserts that the patient ids and labels in each split match the original version.
- The vocabulary is built from the fit split only, as before.

**Models and settings.** Every setting below is trained with seeds 42, 1, 2, 3 and 4 on the same split.

| Model | default | tuned |
|---|---|---|
| GRU | `hparam_paths.DEFAULTS["GRU"]` | `best_gru.json` (task 29) |
| Transformer | `hparam_paths.DEFAULTS["Transformer"]` | `best_transformer.json` (task 29) |
| XGBoost | weighted, isotonic (`fit_calibrated_xgboost`) | `best_xgboost.json`, unweighted, isotonic (as `hparam_xgb.refit`) |

- Tuned settings are **reused from the search on `original`**, not re-searched per version. This keeps
  the comparison to one change, the lab data. It may slightly favour models whose best settings depend
  on the lab tokens.
- Training is the same as task 29: max 40 epochs, patience 4, early stopping on validation log loss.
- The sequence models are scored on raw output and XGBoost after isotonic calibration, as in Table 2.
- For `original`, the existing predictions in `data/processed/seed_predictions` (default) and
  `seed_predictions_tuned` (tuned) are reused.

**Checks before results are trusted.**
1. The XGBoost default seed-42 predictions for each panel version must reproduce
   `baseline_test_predictions_multimorbidity_progression_<version>.parquet` (max gap < 1e-9).
2. A GRU default seed-42 run on `original` through the new code path must reproduce
   `seed_predictions/gru_seed42.parquet` (max gap < 1e-6). The Transformer is known not to be
   bit-reproducible (task 24), so it is not checked this way.

**Outcomes.** Per version and setting:
- AUROC and Brier with 2,000-resample patient bootstrap 95% CIs, seed 42
  (`research.stats_ci`, same resample indices as Table 2).
- Paired AUROC differences XGBoost − GRU and XGBoost − Transformer, each with a bootstrap CI and a
  DeLong p.
- The five-seed AUROC SD, and how many seeds have XGBoost ahead.

**Decision rule (the task 29 rule applied per version).** D = tuned XGBoost AUROC minus the better tuned
sequence model's, seed 42, with its paired bootstrap 95% CI.
- CI entirely above 0: RQ1's answer holds in that version.
- CI spans 0: no difference in that version.
- CI entirely below 0: the sequence model wins in that version, and RQ1 is reported as depending on the
  lab artifact.

**Outputs.**
- `outputs/tables/lab_version_models.csv` (point estimates, CIs, differences)
- `outputs/tables/lab_version_seeds.csv` (per-seed AUROC)
- `research/results_log.csv` task 31
- Predictions in `data/processed/lab_version_predictions/<version>/<setting>/`

**Process split.** torch and XGBoost cannot share a process, so the work runs as three modules:
- `research/lab_version_torch.py` (sequence models)
- `research/lab_version_xgb.py` (XGBoost)
- `research/lab_version_ci.py` (scoring, loads neither library)

## 2. Results

(Filled in after the run.)

## 3. Deviations

None yet.
