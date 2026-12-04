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

## 2. Results (run 2026-12-03; torch 12 min, XGBoost 40 s, scoring 2 min)

**Checks.**
- XGBoost default seed 42 reproduced the task 23 predictions in both panel versions (max gap 0).
- The GRU default seed 42 through the new code path reproduced task 24 exactly (max gap 0).
- The original-version rows reproduce Table 2 (tuned XGBoost 0.8286, GRU 0.8222, D 0.0064 [0.0034, 0.0096]).
- Panel sequences: 1,688,410 events and 24 lab tokens, against 2,127,058 events and 44 lab tokens in
  `original`.

**AUROC, seed 42, tuned settings [95% CI]:**

| Model | original | panel | panel_w |
|---|---|---|---|
| XGBoost | 0.8286 [0.8210, 0.8361] | 0.8265 [0.8188, 0.8339] | 0.8278 [0.8200, 0.8352] |
| GRU | 0.8222 [0.8142, 0.8296] | 0.8143 [0.8062, 0.8219] | 0.8115 [0.8030, 0.8193] |
| Transformer | 0.8193 [0.8115, 0.8267] | 0.8101 [0.8019, 0.8179] | 0.8061 [0.7977, 0.8140] |

Default settings follow the same pattern. Default AUROC by version (original / panel / panel_w):
- XGBoost: 0.8276 / 0.8267 / 0.8284
- GRU: 0.8207 / 0.8111 / 0.8066
- Transformer: 0.8128 / 0.8043 / 0.8026

**Brier (tuned)**, original / panel / panel_w:
- XGBoost: 0.1661 / 0.1671 / 0.1667
- GRU: 0.1694 / 0.1734 / 0.1745
- Transformer: 0.1709 / 0.1749 / 0.1775

**RQ1 rule per version (D = tuned XGBoost − better tuned sequence model, which is the GRU in every
version):**
- original: 0.0064 [0.0034, 0.0096]
- panel: 0.0122 [0.0089, 0.0158]
- panel_w: 0.0163 [0.0125, 0.0204]

Every CI lies above 0, so **RQ1's answer holds in all three versions**. DeLong p < .001 throughout.
XGBoost is ahead of both sequence models at all 5 seeds in every version and setting. The seed SD of
sequence-model AUROC is 0.0005 to 0.0018.

**Reading.**
- Removing the test-ordering leak barely moves XGBoost (−0.0021 to −0.0008 tuned) but costs the
  sequence models about 0.008 to 0.013 AUROC. The lead roughly doubles (tuned) to triples (default).
- So the original Table 2 understated XGBoost's lead. The GRU and Transformer gained more from the leak
  than XGBoost did.
- A possible reason, **not tested**: XGBoost reads the Charlson index (SHAP rank 2, task 30), an
  undated lifetime value that the sequence models never see. Their only static inputs are age and sex.
  Charlson could stand in for the lifetime-diagnosis signal once the lab tokens lose it. The baseline
  condition count is not a candidate, because the sequence models can count diagnosis tokens.
- **Caveat:** the tuned settings came from the search on `original` (as pre-registered). A per-version
  search might narrow the gap somewhat. The default rows show the same pattern without any tuning.

## 3. Deviations

None. The protocol ran as written.
