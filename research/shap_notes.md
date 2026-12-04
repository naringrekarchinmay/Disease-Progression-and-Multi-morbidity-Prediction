# SHAP explanations for the deployed XGBoost (ISEM 735, task 30)

Section 1 was written and committed **before any SHAP value was computed**. Results go in section 2
and deviations in section 3.

## 1. Protocol (fixed before running)

**Why.** The Part 2 plan promised SHAP in week 10, and it was not run (final report, Table 10).
Future Work says SHAP "would show which features drive its risk scores and so which patients the
scheduling rules favor." The RQ4 audit found that the risk-ambiguity rule (closeness to 50%) measures
patients under 50 at about half a fair share. SHAP can show what pushes their risk away from 50%.

**Model explained.** The saved calibrated models behind the report's recorded-data numbers:
`models/multimorbidity_progression_xgboost_isotonic{,_panel,_panel_w}.joblib`, one per lab version
(`original`, `panel`, `panel_w`; research/data.py). Nothing is refitted for the main tables. Before
any value is computed, the script checks that each loaded model reproduces its saved test
predictions (`data/processed/baseline_test_predictions_multimorbidity_progression*.parquet`) to 1e-9
for the same patients in the same order. The headline version is `original`, because Table 1, the
masking results and Table 3 use it. `panel` and `panel_w` show how the picture changes once test
ordering can no longer reveal a diagnosis (task 23).

**What is explained.** The inner XGBoost of the isotonic wrapper, on the test split of
`calibration_splits` (seed 42), all rows. Exact TreeSHAP comes from XGBoost's own
`predict(pred_contribs=True)` on the preprocessed matrix. Values are in **log-odds of the
uncalibrated, class-weighted model**. Isotonic calibration is monotone, so signs and rankings carry
over to calibrated risk, but values are never reported as probability points. One-hot columns are
summed back to their source feature (exact, because SHAP is additive).

**Correctness check.** For every row, contributions plus bias must equal
`predict(output_margin=True)` within 1e-4.

**Feature families.**
- *age*: `age` alone, because the age-band table splits on it
- *demographics and vitals*: sex, BMI, blood pressure, heart rate, temperature, smoking, alcohol,
  exercise, insurance
- *diagnoses*: `charlson_index`, `baseline_condition_count`, `baseline_dx_*`
- *utilization*: `baseline_visit*`, `baseline_specialty_count`, `prior_*`
- *medications*: `medication_*`, `med_indication_*`
- *labs*: `lab_*`

**Outputs** (outputs/tables/):
1. `shap_xgb_features.csv`: per lab version and feature, mean |SHAP|, its share of the total and its rank.
2. `shap_xgb_families.csv`: the same, summed by family.
3. `shap_xgb_age_bands.csv` (original version): per age band (<50, 50-64, 65-79, 80+, research/equity.py),
   the mean signed SHAP by family, the mean margin, the mean calibrated risk and the share of patients
   whose calibrated risk is within 0.1 of 50%.
4. Figures: a top-15 beeswarm for `original` and family shares across the three versions.

**Stability (Part 3 feedback: single seed).** The calibrated XGBoost is refitted with the five model
seeds of task 24 (`research/seed_paths.SEEDS`) on the same split, for each lab version. Per feature,
the min and max rank across seeds go in table 1, along with the top-10 overlap with seed 42.
This is a supplement. The headline uses the saved seed-42 models.

**Scope.** This explains the recorded-data XGBoost only. It does not explain the simulator's
per-β risk models or the FQI policy. SHAP shows what the model uses, not causes, and it splits
credit between correlated features (for example a diagnosis and its medication).

**Results log.** Task id 30. Logged metric: mean |SHAP| share per family and version.

## 2. Results (run 2026-12-03, about 15 s)

All three saved models reproduced their saved test predictions (10,414 patients). Contributions summed
to the margin on every row, so the values below explain the exact models behind the report's numbers.

**Families** (share of total mean |SHAP|, `shap_xgb_families.csv`, figure `shap_xgb_families.png`):

| Family | original | panel | panel_w |
|---|---|---|---|
| age | 0.143 | 0.149 | 0.153 |
| demographics and vitals | 0.025 | 0.031 | 0.030 |
| diagnoses | 0.424 | 0.469 | 0.481 |
| utilization | 0.130 | 0.118 | 0.123 |
| medications | 0.032 | 0.037 | 0.035 |
| labs | 0.246 | 0.195 | 0.178 |

**Top features, original** (share; rank range over the five seeds): baseline condition count 0.172
(1-1), Charlson index 0.167 (2-2), age 0.143 (3-3), baseline visit count 0.114 (4-4), lab unique test
count 0.081 (5-5), max fasting glucose 0.057 (6-6), anxiety diagnosis 0.046 (7-7). The top 10 shared 9
or 10 features with seed 42 for every seed and version. The ranking is stable, so the single-seed
caveat does not apply here.

**Findings.**
1. **Test ordering shows up as a feature.** In `original`, the number of distinct tests ordered ranks
   5th (8.1%). It disappears under the eight-test panel, and the lab share falls from 24.6% to 19.5%
   (`panel`) and 17.8% (`panel_w`). This is the task 23 leak as seen from inside the model. AUROC barely
   moved (0.8276 / 0.8267 / 0.8284) because diagnosis features absorb the signal.
2. **Glucose is the one lab that survives** (rank 5 or 6 in every version, 5.7-7.0%). That fits the
   generator's high "healthy" glucose (mean 131) noted in the simulator build.
3. **The top two features are artifacts, not clinical signal.**
   - Patients with *no* baseline condition progress at 63.6%, against 26.8% with one (cohort 41,654).
     That is the reverse of the clinical expectation, since one condition needs only one more to reach two.
   - Mechanism, checked on the leak-free features: the generator gives every patient a lifetime set of
     at least one condition. Mean lifetime count is 2.00 with no baseline condition and 1.47 with one.
     73% of patients with one baseline condition never get another. A condition diagnosed before the
     cutoff uses up part of a fixed set.
   - More than one baseline visit (7.9% vs 49.3%) and an anxiety diagnosis (7.2% vs 29.9%) push risk
     down for the same reason. Visit count correlates 0.78 with condition count.
   - The Charlson index (an undated lifetime value, leak_notes.md) carries 16.7% of attribution, yet
     dropping it cost 0.001 AUROC. These are not in conflict: SHAP splits credit among correlated
     features, and a drop-column test lets the substitutes take over.
4. **Why the ambiguity rule passes over under-50s** (`shap_xgb_age_bands.csv`, original):

| Age band | n | mean margin | mean calibrated risk | share within 0.1 of 50% | age | diagnoses | utilization | labs |
|---|---|---|---|---|---|---|---|---|
| <50 | 2,039 | -1.94 | 0.177 | 0.106 | -0.82 | -0.54 | -0.29 | -0.22 |
| 50-64 | 2,566 | -0.75 | 0.356 | 0.220 | -0.25 | -0.24 | -0.15 | -0.08 |
| 65-79 | 2,796 | 0.06 | 0.491 | 0.224 | 0.18 | -0.05 | -0.06 | 0.01 |
| 80+ | 3,013 | 0.75 | 0.621 | 0.197 | 0.38 | 0.18 | 0.06 | 0.13 |

   - Patients under 50 sit near 50% half as often as other bands (10.6% vs 19.7-22.4%). That matches
     the ~0.5 ratio Table 3 reports for the closeness rule.
   - Age itself supplies 0.82 of the 1.94 log-odds push away from the boundary (42%). Diagnoses supply
     0.54 and utilization 0.29.
   - So the rule skips younger patients mainly because they are young, and the model is confidently
     low-risk for them. That is a statement about this model on this data. It does not mean younger
     patients need fewer tests.

**Scope.** This covers the recorded-data XGBoost (Table 1, masking, Table 3) and nothing in the simulator.
Signs and ranks carry to calibrated risk. Magnitudes are log-odds of the class-weighted inner model.
The older `outputs/figures/shap_summary_*.png` and `outputs/tables/shap_top_features_*.csv` come from
`run_pipeline.py` on the original data with the medication leak, so do not cite them.

## 3. Deviations

- The lifetime-count check in finding 3 (baseline vs new condition counts) was not in the protocol. It was
  added after the SHAP signs looked backwards, to rule out a bug. It reads the same leak-free feature
  table and touches no model.
