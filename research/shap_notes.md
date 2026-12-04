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

## 2. Results

(Filled in after the run.)

## 3. Deviations

None yet.
