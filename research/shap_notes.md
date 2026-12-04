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
count 0.081 (5-5), max fasting glucose 0.057 (6-6), anxiety diagnosis 0.046 (7-7). The top 10 shared at
least 9 features with seed 42 for every seed and version (`top10_overlap_min_seed`). The ranking is
stable across five training seeds. The split is the same in every refit, so this says nothing about
split-to-split variation.

**Findings.**
1. **Test ordering shows up as a feature.** In `original`, the number of distinct tests ordered ranks
   5th (8.1%). It disappears under the eight-test panel, and the lab share falls from 24.6% to 19.5%
   (`panel`) and 17.8% (`panel_w`). This is the task 23 leak as seen from inside the model. AUROC barely
   moved (0.8276 / 0.8267 / 0.8284) because the diagnosis features carry the same signal.
2. **Glucose is the one lab that survives** (rank 5 or 6 in every version, 5.7-7.0%). Task 22 found that
   glucose separates ever-diagnosed patients (AUROC about 0.72) at any lead time. It acts as a patient
   flag, not an early warning. The panel keeps glucose because it is drawn at every visit.
3. **The top features are artifacts of how the records are laid out, not clinical signal.**
   - Patients with *no* baseline condition progress at 63.6%, against 26.8% with one (cohort 41,654).
     That is the reverse of the clinical expectation, since one condition needs only one more to reach two.
   - Mechanism (checked 2026-12-03 on the leak-free clean data): first diagnoses cluster in time. Among
     the 76,453 patients with two or more conditions, 45% received every first diagnosis on the same day,
     and the median span is 133 days.
   - The cohort keeps only patients with fewer than two baseline conditions. A patient with one
     condition before the cutoff therefore usually had a single-condition first visit. Patients whose
     first visit recorded two or more are already outside the cohort.
   - Zero-baseline patients all have their first diagnosis after the cutoff (median 2023). That visit
     often records several conditions at once, which counts as progression.
   - Lifetime counts fit this: mean 2.00 with no baseline condition and 1.47 with one. 73% of
     one-baseline patients never get another condition.
   - The cause sits in the generator and the cohort rule together, not in disease biology.
   - More than one baseline visit (7.9% vs 49.3% progress) and an anxiety diagnosis (7.2% vs 29.9%) also
     lower risk. Visit count correlates 0.78 with condition count. Why anxiety specifically is lower was
     not checked.
   - The Charlson index (an undated lifetime value, leak_notes.md) carries 16.7% of attribution, yet
     dropping it cost 0.001 AUROC. These are not in conflict. SHAP splits credit among correlated
     features, and a drop-column test lets the substitutes take over. The report's "smaller case" wording
     about Charlson refers to the AUROC cost, not to how much the model leans on it.
4. **Why the ambiguity rule passes over under-50s** (`shap_xgb_age_bands.csv`, original; 95% intervals from
   500 patient resamples are in the file):

| Age band | n | mean margin | mean calibrated risk | share within 0.1 of 50% [95% CI] | age | Charlson | condition count | dx flags | utilization | labs |
|---|---|---|---|---|---|---|---|---|---|---|
| <50 | 2,039 | -1.94 | 0.177 | 0.106 [0.093, 0.120] | -0.82 | -0.20 | -0.15 | -0.20 | -0.29 | -0.22 |
| 50-64 | 2,566 | -0.75 | 0.356 | 0.220 [0.203, 0.236] | -0.25 | -0.09 | -0.08 | -0.08 | -0.15 | -0.08 |
| 65-79 | 2,796 | 0.06 | 0.491 | 0.224 [0.209, 0.240] | 0.18 | -0.02 | -0.02 | -0.01 | -0.06 | 0.01 |
| 80+ | 3,013 | 0.75 | 0.621 | 0.197 [0.185, 0.211] | 0.38 | 0.10 | 0.05 | 0.03 | 0.06 | 0.13 |

   - Patients under 50 sit near 50% about half as often as other bands, and the intervals do not overlap.
     That is consistent with the ~0.5 ratio Table 3 reports for the closeness rule. The two are not the
     same quantity: Table 3 ranks by closeness at fixed budgets.
   - SHAP values measure distance from the model's average output, which is margin -0.002. Calibrated
     risk crosses 50% at margin 0.21, so the average output sits close to the decision boundary but not
     on it.
   - Of the under-50s' 1.94 log-odds below the average output, age supplies 0.82 (42%). The three
     diagnosis parts supply 0.54 together, utilization 0.29 and labs 0.22.
   - Charlson correlates 0.19 with age, so some age-related signal may be credited to Charlson. The 42%
     is therefore more likely a lower bound than an upper one.
   - So the rule skips younger patients mainly because they are young, and the model is confidently
     low-risk for them. That is a statement about this model on this data. It does not mean younger
     patients need fewer tests.

**Scope.** This covers the recorded-data XGBoost (Table 1, masking, Table 3) and nothing in the simulator.
Signs and ranks carry to calibrated risk. Magnitudes are log-odds of the class-weighted inner model.
The older `outputs/figures/shap_summary_*.png` and `outputs/tables/shap_top_features_*.csv` come from
`run_pipeline.py` on the original data with the medication leak, so do not cite them.

## 3. Deviations

- Finding 3's raw-rate, lifetime-count and diagnosis-timing checks were not in the protocol. They were added
  after the SHAP signs looked backwards, to rule out a bug. They read the leak-free features and clean data
  and touch no model. A first write-up (commit ee4b6d6) claimed a "fixed lifetime set" mechanism that
  those numbers did not support. It was replaced by the clustering explanation above.
- Added after the first run, following an internal review: patient-bootstrap intervals for the age-band table
  (500 resamples), the split of the diagnoses family into Charlson, condition count and dx flags, the
  SHAP base value and 50% crossing, and the top-10 overlap column, which the protocol listed but the
  first run only printed. The headline numbers did not change.
