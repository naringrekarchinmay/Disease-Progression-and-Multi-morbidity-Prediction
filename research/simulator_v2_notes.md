# Simulator version 2: results

Written 2026-12-29. Plan and pass marks: `research/preregistration_v2.md` (commit b0443e9), code
`research/simulator_v2.py` (commit 6cc8076), both committed before any version 2 run. Version 2 is version 1 with
real lab values for six tests, taken from the CDC's NHANES survey (`research/nhanes.py`). **The patients are still
synthetic.** Learned policy values are $ per patient, discounted, 2018 to 2024.

## What the real lab values look like

| Test | Healthy mean, version 1 | Healthy mean, NHANES | Noise SD, version 1 | Noise SD, repeat tests | At full severity, version 1 | Undiagnosed adults, NHANES |
|---|---|---|---|---|---|---|
| Fasting glucose (mg/dL) | 131 | 103 | 52 | 6.1 | 170 | 139 |
| HbA1c (%) | 5.4 | 5.5 | 0.50 | 0.20 | 7.0 | 6.5 |
| eGFR (mL/min/1.73 m2) | 90 | 87 | 10 | 6.9 | 35 | 50 |
| LDL (mg/dL) | 64 | 107 | 38 | 13.7 | 142 | 177 |

Creatinine and total cholesterol changed too, but no diagnosis or policy uses them.

## Pass marks

| Rule | Result |
|---|---|
| 1. Diabetes prevalence within 2 points at beta 0 | **Pass.** 13.1% against 13.0% (version 1: 15.2%). All 39 targets pass |
| 2. No learned win at beta 0, up to $200 | **Pass.** 0 of 20 cells. With the longer lag at $200, -$493 (version 1: +$139) |
| 2. Measuring every 3 months barely helps at beta 0 | **Pass.** At most 0.01 months of delay saved (version 1, base: 4.3 months) |
| 5. Version 1 claim at beta 1, $200 or more | **Holds** at every window and lag level, with both rewards |
| 5. Version 1 claim at beta 0.5, $200 | **Does not hold.** The learned policy loses in 4 of 5 settings |

This supports the explanation offered for version 1's failed check: noisy healthy labs were finding disease by chance.

## Where the learned policy wins at every window and lag level

Both versions scored under the same rule (patient bootstrap and replicate interval both above $0).

| Beta | Version 1, $200 | Version 2, $200 | Version 1, $400 | Version 2, $400 |
|---|---|---|---|---|
| 0 and 0.25 | no | no | no | no |
| 0.5 | no | no | **yes** | no |
| 1 and 2 | **yes** | **yes** | **yes** | **yes** |

At $100 the learned policy wins at beta 1 and 2 only when hyperlipidemia counts in the reward.

At beta 1 and $200 in the base setting it beats the best fixed policy (the guideline) by $821 per patient, with
the same number of tests a year (0.58), and finds disease after 4.0 months on average against 9.2.

**Beta 0.5 fails for a plain reason.** At half strength the average value after onset is still on the healthy side of
the cutoff (glucose 121 against 126, eGFR 68 against 60, LDL 142 against 160), and a test only counts as a diagnosis
if it crosses. Version 1's wide noise pushed values over the line. So does the noise check below.

## Beta 0.8, exploratory

Added after the main results, and recorded in the plan's Deviations table before it produced any result. The repeat
tests suggest real signal sits near here: 81% of the LDL gap (n = 103) is still there two weeks later, 94%
for HbA1c (n = 29) and 97% for glucose (n = 28). At $200 the learned policy wins at every window and lag level, by $489 to $1,067 with all conditions and
$179 to $853 without hyperlipidemia. The switch from losing to winning at $200 therefore lies between beta 0.5 and 0.8.

## Noise check, base setting only

With the spread between healthy people as the noise, the learned policy wins at beta 0.5 and $200 by $427, where the
main sweep has it losing by $30. **The answer at beta 0.5 depends on how noise is modelled.** At beta 1 and 2 the two
agree from $200 up.

The learned policy still does not win at beta 0 here, but the flaw the plan predicted does show: measuring every 3
months cuts the mean detection delay by 2.1 months (16.4 to 14.3) with labs that carry nothing, against 0.01 months
with repeat-test noise. That supports the main setting.

## Two weaknesses this exposed

- **The learned policy wastes money when labs carry nothing.** At beta 0 it still orders 0.1 to 0.5 tests a year and
  ends $149 to $704 worse than never testing. It has no safeguard that says "do nothing unless testing clearly pays".
- **The simulator hides too little disease.** In January 2023, 16% of simulated diabetes and 15% of kidney disease is
  undiagnosed under observed care, against 28% and 59% in NHANES. The kidney gap is partly definition, since NHANES
  tests once and few people know they have it. Lengthening the lag by half does not close either gap. Hyperlipidemia is
  close (8% against 10%). No setting was changed because of this.

At beta 1, simulated prevalence of diabetes (16.3%) and kidney disease (21.9%) runs over the Kaggle figures, because
labs then catch disease early. The same happened in version 1 and it is not scored.

## Limits

- The healthy and undiagnosed groups are defined by one test, on the same cutoff the simulator uses.
- Repeat-test noise was compared with a published figure for glucose and HbA1c only. A few large swings raise it: with
  outliers removed, the variation is 4.8% for glucose instead of 5.9%, 2.7% for HbA1c instead of 3.6%, 4.9% for
  creatinine instead of 6.6%, and 9.3% for LDL instead of 12.8%. eGFR noise is 1.2 times the creatinine figure, not
  measured. Runs use the larger values and were not repeated with the smaller ones.
- Differences between healthy people are left out of the main sweep, which makes a rise easier to read than in life.
- NHANES says how far labs move, not when. How early they move before diagnosis still needs repeated records.
- BNP, onset timing, lags and costs are as in version 1. The uncertainty rules (RQ2), the off-policy estimators and
  the equity analysis were not rerun.

## Tables

`nhanes_labs.csv`, `nhanes_checks.csv`, `simulator_v2.csv`, `simulator_v2_secondary.csv`, `simulator_v2_beta08.csv`,
`simulator_v2_between.csv`, `simulator_v2_validation.csv` and `simulator_v2_undiagnosed.csv`, all in `outputs/tables/`.
