# Pre-registration: simulator version 2, with lab values from NHANES

Written 2026-12-29, before any version 2 cohort or policy was run. The commit that adds this file is the
timestamp. The course results stay frozen at tag `isem735-final`; version 2 writes only new files.

## Why

Version 1 takes its lab values from the synthetic Kaggle data, where patients who never get diabetes average a
fasting glucose of 131 mg/dL with a standard deviation of 52. Two known problems trace to that or may do:

- simulated diabetes prevalence missed its target by 2.2 points (`research/simulator_validation.md`);
- the learned policy won at beta 0 with the longer clinical lag, a failed sanity check. The suspected cause,
  never tested, is that a glucose test detects diabetes about 45% of the time even with uninformative labs.

## Prior work, read as abstracts only

- Wu and Suen (2022, https://doi.org/10.1007/s10729-021-09575-z) and Wu et al. (2024,
  https://doi.org/10.1007/s10729-024-09677-4) choose how often to screen for diabetes, and for kidney disease in
  diabetics, with a partially observed Markov decision process built on national data. Both find policies
  tailored to risk better than the status quo. So tailored screening intervals are not a new idea. What this
  project adds is learning the policy from logged care and checking it against a known truth.
- Pedersen et al. (2025, https://doi.org/10.1371/journal.pone.0317722) predict HbA1c test intervals for
  diagnosed patients from Danish records.
- An EHR study of 22,154 diabetes patients (2026, https://doi.org/10.1080/24725579.2026.2740607) sets follow-up
  intervals with a contextual Markov decision process. It covers patients already diagnosed.

## What was already seen

- Every version 1 result.
- The NHANES table and checks (`outputs/tables/nhanes_labs.csv`, `nhanes_checks.csv`). They fix version 2's inputs
  and were computed before this file. The extraction reproduces the CDC's published 11.3% diagnosed and 4.5%
  undiagnosed diabetes for 2021 to 2023, and gives a within-person variation of 5.9% for glucose and 3.6% for
  HbA1c against 5.7% and 3.6% in Selvin et al. (2007, https://doi.org/10.1001/archinte.167.14.1545).
- The chance that one test crosses its cutoff, by arithmetic from the table (normal distributions):

  | Test | Version 1, beta 0 | Repeat-test noise, beta 0 | Between-person noise, beta 0 | Repeat-test noise, beta 1 |
  |---|---|---|---|---|
  | Fasting glucose | 54.0% | 0.01% | 0.8% | 98% |
  | HbA1c | 1.4% | 0.00% | 0.8% | 53% |
  | eGFR | 0.1% | 0.01% | 4.0% | 93% |
  | LDL | 0.5% | 0.00% | 2.5% | 89% |
- No version 2 simulation of any kind.

An advisor reviewed a draft of this file. Before the commit, that changed the main noise setting, the scoring of the
sanity check, and the 2021 to 2023 survey weight (now the CDC's blood-draw weight).

## The one change

Six tests get their healthy mean, noise, value at full severity and floor from
`nhanes_labs.csv`: fasting glucose, HbA1c, creatinine, eGFR, LDL and total cholesterol. "Healthy" is adults never
told of the condition and below its cutoff. "Full severity" is adults never told of it and past the cutoff. Both
are weighted to the simulated patients' ages and sexes.

**Noise is the repeat-test variation** of one person about two weeks apart, from the NHANES III second exam. The
simulator draws each visit independently, so its noise stands for one person's variation between visits. Version 1
used the spread between people. Keeping that here would let a kidney test cross its cutoff 4% of the time per visit
at beta 0, and so move version 1's flaw from glucose to the kidney. The cost is that differences between healthy
people disappear, which makes a rise easier to read than in real life and favours the learned policy.

Everything else is version 1: patients, onset timing, windows, lags, cutoffs, diagnosis rule, BNP (NHANES has no
matching BNP here), costs, seeds, cohort sizes, policies and learning settings.

**Beta now has a scale.** Beta 1 is the average value found in real undiagnosed adults. A single test past a
cutoff overstates a person's usual level: two weeks later, 97% for glucose (n = 28), 94% for HbA1c (n = 29), 81% for LDL (n = 103) of the gap remained. Beta 1 is therefore slightly generous and **beta 0.5 is a conservative reading**. Beta still says
nothing about how early labs move before onset, because NHANES tests people once.

## Runs

1. **Main sweep.** The version 1 grid: 5 betas; onset window and clinical lag at 0.5x, 1x and 1.5x, one at a time;
   three replicates; 100,000 evaluation and 30,000 training patients.
2. **Noise check.** The base setting again at all betas and replicates, with the spread between healthy people as
   the noise, as in version 1. Reported separately, not part of the robust region. Any beta 0 win here is expected to
   come from kidney tests.
3. **Validation.** `simulator_validation` metrics at beta 0 and 1, 100,000 patients, seed 42, same tolerances.

## Pass marks, fixed now

1. **Diabetes prevalence** at beta 0 is within 2 points of the Kaggle target. All other targets that passed still pass.
2. **Sanity check.** At beta 0, in the main sweep, the learned policy's patient bootstrap lower bound is not above $0
   at lambda $100 or $200 in any setting. This is version 1's rule, the one it failed by $139 with the longer lag, and
   not the stricter rule 3, which version 1 would have passed. Also at beta 0, measuring every 3 months shortens the
   mean detection delay by less than 0.5 months against never measuring in every setting (version 1, base: 16.4 to
   12.1 months). $400 is reported, not scored. If this fails, the explanation offered for version 1 was wrong or incomplete, and the
   notes will say so.
3. **A win** needs both the version 1 rule (patient bootstrap lower bound above $0) and the replicate interval
   (lower bound above $0). The second was added late in version 1; here it is required from the start.
4. **A win is robust** when it holds at every window and lag level, for the reward with and without
   hyperlipidemia. The two rewards are reported separately if they disagree.
5. **The question.** Does the version 1 claim (a learned policy beats every fixed schedule at beta 0.5 and above
   when an undiagnosed month costs at least $200) hold at beta 0.5 and at beta 1? Each is answered yes or no
   from rule 4. Version 1's claim is re-scored under rules 3 and 4 so both versions face the same test.

Whatever comes out is reported beside version 1.

**Whose choices these are.** Version 1's settings were confirmed by Chinmay. The beta 1 anchor, the noise setting and
rules 2 to 4 here were chosen by Claude and are listed for Chinmay in the status report.

## Descriptive only

The share of each condition that is undiagnosed under observed care in January 2023 (beta 1, each lag level), next
to the NHANES share. This shows whether the assumed lags are plausible. No parameter will be changed because of it.

## Not covered

- The uncertainty rules of RQ2, the off-policy estimators and the equity analysis are not rerun.
- Real timing of lab changes before diagnosis still needs repeated records.

## Deviations

| Date | Change | Reason |
|---|---|---|
| 2026-12-29 | Added beta 0.8 at every window and lag level, three replicates, same rules. **Exploratory**: committed after the main results were seen, and before this run had produced any result. | The learned policy wins robustly at $200 at beta 1 but not at beta 0.5. The repeat tests put real lab signal at about 0.8 (LDL) to 0.97 (glucose), and the grid had no point there. |
