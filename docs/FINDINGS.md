# Findings

ISEM 735 asked whether a predictive model can schedule outpatient lab visits better than a fixed calendar.

**All patient data here is synthetic (a Kaggle data set, and a simulator built on it). None of this is clinical evidence.**

## RQ1. Do sequence models predict progression better than XGBoost?

No. With tuned settings, XGBoost has the highest AUROC (how well a model ranks who will progress; 0.5 is chance, 1 is perfect) in all three versions of the lab data, and it stays ahead at all five training seeds.

| Lab data | XGBoost | GRU | Transformer | XGBoost minus GRU (95% CI) |
|---|---|---|---|---|
| All tests | 0.829 | 0.822 | 0.819 | 0.0064 (0.0034 to 0.0096) |
| Eight tests drawn at every visit | 0.827 | 0.814 | 0.810 | 0.0122 (0.0089 to 0.0158) |
| Eight tests, early warning limited | 0.828 | 0.811 | 0.806 | 0.0163 (0.0125 to 0.0204) |

The last two rows remove ways the generated labs give away the diagnosis. Settings were searched on the first row only and reused for the others. Intervals are at seed 42.

Sources: `research/lab_version_models_notes.md`, `outputs/tables/lab_version_models.csv`, `research/hparam_notes.md`, `research/lead_time_notes.md`.

## RQ2. Does scheduling by uncertainty beat a fixed interval at the same spend?

No. On recorded visits, where a schedule can only drop labs, a yearly schedule scored AUROC 0.828 at $39.8 per patient a year. The uncertainty rule nearest that spend scored 0.827 at $37.7. That rule did slightly better than random visits at some budgets (at one, by 0.0022, 95% CI 0.0005 to 0.0039).

In the simulator, neither of two uncertainty rules beat the yearly schedule at matched spend, on detection delay or prediction, once labs carry signal. With uninformative labs all are close together. These runs use default XGBoost settings.

Sources: `research/scheduling_notes.md`, `research/ci_notes.md`, `research/sweep_notes.md`.

## RQ3. Can a learned policy beat fixed schedules, and can we tell from logged data?

In the simulator, sometimes. Two settings decide it: beta (how much the labs reveal, on a relative scale) and the cost assigned to one month of undiagnosed disease.

**The headline cost was moved from $50 to $200 after seeing results**, because at $50 never measuring was the best policy.

The pre-registered sweep found that the learned policy beats every fixed schedule when beta is at least 0.5 and the cost is at least $200, across the other simulator settings that were varied. A stricter interval, added after the run, narrows this to beta at least 1 at $200 or more, or beta 0.5 at $400. At beta 1 and $200 the gain over the guideline schedule was $608 per patient (discounted, 2018 to 2024). It measures less often than a yearly schedule and detects disease somewhat later.

**One planned sanity check failed.** With uninformative labs (beta 0) the learned policy should not win. With the delay to clinical diagnosis stretched by half, it won by $139 at $200.

**Version 2 (December 2026, after the course)** replaces the simulator's lab values with real ones from the CDC's NHANES
survey. The patients are still synthetic. The failed sanity check now passes, and so does diabetes prevalence. At
$200 the learned policy still beats every fixed schedule when beta is 1, the level found in undiagnosed adults. An
exploratory run at 0.8, added after seeing those results, agrees. At 0.5 it does not win at every setting, at $200 or at
$400, and that answer depends on how test noise is modelled. NHANES shows how far labs move but not how early, so real records are still
needed. See `research/simulator_v2_notes.md`.

Telling from logged data depends on the estimator. **Importance sampling broke down for the learned policies**: at most 27 of 100,000 logged patients matched a policy at every decision. Its median error was 19% (largest 46%). Fitted Q-evaluation had a median error of 3.6% and picked the best policy in all 10 settings, but was off by up to 76% for never measuring, which the logs barely cover. This test used one seed.

Sources: `research/preregistration.md`, `research/mdp_notes.md`, `research/sensitivity_notes.md`, `outputs/tables/simulator_sensitivity.csv`, `outputs/tables/simulator_ope.csv`.

## RQ4. Does the uncertainty signal move monitoring between patient groups?

Yes, by age. Ranking patients by how close their risk is to 50% gives under-50s only 0.47 to 0.54 of a fair share of measurements. Ranking by disagreement among XGBoost models keeps every age band between 0.81 and 1.11. An earlier GRU-based signal was far more skewed, so the result depends on the model as well as the rule.

In a simulator test where Medicaid and uninsured patients had been measured less, the learned policy did not carry the gap forward: it measured them at 0.99 of the rate of others.

Sources: `research/equity_notes.md`, `outputs/tables/equity_measured_share_xgboost.csv`, `outputs/tables/simulator_equity.csv`.

## Limits

The data generator writes future diagnoses into past records. The medication leak was removed; labs still jump sharply before diagnosis. The course simulator also missed its diabetes prevalence target (fixed in version 2). Version 2 leaves less disease undiagnosed than the NHANES survey finds. Sources: `research/leak_notes.md`, `research/lead_time_notes.md`, `research/simulator_validation.md`.
