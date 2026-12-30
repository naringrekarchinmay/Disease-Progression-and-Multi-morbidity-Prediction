"""Simulator version 2: version 1 with real lab values from NHANES (plan: research/preregistration_v2.md).

    python -m research.simulator_v2 --replicates 0       # main sweep, one replicate (run 0, 1, 2 in parallel)
    python -m research.simulator_v2 --noise between --factors base
    python -m research.simulator_v2 --validate
    python -m research.simulator_v2 --analyze

Needs outputs/tables/nhanes_labs.csv (committed; rebuilt by research/nhanes.py). Loads XGBoost, so it must
never import torch.
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import pandas as pd

import run_pipeline as rp
from research import simulator as sim
from research import simulator_sensitivity as sens
from research import simulator_sweep as sweep
from research import simulator_validation as val
from research.nhanes import CHECKS_CSV, LABS_CSV

OUT = {"within": rp.PROJECT_ROOT / "data" / "processed" / "simulated" / "v2",
       "between": rp.PROJECT_ROOT / "data" / "processed" / "simulated" / "v2_between"}
EXTRA_BETA = 0.8  # exploratory, added after the main results; see the Deviations table
SURVEY_MONTH = 60  # January 2023, inside the August 2021 to August 2023 survey


def nhanes_params(params: sim.SimulatorParams, noise: str = "within") -> sim.SimulatorParams:
    real = pd.read_csv(LABS_CSV, index_col="test_name")
    labs = params.labs.copy()
    labs.loc[real.index, "healthy_mean"] = real["healthy_mean"]
    labs.loc[real.index, "healthy_sd"] = real["healthy_sd" if noise == "between" else "within_sd"]
    labs.loc[real.index, "diagnosed_mean"] = real["undiagnosed_mean"]
    labs.loc[real.index, "floor"] = real["floor"]
    return dataclasses.replace(params, labs=labs)


def undiagnosed_share(detected: pd.DataFrame, month: int = SURVEY_MONTH) -> pd.Series:
    """Of the patients whose condition has begun by `month`, the share not yet diagnosed."""
    begun = detected[detected["onset_month"] <= month]
    return (~(begun["diagnosis_month"] <= month)).groupby(begun["condition"]).mean()


def validate(source, params, n: int = 100000, seed: int = 42) -> None:
    kaggle, parts = val.metric_frame(source), []
    for beta in (0.0, 1.0):
        tables, _ = sim.simulate_cohort(source, params, n, beta, seed)
        parts.append(val.validation_table(kaggle, val.metric_frame(tables)).assign(beta=beta))
    table = pd.concat(parts, ignore_index=True)
    rp.save_metrics(table, rp.TABLES_DIR / "simulator_v2_validation.csv")
    scored = table[table["scored"] & (table["beta"] == 0)]
    print(f"beta 0: {int(scored['passed'].sum())} of {len(scored)} targets pass")
    print(scored[scored["passed"] == 0].to_string(index=False))
    print(table[(table["metric"] == "prevalence")].round(4).to_string(index=False))

    real = pd.read_csv(CHECKS_CSV).query("check == 'prevalence' and sample == 'pooled'").set_index("condition")
    rows = []
    for factor in ("lag x0.5", "base", "lag x1.5"):
        p = sens.scaled_params(params, *sens.FACTORS[factor])
        cohort = sweep.cohort_truth(source, p, n, seed)
        share = undiagnosed_share(sweep.run_schedule(cohort, cohort.observed, p, 1.0, seed))
        rows.append(pd.DataFrame({"factor": factor, "simulated": share, "nhanes": real["undiagnosed_share"]}))
    shares = pd.concat(rows).rename_axis("condition").reset_index()
    rp.save_metrics(shares, rp.TABLES_DIR / "simulator_v2_undiagnosed.csv")
    print(shares.round(3).to_string(index=False))


def wins(table: pd.DataFrame) -> pd.Series:
    """Rule 3: both the patient bootstrap and the replicate interval must exclude zero."""
    return table["adaptive_wins"].astype(bool) & table["wins_by_replicate_interval"].astype(bool)


def robust(table: pd.DataFrame) -> pd.DataFrame:
    """Rule 4: a win at every window and lag level, per reward, beta and lambda."""
    t = table[table["reward"] != "break-even vs never"].assign(win=wins)
    return t.pivot_table(index=["reward", "beta"], columns="lambda", values="win", aggfunc="all")


def analyze() -> None:
    v1 = pd.read_csv(rp.TABLES_DIR / "simulator_sensitivity.csv")
    v2 = sens.analyze(OUT["within"], "simulator_v2")
    between = sens.analyze(OUT["between"], "simulator_v2_between")
    extra = sens.analyze(OUT["within"], "simulator_v2_beta08", [EXTRA_BETA])
    for name, table in [("version 1", v1), ("version 2", v2), ("version 2, between-person noise, base only", between),
                        ("version 2, beta 0.8 (exploratory)", extra)]:
        print(f"\n{name}: robust wins\n{robust(table).to_string()}")
    main = v2[v2["reward"] != "break-even vs never"].assign(win=wins)
    check = main[(main["beta"] == 0) & (main["lambda"] <= 200)]
    print(f"\nSanity check failures at beta 0, lambda up to $200: {int(check['adaptive_wins'].sum())} of {len(check)}")
    delay = pd.read_csv(rp.TABLES_DIR / "simulator_v2_secondary.csv").query("beta == 0").pivot(
        index="factor", columns="policy", values="restricted_mean_delay")
    print(delay[["never measure", "3-month"]].round(2).to_string())
    show = ["factor", "beta", "lambda", "reward", "best_fixed", "learned_minus_best", "ci_low", "replicate_sd",
            "replicate_ci_low", "win"]
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(main[show].round(1).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--patients", type=int, default=100000)
    parser.add_argument("--train-patients", type=int, default=sens.TRAIN_PATIENTS)
    parser.add_argument("--factors", nargs="+", default=list(sens.FACTORS))
    parser.add_argument("--replicates", type=int, nargs="+", default=sens.REPLICATES)
    parser.add_argument("--beta", type=float, nargs="+", default=sweep.BETAS)
    parser.add_argument("--noise", choices=list(OUT), default="within")
    parser.add_argument("--out", default=None, help="Output folder, for trial runs.")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.analyze:
        analyze()
        return
    start = time.perf_counter()
    source = sim.load_source()
    params = nhanes_params(sim.fit_params(source), args.noise)
    if args.validate:
        validate(source, params, args.patients)
        return
    out_dir = rp.PROJECT_ROOT / args.out if args.out else OUT[args.noise]
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in args.replicates:
        for factor in args.factors:
            sens.run_setting(source, params, factor, r, args.patients, args.beta, out_dir=out_dir,
                             n_train=args.train_patients,
                             log=lambda m: print(f"{m} | total {time.perf_counter() - start:.0f}s", flush=True))


if __name__ == "__main__":
    main()
