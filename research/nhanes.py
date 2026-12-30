"""Real lab values from the public NHANES survey, for version 2 of the simulator.

Plan: research/preregistration_v2.md. NHANES tests almost everyone once, so it can say what lab values look
like in adults with and without undiagnosed disease, but nothing about how they change before a diagnosis.

- Levels come from the 2017 to March 2020 and August 2021 to August 2023 releases, adults 20+, not pregnant,
  survey-weighted and re-weighted to the age and sex mix of the simulated patients. "Healthy" means never told
  of the condition and below its criterion; "undiagnosed" means never told and past it.
- Repeat-test noise comes from the NHANES III second exam (1988 to 1994), about two weeks after the first.

    python -m research.nhanes --download    # 150 MB into data/external/nhanes (not committed)
    python -m research.nhanes               # writes outputs/tables/nhanes_labs.csv and nhanes_checks.csv
"""

from __future__ import annotations

import argparse
import re
import urllib.request

import numpy as np
import pandas as pd

import run_pipeline as rp

RAW_DIR = rp.PROJECT_ROOT / "data" / "external" / "nhanes"
LABS_CSV = rp.TABLES_DIR / "nhanes_labs.csv"
CHECKS_CSV = rp.TABLES_DIR / "nhanes_checks.csv"
CDC = "https://wwwn.cdc.gov/Nchs/Data"
COMPONENTS = ["DEMO", "GHB", "GLU", "BIOPRO", "TRIGLY", "TCHOL", "DIQ", "KIQ_U", "BPQ"]
YEARS = {"P": 3.2, "L": 2.0}  # the CDC weights each release to the whole population; pool in proportion to years
AGE_BINS = [19, 39, 49, 59, 69, 79, 200]  # NHANES top-codes age at 80
# test: (condition it signals, weight to use)
TESTS = {"glucose_fasting": ("type2_diabetes", "w_fast"), "HbA1c": ("type2_diabetes", "w_blood"),
         "creatinine": ("chronic_kidney_disease", "w_blood"), "eGFR": ("chronic_kidney_disease", "w_blood"),
         "LDL": ("hyperlipidemia", "w_fast"), "total_cholesterol": ("hyperlipidemia", "w_fast")}


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    urls = {f"P_{c}.xpt": f"{CDC}/Nhanes/Public/2017/DataFiles/P_{c}.xpt" for c in COMPONENTS}
    urls |= {f"{c}_L.xpt": f"{CDC}/Nhanes/Public/2021/DataFiles/{c}_L.xpt" for c in COMPONENTS}
    urls |= {f"{n}.{e}": f"{CDC}/nhanes3/{d}/{n}.{e}"
             for n, d in [("lab", "1a"), ("adult", "1a"), ("labse", "3a")] for e in ("dat", "sas")}
    for name, url in urls.items():
        if not (RAW_DIR / name).exists():
            with urllib.request.urlopen(url, timeout=300) as response:
                (RAW_DIR / name).write_bytes(response.read())
            print("saved", name)


def egfr_2021(creatinine, age, female) -> np.ndarray:
    """CKD-EPI 2021 creatinine equation, without race (Inker et al., 2021)."""
    kappa, alpha = np.where(female, 0.7, 0.9), np.where(female, -0.241, -0.302)
    ratio = np.asarray(creatinine, dtype=float) / kappa
    return (142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.200
            * 0.9938 ** np.asarray(age, dtype=float) * np.where(female, 1.012, 1.0))


def load_release(release: str) -> pd.DataFrame:
    frames = [pd.read_sas(RAW_DIR / (f"P_{c}.xpt" if release == "P" else f"{c}_L.xpt")).set_index("SEQN")
              for c in COMPONENTS]
    d = pd.concat([f.loc[:, ~f.columns.str.startswith("WT") | f.columns.str.match("WTMEC|WTPH|WTSAF")]
                   for f in frames], axis=1)
    d = d.loc[:, ~d.columns.duplicated()]  # the same weight comes with several files
    share = YEARS[release] / sum(YEARS.values())
    on_statin = d["BPQ100D" if release == "P" else "BPQ101D"] == 1
    out = pd.DataFrame({
        "release": release, "age": d["RIDAGEYR"], "female": d["RIAGENDR"] == 2, "pregnant": d["RIDEXPRG"] == 1,
        # The later release has its own blood-draw weight; the CDC asks for it with all blood tests.
        "w_blood": d["WTMECPRP" if release == "P" else "WTPH2YR"] * share,
        "w_fast": d["WTSAFPRP" if release == "P" else "WTSAF2YR"] * share,
        "glucose_fasting": d["LBXGLU"], "HbA1c": d["LBXGH"], "creatinine": d["LBXSCR"],
        "LDL": d["LBDLDLN"], "total_cholesterol": d["LBXTC"],
        "told_type2_diabetes": d["DIQ010"].map({1: 1.0, 2: 0.0, 3: 0.0}),  # 3 is borderline
        "told_chronic_kidney_disease": d["KIQ022"].map({1: 1.0, 2: 0.0}),
        "told_hyperlipidemia": d["BPQ080"].map({1: 1.0, 2: 0.0}).mask(on_statin, 1.0)})
    out["eGFR"] = egfr_2021(out["creatinine"], out["age"], out["female"])
    return out[(out["age"] >= 20) & ~out["pregnant"]]


def past_criterion(d: pd.DataFrame, condition: str) -> pd.Series:
    """1 past the simulator's diagnostic cutoff, 0 below, NaN if a needed test is missing."""
    if condition == "type2_diabetes":
        hit, known = (d["glucose_fasting"] >= 126) | (d["HbA1c"] >= 6.5), d[["glucose_fasting", "HbA1c"]].notna().all(axis=1)
    elif condition == "chronic_kidney_disease":
        hit, known = d["eGFR"] < 60, d["eGFR"].notna()
    else:
        hit, known = d["LDL"] >= 160, d["LDL"].notna()
    return hit.astype(float).where(known)


def standardise(d: pd.DataFrame, weight: str, target: pd.Series) -> pd.Series:
    """Rescale survey weights so each age-sex cell carries its share of the simulated patients."""
    cell = cells(d["age"], d["female"])
    return d[weight] * cell.map(target) / cell.map(d[weight].groupby(cell).sum() / d[weight].sum())


def cells(age, female) -> pd.Series:
    band = pd.cut(age, AGE_BINS, labels=False)
    return band.astype("Int64").astype(str) + np.where(female, "F", "M")


def weighted(x: pd.Series, w: pd.Series) -> tuple[float, float]:
    mean = float(np.average(x, weights=w))
    return mean, float(np.sqrt(np.average((x - mean) ** 2, weights=w)))


def lab_table(d: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    adults = patients[patients["age"] >= 20]
    target = cells(adults["age"], adults["sex"].eq("F")).value_counts(normalize=True)
    rows = []
    for test, (condition, weight) in TESTS.items():
        # Diabetes needs both tests, so its group is always read from the fasting sample.
        weight = "w_fast" if condition == "type2_diabetes" else weight
        x = d[(d[weight] > 0) & d[test].notna() & past_criterion(d, condition).notna()]
        x = x.assign(w=standardise(x, weight, target))
        x = x[x[f"told_{condition}"] == 0]
        past = past_criterion(x, condition) == 1
        mean, sd = weighted(x.loc[~past, test], x.loc[~past, "w"])
        rows.append({"test_name": test, "healthy_mean": mean, "healthy_sd": sd,
                     "undiagnosed_mean": weighted(x.loc[past, test], x.loc[past, "w"])[0],
                     "floor": x[test].min(), "n_healthy": int((~past).sum()), "n_undiagnosed": int(past.sum())})
    return pd.DataFrame(rows).set_index("test_name")


def read_fixed(name: str, columns: dict[str, str]) -> pd.DataFrame:
    """Read chosen columns of a NHANES III fixed-width file, using the positions in its SAS program."""
    text = (RAW_DIR / f"{name}.sas").read_text(errors="ignore")
    positions = text[re.search(r"^\s*INPUT\b", text, re.M).start():]  # LENGTH statements come first
    spans = {}
    for var in columns:
        lo, hi = re.search(rf"^\s+{var}\s+(\d+)(?:-(\d+))?\s*$", positions, re.M).groups()
        spans[var] = (int(lo) - 1, int(hi or lo))
    out = pd.read_fwf(RAW_DIR / f"{name}.dat", colspecs=list(spans.values()), names=list(spans), header=None)
    return out.apply(pd.to_numeric, errors="coerce").rename(columns=columns).set_index("SEQN")


PLAUSIBLE = {"fast": (0, 48), "glucose_fasting": (30, 700), "HbA1c": (3, 20), "creatinine": (0.2, 20),
             "LDL": (10, 600), "total_cholesterol": (50, 800)}  # NHANES III codes missing values as 888...


def repeat_exam() -> pd.DataFrame:
    """Adults with no diagnosed diabetes, fasting 8 hours or more at both NHANES III exams."""
    first = read_fixed("lab", {"SEQN": "SEQN", "HSAGEIR": "age", "PHPFAST": "fast_1", "G1P": "glucose_fasting_1",
                               "GHP": "HbA1c_1", "CEP": "creatinine_1", "LCP": "LDL_1", "TCP": "total_cholesterol_1"})
    again = read_fixed("labse", {"SEQN": "SEQN", "PHRFAST": "fast_2", "G1R": "glucose_fasting_2", "GHR": "HbA1c_2",
                                 "CER": "creatinine_2", "LCR": "LDL_2", "TCR": "total_cholesterol_2"})
    told = read_fixed("adult", {"SEQN": "SEQN", "HAD1": "told"})
    d = first.join(again, how="inner").join(told, how="left")
    for col in d.columns.difference(["age", "told"]):
        lo, hi = PLAUSIBLE[col[:-2]]
        d[col] = d[col].where(d[col].between(lo, hi))
    return d[(d["age"] >= 20) & (d["told"] == 2) & (d["fast_1"] >= 8) & (d["fast_2"] >= 8)]


def within_person(first: pd.Series, second: pd.Series) -> dict[str, float]:
    ok = first.notna() & second.notna()
    a, b = first[ok], second[ok]
    sd = float(np.sqrt(((a - b) ** 2).mean() / 2))
    return {"n_pairs": int(ok.sum()), "within_sd": sd, "within_cv": sd / float((a + b).mean() / 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true")
    if parser.parse_args().download:
        download()
        return
    from research import simulator as sim

    d = pd.concat([load_release(r) for r in YEARS])
    source = sim.load_source()
    table = lab_table(d, source["patients"])
    pairs = repeat_exam()
    for test in table.index:
        if f"{test}_1" in pairs:
            for key, value in within_person(pairs[f"{test}_1"], pairs[f"{test}_2"]).items():
                table.loc[test, key] = value
    # eGFR has no repeat of its own: near its healthy mean it moves about 1.2% per 1% of creatinine.
    table.loc["eGFR", "within_cv"] = 1.2 * table.loc["creatinine", "within_cv"]
    table.loc["eGFR", "n_pairs"] = table.loc["creatinine", "n_pairs"]
    table["within_sd"] = table["within_cv"] * table["healthy_mean"]
    old = sim.fit_params(source).labs.loc[table.index]
    for col in ("healthy_mean", "healthy_sd", "diagnosed_mean"):
        table[f"v1_{col}"] = old[col]
    rp.save_metrics(table.reset_index(), LABS_CSV)

    checks = []
    for name, part in [("2021 to 2023", d[d["release"] == "L"]), ("pooled", d)]:
        for condition in ("type2_diabetes", "chronic_kidney_disease", "hyperlipidemia"):
            weight = "w_blood" if condition == "chronic_kidney_disease" else "w_fast"
            past, told = past_criterion(part, condition), part[f"told_{condition}"]
            use = (part[weight] > 0) & past.notna() & told.notna()
            w = part.loc[use, weight]
            told_share = np.average(told[use], weights=w)
            hidden = np.average((told[use] == 0) & (past[use] == 1), weights=w)
            checks.append({"check": "prevalence", "sample": name, "condition": condition, "n": int(use.sum()),
                           "told": told_share, "undiagnosed": hidden,
                           "undiagnosed_share": hidden / (hidden + told_share)})
    for test, cutoff in [("glucose_fasting", 126), ("HbA1c", 6.5), ("LDL", 160)]:
        # How much of a first result past the cutoff is still there two weeks later.
        a, b = pairs[f"{test}_1"], pairs[f"{test}_2"]
        ok = a.notna() & b.notna()
        hit = ok & (a >= cutoff)
        base = a[ok & (a < cutoff)].mean()
        checks.append({"check": "persistence", "sample": "NHANES III", "condition": test, "n": int(hit.sum()),
                       "still_past_cutoff": float((b[hit] >= cutoff).mean()),
                       "share_of_gap_kept": float((b[hit].mean() - base) / (a[hit].mean() - base))})
    rp.save_metrics(pd.DataFrame(checks), CHECKS_CSV)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table.round(3).to_string())
        print(pd.DataFrame(checks).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
