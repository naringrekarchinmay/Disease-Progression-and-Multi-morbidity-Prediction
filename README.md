# Adaptive Measurement Scheduling for Multimorbidity Progression

[![CI](https://github.com/naringrekarchinmay/Disease-Progression-and-Multi-morbidity-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/naringrekarchinmay/Disease-Progression-and-Multi-morbidity-Prediction/actions/workflows/ci.yml)

This began as the ISEM 735 project at Harrisburg University (Chinmay Naringrekar; instructor Dr. Siamak Aram). The
course is finished and the project continues independently.
It asks whether a predictive model can schedule outpatient lab visits better than a fixed calendar, borrowing
the smart-sampling idea from wireless sensor networks. The course results are
frozen at tag `isem735-final` (commit `8c43c38`). For a one-page summary, see [docs/FINDINGS.md](docs/FINDINGS.md).

Four research questions:

- **RQ1.** Do sequence models (time-decay GRU, Transformer) predict multimorbidity progression better than
  calibrated XGBoost? (No: XGBoost leads in every lab version, with paired bootstrap CIs at seed 42 and the same
  ordering at all five seeds.)
- **RQ2.** Does scheduling labs by predictive uncertainty beat a fixed interval at the same spend?
- **RQ3.** Can a policy learned offline (fitted Q-iteration) beat fixed schedules, and can off-policy
  evaluation (FQE, importance sampling) tell? Answered in a semi-synthetic simulator with known disease onset,
  rerun after the course with real lab values from a CDC survey ([notes](research/simulator_v2_notes.md)).
- **RQ4.** Does the choice of uncertainty signal move monitoring between patient groups?

## Layout

| Path | Contents |
|---|---|
| `research/` | Experiment modules and shared helpers (38 Python files), with docstrings describing each, plus notes (`*_notes.md`, `preregistration.md`, `simulator_spec.md`) written as the work ran |
| `src/` | Shared loading, cleaning, features and event sequences |
| `service/`, `Dockerfile` | Prediction service and its image (see below) |
| `tests/` | 250 tests plus 1 expected failure (course simulator diabetes prevalence) with the data present, about 75 s; 203 run and 48 skip without it |
| `outputs/tables/` | Every CSV behind the reported tables (committed) |
| `outputs/figures/` | Exploratory and audit figures (committed) |
| `notebooks/`, `app/` | Earlier ANLY 530 coursework (notebooks 01 to 10 and the app; see below) and the ISEM 735 data audit (`11_data_audit.ipynb`) |

## Data

Synthetic patients only: Nefedov, S. (2026). *Patient records 100K patients, 15 conditions* (Version 3) [Data set].
Kaggle. https://www.kaggle.com/datasets/sergionefedov/patient-records-100k-patients-15-conditions

Put the five CSVs (`patients`, `diagnoses`, `lab_results`, `medications`, `outcomes`) in `data/`. They are not
committed (about 250 MB). Derived data in `data/processed/` and models in `models/` are rebuilt by the code.

Simulator version 2 also uses real lab values from the public CDC NHANES survey. The summary table it needs is
committed (`outputs/tables/nhanes_labs.csv`); `python -m research.nhanes --download` fetches the survey files (about
150 MB) if you want to rebuild it.

## Setup and run

Python 3.12 (tested with 3.12.11, PyTorch 2.14.0, XGBoost 3.3.0, Optuna 4.5.0, scikit-learn 1.9.0, pandas 2.3.3).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Run order (from the repository root; PyTorch and XGBoost always run in separate processes):

```bash
python run_pipeline.py --step features && python run_pipeline.py --step models
python -m research.data                                                     # leak-free features and sequences
python -m research.lead_time
python -m research.calibration && python -m research.gru_model
python -m research.uncertainty && python -m research.transformer_model
python -m research.evaluation_spike && python -m research.cost_model
python -m research.equity && python -m research.equity_xgb                  # RQ4, recorded data
python -m research.scheduling && python -m research.lab_constraint            # RQ2 masking, three lab versions
python -m research.seed_runs && python -m research.model_ci                   # five seeds, paired CIs
python -m research.hparam_torch && python -m research.hparam_xgb              # pre-registered search (torch first)
python -m research.lab_version_torch && python -m research.lab_version_xgb && python -m research.lab_version_ci
python -m research.shap_xgb
python -m research.simulator_validation --patients 100000 && python -m research.simulator_smoke
python -m research.simulator_sweep && python -m research.simulator_prediction && python -m research.simulator_policy
python -m research.simulator_mdp && python -m research.simulator_fqi && python -m research.simulator_ope
python -m research.simulator_sensitivity && python -m research.simulator_sensitivity --analyze
python -m research.simulator_equity --replicates 0   # repeat per replicate, then --analyze
python -m research.simulator_v2 && python -m research.simulator_v2 --beta 0.8   # version 2, real lab values
python -m research.simulator_v2 --noise between --factors base
python -m research.simulator_v2 --validate && python -m research.simulator_v2 --analyze
```

Seeds: recorded-data split 42 (five-seed checks use model seeds 42 and 1 to 4 on that split); simulator replicate r uses
42 + 1000r (evaluation) and 43 + 1000r (training); the threshold-policy run also uses seed 44 for threshold calibration.

## Prediction service

A small API that takes a patient's history and returns the risk that they go from at most one condition to two or
more within three years. **It is trained on synthetic patients and is not for use in care.** Every answer says so.

```bash
docker build -t risk-service . && docker run -p 8000:8000 risk-service   # or: uvicorn service.app:app
```

Send a patient to `POST /predict`; `http://localhost:8000/docs` lists the fields, and `service/examples.json` holds two
sample requests with their expected answers. CI builds the image, starts it and checks those answers.

- **Model:** the calibrated XGBoost of `research/lab_constraint.py` on the eight universal lab tests, unchanged
  (test AUROC 0.827). `service/model.joblib` is a copy, so the image needs no training data.
- **Same inputs as training:** the service calls the function that built the training table. Rebuilt from the raw
  records, 10,412 of the 10,414 test patients get exactly their saved risk. The other two have a creatinine of exactly
  1.2 that the raw data flags as abnormal.
- **Refused requests:** two or more conditions already, records older than four years or after the prediction date,
  medication before its diagnosis, and unknown or out-of-range values.
- **Charlson index:** the training data has one undated score per patient, which already reflects later diagnoses. The
  model relies on it: the sample patient's risk goes from 0.34 at score 0 to 0.64 at score 1. A score known today is
  likely to give too low a risk. Without this input AUROC falls to 0.812.
  Measured in December 2026 over three seeds, dropping it costs about 0.008 on all tests, 0.015 on the eight-test panel
  and 0.020 on the constrained panel. The course notes give 0.001, from an earlier check.

---

# Earlier coursework: Disease Progression and Multimorbidity Trajectory Prediction (ANLY 530)

The sections below describe the notebook project this repository started as.

This project uses synthetic electronic health record (EHR) data from 2018 to 2024 to predict disease progression and multimorbidity risk at the patient level.

The project is structured for an ANLY 530 style machine learning course project: it includes problem definition, data loading, cleaning, exploratory analysis, feature engineering, baseline models, advanced models, evaluation, explainability, and a final results summary.

## Project Question

Can patient demographics, baseline diagnoses, lab history, medication history, and prior hospitalization patterns predict:

- Future hospitalization risk from 2022 through 2024
- Future ICU admission risk
- Future 30-day readmission risk
- Progression into multimorbidity among patients with fewer than two baseline conditions

## Data

Raw synthetic EHR files are expected in `data/raw/`. This repository currently also supports the CSV files directly under `data/`, which matches the provided starting dataset.

Expected source files:

- `patients.csv`
- `diagnoses.csv`
- `lab_results.csv`
- `medications.csv`
- `outcomes.csv`

## Leakage-Aware Design

The modeling notebooks use a time cutoff:

- Predictors: events on or before `2021-12-31`
- Targets: future events from `2022-01-01` through `2024-12-31`

The patient-level `dx_*` columns are excluded from model predictors because they may represent all-time diagnoses. Instead, baseline condition features are derived from dated diagnosis events before the cutoff.

## Repository Structure

```text
disease-progression-multimorbidity/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
├── src/
├── models/
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── reports/
├── app/
├── requirements.txt
├── README.md
├── .gitignore
└── AGENTS.md
```

## Notebook Workflow

Run the notebooks in order:

1. `01_data_loading.ipynb`
2. `02_data_cleaning.ipynb`
3. `03_eda_patient_profiles.ipynb`
4. `04_multimorbidity_patterns.ipynb`
5. `05_feature_engineering.ipynb`
6. `06_baseline_models.ipynb`
7. `07_progression_prediction_models.ipynb`
8. `08_model_evaluation.ipynb`
9. `09_explainability_shap.ipynb`
10. `10_final_results_summary.ipynb`

Each notebook includes purpose, imports, data loading, main analysis or modeling, key findings, and saved outputs.

## Setup

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Optional libraries such as XGBoost, LightGBM, SHAP, and lifelines are included in `requirements.txt` because they are useful for advanced modeling and explainability.

## Outputs

Generated artifacts are written to:

- `data/processed/modeling_dataset.csv`
- `outputs/figures/`
- `outputs/tables/`
- `outputs/reports/final_results_summary.md`
- `models/`

## Streamlit App

After running the modeling notebooks, launch the dashboard:

```bash
streamlit run app/streamlit_app.py
```

The app summarizes the processed dataset, model metrics, and available figures.

## Course Guideline Coverage

This project directly addresses the requested sections:

- Problem definition and motivation
- EDA and pre-processing
- Feature definition and refinement
- Baseline and advanced modeling
- Train/test validation
- Multiple performance metrics
- Model comparison tables and graphs
- Explainability through feature importance and optional SHAP
- Final summary suitable for report and presentation preparation

