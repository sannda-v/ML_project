# Machine Learning Exam Project 2026 — Pump Flow Prediction (with Grundfos)

Aneta Ferancova, Alexandra Iovu

## Structure

```
ML_project/
├── data/            # case1 (single pump, stable) and case2 (multi-pump, stable + transient)
│                    # *_clean.csv files are written by notebooks/01_eda.ipynb
├── src/             # shared code: data loading, metrics, plotting,
│                    # from-scratch decision tree (M1) and neural network (M2)
├── notebooks/       # one notebook per task
├── tests/           # correctness checks of the from-scratch models against scikit-learn
└── results/         # result tables (.csv) and figures used in the report
```

## How to run

```
pip install -r requirements.txt
```

Run the notebooks in order from inside `notebooks/`:

| Notebook | Task |
|---|---|
| `01_eda.ipynb` | Data cleaning and exploratory analysis; writes `data/*_clean.csv` |
| `02_task0_pump_physics.ipynb` | Task 0: power polynomial P(n, Q) with forward selection |
| `03_task1_linear_baseline.ipynb` | Task 1: linear baseline for Q (case 1) |
| `04_task2_models_case1.ipynb` | Task 2: M1 decision tree, M2 neural network (from scratch + reference), M3 random forest |
| `05_task3_case2.ipynb` | Task 3: M4 gradient boosting on unseen pumps (GroupKFold on `pump_id`) |

Correctness tests for the from-scratch models:

```
cd tests
pytest
```
