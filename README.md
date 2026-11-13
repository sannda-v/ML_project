# Machine Learning Exam Project 2026 — Pump Flow Prediction (w/ Grundfos)

ITU Copenhagen, BSc Data Science, Fall 2026. Predicting pump flow rate `Q`
from sensor measurements, in partnership with Grundfos.

Deadline: **December 18, 2 pm** via Wiseflow. Report limit: **10 pages**
(11pt font, 2cm margins), excluding front page.

## Setup

```bash
pip install -r requirements.txt
```

Place `train1.csv`, `test1.csv` in `data/case1/` and `train2.csv`,
`test2.csv` in `data/case2/` (already included in this repo).

## Repo structure

```
MLProject2026/
├── data/                 # case1 (stable, single pump) and case2 (multi-pump, transient)
├── src/                  # shared code: loading, features, metrics, from-scratch models
├── notebooks/            # one notebook per task, imports from src/
├── tests/                # correctness checks for from-scratch models vs. reference libs
├── results/figures/       # saved plots for the report
└── report/               # report.tex (or .docx) — the actual deliverable
```

## Tasks

| Task | Description | Data |
|---|---|---|
| 0 | Recover pump physics polynomial `P = Σ α_ij n^i Q^j` via Linear Regression + feature selection | case1 |
| 1 | Linear Regression baseline for `Q` from `n`, `P`, `Δp` | case1 |
| 2 | M1 Decision Tree, M2 Neural Network (both from scratch + reference), M3 free choice | case1 |
| 3 | M4 best-effort model, GroupKFold by `pump_id`, drop `elapsed_s` | case2 |

## Task repartition (2 people)

**Person A**
- [ ] Repo setup + `src/data_utils.py`, `src/metrics.py` (shared)
- [ ] EDA notebook (case1 + case2)
- [ ] Task 0 — pump physics polynomial
- [ ] Task 2 — M1 Decision Tree (from scratch + reference + correctness check)
- [ ] Task 2 — M3 (free choice model)
- [ ] Report: Data Cleaning/EDA section, M1 + M3 write-up

**Person B**
- [ ] Task 1 — Linear Regression baseline
- [ ] Task 2 — M2 Neural Network (from scratch + reference + correctness check + hyperparameter search)
- [ ] Task 3 — case 2 feature engineering, GroupKFold, M4, tuning
- [ ] Report: Feature extraction/selection section, M2 + M4 write-up

**Shared**
- [ ] Results comparison & discussion section
- [ ] Outlook section
- [ ] GenAI usage + code references (cite per ITU policy)
- [ ] Page limit / formatting check (10 pages, 11pt, 2cm margins)
- [ ] Final zip + single Wiseflow submission

See the Trello board for live task tracking and status.

## Notes

- From-scratch models (M1, M2) may only use Python stdlib + NumPy/SciPy for
  the training/prediction logic itself. Pre-processing and visualization are
  unrestricted.
- Case 2: no pump appears in both train and test — use `GroupKFold` on
  `pump_id` for any internal validation splits to avoid leakage.
- Cite any GenAI assistance and any external code per the course's GenAI
  policy and the ITU referencing guide.
