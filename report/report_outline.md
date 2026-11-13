# Pump Flow Prediction — Report Outline

> Reminder: final report must be a single PDF, max 10 pages (excl. front
> page), 11pt font, 2cm margins, with an ITU-compliant front page.
> This file is a planning outline only — not the deliverable itself.

1. **Front page** (ITU template — name, student IDs, course, date)
2. **Introduction** — problem framing, Grundfos context, what's covered
3. **Data Cleaning & EDA**
   - Case 1 vs. Case 2 overview, missing values / outliers found
   - Visualization(s) + what they show
4. **Task 0 — Pump physics polynomial**
   - Feature construction, feature selection method, final expression
   - Test error + error-vs-flow plot
5. **Task 1 — Linear baseline (Case 1)**
   - Features used, test error, model parameters
6. **Task 2 — M1/M2/M3 (Case 1)**
   - For each: application details, hyperparameter selection,
     correctness assessment (scratch vs. reference)
   - Comparative performance table
7. **Task 3 — Case 2 (M4)**
   - Feature engineering, GroupKFold setup, hyperparameters
   - Test error, error-vs-flow plot, metric justification
8. **Discussion**
   - Cross-task/model comparison, why some perform better
9. **Outlook**
   - What Grundfos could change in data collection/monitoring
10. **References** (textbooks, external code, GenAI usage)

## Page budget (rough, out of 10)
- Intro: 0.5
- EDA: 1.5
- Task 0: 1
- Task 1: 0.5
- Task 2: 2.5
- Task 3: 2
- Discussion + Outlook: 1.5
- References: 0.5
