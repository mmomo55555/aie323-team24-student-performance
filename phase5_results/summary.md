# Phase 5 results
Models chosen using training CV only. Held-out scores:
## Early
- Classification: logistic_regression; macro F1 0.487 (before 0.487), High-risk recall 0.308; missed 18 of 26 High-risk students.
- Regression: random_forest; RMSE 4.152 (before 4.183), MAE 3.099, R² 0.093.
## Mid
- Classification: logistic_regression; macro F1 0.753 (before 0.763), High-risk recall 0.846; missed 4 of 26 High-risk students.
- Regression: gradient_boosting; RMSE 2.357 (before 2.402), MAE 1.572, R² 0.708.
## Late
- Classification: gradient_boosting; macro F1 0.825 (before 0.809), High-risk recall 0.962; missed 1 of 26 High-risk students.
- Regression: gradient_boosting; RMSE 1.512 (before 1.577), MAE 0.945, R² 0.880.

## Limitations and future work
- Small sample from two Portuguese schools: validate on a larger independent cohort; compare macro F1, High-risk recall and RMSE.
- Early/mid absences may include future information: collect timestamped attendance and evaluate prospectively using only available information.
- Risk estimates may miss students or vary between groups: assess subgroup recall and false alarms, then test training-only threshold optimization with calibrated probabilities.
- Zero grades may reflect different circumstances: collect assessment/dropout status and test a two-stage model with independent validation.
Prioritize time-aligned features and external validation, then subgroup evaluation and zero-grade modeling.