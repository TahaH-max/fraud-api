# Decision log

One line per choice: what, alternatives, why, and the number that decided it.

- Time-based 70/15/15 split over random split: production always predicts the future; random splits leak it.
- PR-AUC over accuracy/ROC-AUC: 0.17% positives make accuracy meaningless and ROC-AUC optimistic.
- TODO: class weights vs none vs SMOTE (validation PR-AUC: ...)
- TODO: isotonic vs Platt calibration (validation Brier: ...)
- TODO: cost policy vs fixed threshold (test cost: ...)
- TODO: App Runner over ECS/Lambda (reason: ...)
