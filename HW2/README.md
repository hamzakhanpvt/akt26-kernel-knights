# HW2 · AI Methods Shoot-out (Session 2)

**Notebook:** [L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb](L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb), executed top to bottom (21 of 21 code cells, no errors), with a filled model card.
**Input:** [beijing_clean_team1063.csv.gz](beijing_clean_team1063.csv.gz), our Week 1 export: 315,648 station-hours, 307,917 PM2.5 labels, 12 stations, March 2013 to February 2016. PM10 is not in the file.

**Goal.** Choose one model the agency can trust to (a) estimate PM2.5 when a monitor is down and (b) raise an alert when PM2.5 exceeds 75 µg/m³. The final year (March 2016 to February 2017) is used exactly once, in Task 6.

## Design rules we followed

- The same five chronological folds for every model, grouped by timestamp, with a 24-hour gap so neighbouring hours cannot leak across the split.
- All preprocessing (imputation, scaling, encoding) inside the scikit-learn pipeline, so it is refitted in every fold.
- No PM10 in the virtual sensor, and no tuning or threshold changes after looking at the test year.

## What we implemented (Part B, `In [14]` to `In [21]`)

| Task | What we did | Key number |
|---|---|---|
| 1 · Leaderboard | Six regressors on all 307,917 labelled hours, including Extra Trees and Elastic Net, which are not in the lecture's model zoo | Extra Trees CV RMSE 42.79 ± 9.52 µg/m³ |
| 2 · Tuning | Grid search on the top two models | Extra Trees (max_features 0.8, min_samples_leaf 3): 42.64 ± 9.11. The 0.16 gain is far smaller than the fold spread. |
| 3 · Alert | Three classifiers. Threshold chosen by cost, with a missed unhealthy hour costing 5 false alarms, on March–August 2015 and checked on September–February | Histogram boosting, threshold 0.120 |
| 4 · Regimes | PCA + k-means (k = 3 chosen by two criteria) and DBSCAN on daily PM2.5 profiles. Tested yesterday's regime as a feature. | DBSCAN noise rate 5.8 % near Spring Festival vs 0.3 % otherwise. The regime feature gained 0.17 µg/m³. |
| 5 · Neural nets | One hidden layer (32 ReLU units) written from scratch in NumPy with mini-batch back-propagation, a scikit-learn MLP learning curve, and a 24-hour-ahead forecast with lag and rolling features | Forecast 76.11 vs persistence 86.59 µg/m³ (−12.1 %) |
| 6 · Final test | Fitted once on all training years and scored once on the held-out year, overall, by station and by season | See below |
| Bonus · HPC | The same three-candidate, five-fold search with 1, 2 and 4 workers | 3.20× speed-up, 79.9 % efficiency at 4 workers |

## Final test year (102,753 observed station-hours, evaluated once)

| Virtual sensor (Extra Trees) | | Alert (Histogram boosting, p ≥ 0.120) | |
|---|---:|---|---:|
| RMSE | 37.804 µg/m³ | Precision | 70.5 % |
| MAE | 22.799 µg/m³ | Recall | 95.3 % |
| R² | 0.791 | Missed unhealthy hours / false alarms | 1,776 / 15,198 |

**Where the model fails.** It is worst at Wanshouxigong (RMSE 42.64) and in winter (50.90). Above the training 95th percentile (242 µg/m³) it underestimates by 59.3 µg/m³ on average, which is exactly when an alert matters most. The model card in the notebook lists the intended use and limitations.

**Notes on the evidence.**
- Validation numbers (cross-validation, the 2015–16 confusion matrix) and test numbers (Task 6) are reported separately and should not be mixed.
- The MLP learning curve uses a target that is standardized inside each fit and converted back before scoring.
- Some displays of training-only results were buffered during the original run and appear after their cells finished. The held-out evaluation in Task 6 was run once.

Figures: [docs/figures/hw2](../docs/figures/hw2). How to rerun: [REPRODUCE.md](../REPRODUCE.md#hw2--ai-methods-python).
