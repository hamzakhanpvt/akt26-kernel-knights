# HW1 · The Air-Quality Data Challenge (Session 1)

**Notebook:** [L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb](L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb), executed top to bottom (25 of 25 code cells, no errors). GitHub renders it with all outputs.

**Goal.** Build a "virtual PM2.5 sensor": estimate missing hourly PM2.5 at 12 Beijing stations from gases, weather, time and station, without PM10. The organizers' generator gives each team its own corrupted merge of the UCI data (our seed is 2063). We had to find the problems, repair them, and show with numbers whether the cleaning helped on the untouched final year (March 2016 to February 2017).

## What we implemented (Part B, `In [16]` to `In [24]`)

| Task | What we did | Where |
|---|---|---|
| 1 · Audit | Checked all six data-quality dimensions on 317,970 rows. Found 2,322 extra station-hour records, 710 duplicate groups with conflicting O3, 36 station spellings for 12 stations, a CO series at Wanshouxigong (2014) at about 1/1000 of normal scale, and an 8-hour clock shift at Dongsi (2015), detected from the hourly serial numbers. Wrote an issue log with counts. | `In [16]`, `In [17]` |
| 2 · Repairs | One reusable `clean_basic()` function. It fixes the clock **before** removing duplicates, so a shifted hour is not mistaken for a re-upload. It also restores the CO units, turns sentinel −999 and impossible values into missing, and flags flat lines (12 h or more) and PM2.5 > PM10 records. | `In [18]` |
| 3 · Imputation | Hid known NO2 and O3 values (single hours and 24-hour gaps) and compared four imputers. Chose a causal carry-forward of up to 2 hours for short gaps. Longer gaps are left to a median fitted inside each training fold. PM2.5 targets are never filled. | `In [19]` |
| 4 · Outliers | Separated a sensor fault (67 h flat line at Changping) from a real regional smog episode (25 Dec 2015, network median 505.8 µg/m³), which we kept. Compared skewness before and after log1p. | `In [20]` |
| 5 · Cross-validation | Five chronological folds, grouped by timestamp, with all preprocessing inside the pipeline. Compared three variants. | `In [21]` |
| 6 · Impact | Trained the same boosting model on the naive merge and on our cleaned data and scored both on the **same 97,979 final-year hours**. | `In [22]` |
| Bonus · Parallel | Cleaned the 12 stations in parallel with joblib, checking that the parallel result equals the serial one. | `In [23]` |
| Export | Wrote `beijing_clean_team1063.csv.gz` for HW2 (see the note below). The organizers' submission check in `In [25]` passed. | `In [24]` |

## Key results

| Pipeline (same 97,979 final-year hours) | RMSE (µg/m³) | MAE (µg/m³) | R² |
|---|---:|---:|---:|
| Naive merge | 37.275 | 22.334 | 0.795 |
| Our cleaning | **36.987** | **22.233** | **0.798** |

Cleaning lowered RMSE by 0.29 µg/m³ (0.77 %), with improvements at 10 of 12 stations. Chronological CV chose "median + missing-value flags" (41.51 ± 8.82 µg/m³). Parallel cleaning: 0.954 s with 1 worker, 0.760 s with 2 and 0.820 s with 4 (best speed-up 1.26× at 2 workers). The work per station is too small for more threads to pay off.

**Limitation.** The comparison only covers hours with a complete reference record, so it may under-represent long outages and severe episodes.

## Important: two sets of label flags

Task 5 and Task 6 use the label exclusions derived from our HW1 audit (286,871 usable training labels). The exported file keeps the **earlier** exclusion flags that were already used for HW2, so that HW2 stays reproducible. The two sets differ on 21,642 station-hours, and the notebook prints this in the export cell. The export is written to reproduce the HW2 input, [`HW2/beijing_clean_team1063.csv.gz`](../HW2/beijing_clean_team1063.csv.gz): 315,648 station-hours and 307,917 PM2.5 labels. We checked this during the original session, but the notebook does not save that comparison, so after a rerun use `scripts/compare_export.py` to confirm it (see [REPRODUCE.md](../REPRODUCE.md#hw1--data-cleaning-python)). HW1 and HW2 also score different final-year subsets (97,979 vs 102,753 hours), so their RMSE values should not be compared head to head.

Figures: [docs/figures/hw1](../docs/figures/hw1). How to rerun: [REPRODUCE.md](../REPRODUCE.md#hw1--data-cleaning-python).
