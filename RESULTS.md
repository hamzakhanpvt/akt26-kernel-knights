# Results and evidence

Every number and figure on this page comes from the archived notebooks, exports and logs in this repository. Nothing was rerun or edited for this page. The figures were copied byte for byte from the notebook outputs by [`scripts/extract_figures.py`](scripts/extract_figures.py), and `python scripts/verify_results.py` checks the headline numbers against the saved outputs.

**Data splits used below.** *Training years*: March 2013 to February 2016. *Validation*: chronological cross-validation folds inside the training years, or the 2015–16 training year where stated. *Final / test year*: March 2016 to February 2017, untouched until the last task of each notebook. Validation and test numbers answer different questions and are not mixed.

- [HW1 · Data cleaning](#hw1--data-cleaning)
- [HW2 · AI methods](#hw2--ai-methods)
- [HW3 · Cholesky speed run](#hw3--cholesky-speed-run)
- [HW4 · CUDA kernels](#hw4--cuda-kernels)

---

## HW1 · Data cleaning

Notebook: [HW1/L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb](HW1/L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb)

**Issue log (Task 1, `In [17]`, training years, our team's merged file):**

| Dimension | Where | Problem | Count | Our decision |
|---|---|---|---:|---|
| Completeness | Network (NO2 worst) | Real gaps plus extra logger drop-outs | 18,900 NO2 cells | Carry short gaps forward ≤ 2 h; fold-fitted median for long gaps |
| Uniqueness | Network | Repeated uploads | 2,322 rows | Keep one record per station and local hour |
| Uniqueness | Gucheng, 2014-01 | Duplicate rows disagree on O3 | 710 groups | Keep the lower O3 (re-uploads were +1) |
| Validity | TEMP, PRES | Sentinel −999 | 1,272 | Set to missing |
| Validity | PM2.5 / PM10 | Fine particles exceed total | 22,210 | Flag the label |
| Validity | Changping, Dongsi | PM2.5 flat for ≥ 12 h | 645 | Flag the label |
| Accuracy | Wanshouxigong, 2014 | CO at ~1/1000 of normal scale | 8,445 | Multiply by 1000 |
| Timeliness | Dongsi, 2015 | Clock 8 h behind the serial-hour sequence | 8,803 | Rebuild time from the serial number |
| Consistency | Network | Station-name case and spaces (36 → 12) | 31,654 | Canonical names |
| Consistency | Network | Lower-case wind directions | 6,348 | Upper-case compass labels |

![Unit and clock checks](docs/figures/hw1/task1_unit_and_clock_checks.png)
*Figure 1.1 (Task 1, `In [16]`). Left: median recorded CO by station and year (log scale). Wanshouxigong drops about 1000-fold in 2014, a unit error. Right: mean temperature by hour of day at Dongsi in 2015. With the reported clock the daily maximum falls around 07:00, and with the clock rebuilt from the hourly serial numbers it moves to 15:00, an 8-hour shift.*

![Imputation study](docs/figures/hw1/task3_masked_imputation_rmse.png)
*Figure 1.2 (Task 3, `In [19]`). RMSE (µg/m³) of four imputers on NO2 and O3 values we hid on purpose in the final training year, for single missing hours and 24-hour gaps. Carry-forward wins for single hours but is poor for 24-hour gaps, where the network median with a station offset wins.*

| Best imputer (masked hours in 2015–16) | RMSE (µg/m³) |
|---|---:|
| NO2 · 1 h · carry forward ≤ 2 h + median | 11.66 |
| NO2 · 24 h · network median + station offset | 16.98 |
| O3 · 1 h · carry forward ≤ 2 h + median | 17.48 |
| O3 · 24 h · network median + station offset | 18.47 |

![Fault vs episode](docs/figures/hw1/task4_flat_line_vs_regional_episode.png)
*Figure 1.3 (Task 4, `In [20]`). Left: a 67-hour flat PM2.5 line at Changping (sensor fault, flagged). Right: the 25 December 2015 smog episode, when all 12 stations rose together (median 505.8 µg/m³). It is real, so we kept it.*

**Chronological cross-validation (Task 5, `In [21]`, training years, RMSE µg/m³, 5 folds):** median + missing-value flags 41.51 ± 8.82 (chosen); with log gases 41.51 ± 8.82; plain median 41.86 ± 9.15.

**Impact on the final year (Task 6, `In [22]`, the same 97,979 complete-case hours for both models):**

| Pipeline | Training rows | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Naive merge | 272,414 | 37.275 | 22.334 | 0.795 |
| Our cleaning | 286,871 | **36.987** | **22.233** | **0.798** |

![Naive vs cleaned](docs/figures/hw1/task6_final_year_naive_vs_cleaned.png)
*Figure 1.4 (Task 6, `In [22]`). Predicted vs observed PM2.5 (µg/m³) on the same final-year hours. Both models underestimate the highest concentrations.*

**Parallel per-station cleaning (bonus, `In [23]`, median of 3 trials):** 1 worker 0.954 s, 2 workers 0.760 s (1.26×), 4 workers 0.820 s (1.16×). The parallel output was checked to be identical to the serial output.

---

## HW2 · AI methods

Notebook: [HW2/L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb](HW2/L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb). Training input: 307,917 labelled station-hours. Five chronological folds with a 24-hour gap.

**Leaderboard (Task 1, `In [14]`, CV on training years, mean ± SD over 5 folds):**

| Model | RMSE (µg/m³) | MAE (µg/m³) | R² | Time (s) |
|---|---:|---:|---:|---:|
| **Extra trees** | **42.80 ± 9.52** | 25.66 ± 4.75 | 0.690 | 12.95 |
| Histogram boosting | 43.56 ± 11.81 | 26.03 ± 6.19 | 0.678 | 9.03 |
| Elastic net | 46.53 ± 6.20 | 30.78 ± 2.53 | 0.627 | 1.47 |
| Ridge | 46.73 ± 7.88 | 32.02 ± 5.07 | 0.624 | 1.11 |
| Decision tree | 48.31 ± 8.42 | 29.31 ± 4.95 | 0.600 | 2.78 |
| Mean baseline | 80.72 ± 19.43 | 61.66 ± 11.04 | −0.039 | 1.07 |

![Leaderboard](docs/figures/hw2/task1_leaderboard.png)
*Figure 2.1 (Task 1). Cross-validated RMSE with fold standard deviation as error bars.*

**Tuning (Task 2, `In [15]`):** Extra trees 42.80 → 42.64 ± 9.11 (max_features 0.8, min_samples_leaf 3; 70.9 s search). Histogram boosting 43.56 → 43.36 ± 11.57 (58.3 s). Both gains are much smaller than the fold-to-fold spread, so we report them as "no meaningful change".

**Alert classifier (Task 3, `In [16]`, PM2.5 > 75 µg/m³, a missed hour costs 5 false alarms):** histogram boosting had the best CV ROC AUC (0.947 ± 0.022). The threshold of 0.120 was chosen on March–August 2015 and checked on September 2015 to February 2016: recall 98.1 %, precision 72.6 %, cost 8,400 vs 14,185 at the default 0.5.

![Alert threshold and confusion matrix](docs/figures/hw2/task3_alert_confusion_and_threshold.png)
*Figure 2.2 (Task 3). Left: cost (5 × FN + FP) against the probability threshold on the selection window. Right: confusion matrix over the whole 2015–16 **validation** year at threshold 0.120. It includes the months used to pick the threshold, so it is descriptive. The test-year result is in Task 6.*

![Regimes](docs/figures/hw2/task4_pollution_regimes.png)
*Figure 2.3 (Task 4, `In [17]`). Typical day (median PM2.5 by hour) and monthly share of the three k-means regimes found in daily profiles from the training years.*

DBSCAN flagged 39 unusual station-days. Their rate was 5.8 % within three days of Spring Festival vs 0.3 % on other dates, though the date overlap alone cannot prove fireworks are the cause. Adding yesterday's regime as a feature improved CV RMSE by only 0.17 µg/m³ and needs earlier PM2.5 data, so we left it out of the recommended sensor.

![NumPy network loss](docs/figures/hw2/task5_numpy_hidden_layer_loss.png)
*Figure 2.4 (Task 5, `In [18]`). Training loss of our NumPy network (32 ReLU units, mini-batch back-propagation), on the standardized log scale: 0.586 → 0.215. Validation RMSE 47.84 µg/m³ on the last demo fold.*

![MLP learning curve](docs/figures/hw2/task5_mlp_learning_curve.png)
*Figure 2.5 (Task 5). scikit-learn MLP learning curve on the same five validation windows. Mean validation RMSE fell from 146.6 to 83.3 µg/m³ as the training prefix grew. The target is standardized inside each fit.*

![Forecast](docs/figures/hw2/task5_forecast_vs_persistence.png)
*Figure 2.6 (Task 5). 24-hour-ahead forecast RMSE per validation fold. Mean: persistence 86.59, boosting with basic lags 76.85, boosting with enhanced lags 76.11 µg/m³ (12.1 % better than persistence).*

**Final test year (Task 6, `In [19]`–`In [20]`, 102,753 observed station-hours, evaluated once):**

| | RMSE | MAE | R² | Alert precision | Alert recall |
|---|---:|---:|---:|---:|---:|
| Overall | 37.804 | 22.799 | 0.791 | 70.5 % | 95.3 % |
| Winter | 50.895 | 27.353 | 0.815 | 86.3 % | 95.3 % |
| Spring | 34.457 | 21.501 | 0.779 | 69.5 % | 93.8 % |
| Summer | 26.564 | 18.988 | 0.578 | 53.8 % | 96.6 % |
| Autumn | 35.266 | 23.414 | 0.759 | 73.4 % | 95.7 % |

Highest station RMSE: Wanshouxigong 42.64; lowest: Huairou 30.84. Above the training 95th percentile (242 µg/m³), the mean signed error was −59.3 µg/m³.

![Test year](docs/figures/hw2/task6_test_year_evaluation.png)
*Figure 2.7 (Task 6). Final test year, evaluated once. Left: predicted vs observed PM2.5. Middle: RMSE by season. Right: alert confusion matrix at the frozen 0.120 threshold (1,776 missed unhealthy hours, 15,198 false alarms; the top-left cell, printed by matplotlib as 5e+04, is 49,504 correct non-alerts).*

**Search scaling (bonus, `In [21]`, the same 3 candidates × 5 folds):**

| Workers | Time (s) | Speed-up | Efficiency |
|---:|---:|---:|---:|
| 1 | 93.064 | 1.00 | 100 % |
| 2 | 51.969 | 1.79 | 89.5 % |
| 4 | 29.107 | 3.20 | 79.9 % |

![Search speed-up](docs/figures/hw2/bonus_search_speedup.png)
*Figure 2.8 (bonus). Speed-up and efficiency of the parallel grid search. Every worker count found the same best RMSE (42.639).*

---

## HW3 · Cholesky speed run

Notebook: [HW3/AKT26_HW3_Kernel_Knights_Team1063.ipynb](HW3/AKT26_HW3_Kernel_Knights_Team1063.ipynb). Raw data: [bench_team1063.csv](HW3/bench_team1063.csv), [results_team1063.json](HW3/results_team1063.json). Julia 1.11.7, Intel Xeon Platinum 8573C, 8 Julia threads, 8 OpenBLAS threads, minimum of 3 trials, the same input matrix for every implementation.

![Threads](docs/figures/hw3/ch1_threads_speedup.svg)
*Figure 3.1 (Chapter 1, `In [10]`). Speed-up and efficiency of the threaded right-looking update at N = 1024 for 2, 4 and 8 tasks: 0.63×, 0.93×, 1.18×. The Amdahl fit gives an effective serial fraction of 1.0, because a barrier after every column dominates the run time.*

![Tile sweep](docs/figures/hw3/ch2_tile_size_sweep.svg)
*Figure 3.2 (Chapter 2, `In [14]`). Tiled factorization time (s) vs tile size at N = 1024. Best at 128 (0.0090 s); tile 8 creates 357,632 tasks (0.525 s), tile 512 leaves too little parallel work (0.0366 s).*

![Refinement](docs/figures/hw3/ch3_precision_and_refinement.svg)
*Figure 3.3 (Chapter 3, `In [19]`). Backward error (log scale) per step of mixed-precision iterative refinement at N = 1024: 3.0 × 10⁻⁷ after the Float32 solve, down to Float64 level (about 10⁻¹⁵) after two Float64 corrections. The recorded final value after 4 steps is 8.4 × 10⁻¹⁶.*

**Benchmark (Chapter 6, `In [27]`, the 56 rows of `bench_team1063.csv`). Time in seconds, GFLOP/s in brackets, fastest per size in bold. The naive solver was only timed up to N = 1024.**

**Float64**

| Implementation | N = 256 | N = 512 | N = 1024 | N = 2048 | N = 4096 |
|---|---:|---:|---:|---:|---:|
| Naive loops (provided) | 0.003289 (1.7) | 0.03493 (1.3) | 0.6353 (0.6) | – | – |
| Threaded column update | 0.004122 (1.4) | 0.01325 (3.4) | 0.09048 (4.0) | 0.2925 (9.8) | 1.464 (15.6) |
| Left-looking loops | 0.0005117 (11.0) | 0.004379 (10.2) | 0.05382 (6.7) | 0.4317 (6.6) | 3.454 (6.6) |
| Tiled loops | 0.0006662 (8.4) | 0.002242 (20.0) | 0.01104 (32.5) | 0.05462 (52.5) | 0.3397 (67.4) |
| Tiled + BLAS kernels | 0.0003217 (17.5) | 0.001311 (34.2) | **0.004267 (84.0)** | 0.03005 (95.4) | **0.09902 (231.4)** |
| LAPACK (vendor) | **0.0003168 (17.8)** | **0.0009527 (47.1)** | 0.005428 (66.0) | **0.02141 (133.9)** | 0.1119 (204.8) |

Largest Float64 backward error in the table: 1.90 × 10⁻¹⁵.

**Float32**

| Implementation | N = 256 | N = 512 | N = 1024 | N = 2048 | N = 4096 |
|---|---:|---:|---:|---:|---:|
| Naive loops (provided) | 0.002939 (1.9) | 0.02862 (1.6) | 0.606 (0.6) | – | – |
| Threaded column update | 0.003556 (1.6) | 0.01091 (4.1) | 0.0467 (7.7) | 0.1654 (17.3) | 0.8757 (26.2) |
| Left-looking loops | 0.0003368 (16.7) | 0.002425 (18.5) | 0.03205 (11.2) | 0.2451 (11.7) | 1.565 (14.6) |
| Tiled loops | 0.0004833 (11.6) | 0.00196 (22.9) | 0.01104 (32.5) | 0.04793 (59.8) | 0.2037 (112.5) |
| Tiled + BLAS kernels | 0.000481 (11.7) | **0.0007679 (58.4)** | **0.00516 (69.5)** | 0.02104 (136.2) | 0.05502 (416.5) |
| LAPACK (vendor) | **0.0001464 (38.4)** | 0.0009844 (45.6) | 0.006555 (54.7) | **0.0127 (225.6)** | **0.0548 (418.2)** |

Largest Float32 backward error in the table: 4.07 × 10⁻⁷. Every row passes η ≤ 10·N·ε for its precision.

![Float64 time](docs/figures/hw3/ch6_benchmark_float64_time.svg)
*Figure 3.4 (Chapter 6, `In [28]`). Float64 factorization time vs N (log–log).*

![Float64 throughput](docs/figures/hw3/ch6_benchmark_float64_gflops.svg)
*Figure 3.5. Float64 throughput (GFLOP/s) vs N.*

![Float32 time](docs/figures/hw3/ch6_benchmark_float32_time.svg)
*Figure 3.6. Float32 factorization time vs N.*

![Float32 throughput](docs/figures/hw3/ch6_benchmark_float32_gflops.svg)
*Figure 3.7. Float32 throughput (GFLOP/s) vs N.*

![Roofline](docs/figures/hw3/ch7_roofline.svg)
*Figure 3.8 (Chapter 7, `In [32]`). Roofline: measured peak 354.9 GFLOP/s (theoretical 588.8), STREAM bandwidth 56.3 GB/s, ridge at 6.30 flop/byte. Our no-reuse traffic model overestimates memory traffic, which is why the threaded (334 %) and left-looking (141 %) points sit above their memory roof.*

Other recorded results (from `results_team1063.json`): baseline at N = 1024 0.650 s (0.55 GFLOP/s); left-looking 0.0427 s with 0 heap bytes; Float64/Float32 time ratio 1.95×; tiled + BLAS at 115 % of all-thread LAPACK throughput at N = 1024; recursive bonus 0.0333 s at N = 1024; all 37 checks passed.

---

## HW4 · CUDA kernels

Source: [HW4/3-ger/ger.cu](HW4/3-ger/ger.cu), [HW4/4-gemm/gemm.cu](HW4/4-gemm/gemm.cu). Changes against the starter: [GER diff](docs/evidence/hw4_ger_changes_vs_starter.diff), [GEMM diff](docs/evidence/hw4_gemm_changes_vs_starter.diff). Machine: NVIDIA GeForce RTX 3090 (compute capability 8.6), driver 570.207, CUDA 12.8.93 ([gpu_info.txt](HW4/gpu-results/gpu_info.txt), [cuda_version.txt](HW4/gpu-results/cuda_version.txt)). FP32, column-major, 100 timed repetitions after one warm-up.

| Log | Case | Custom µs | cuBLAS µs | Custom GFLOP/s | cuBLAS GFLOP/s | Custom error | cuBLAS error | cuBLAS ÷ custom | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [ger_default.txt](HW4/gpu-results/ger_default.txt) | GER 4000 × 2000 | 80.735 | 76.994 | 198.179 | 207.808 | 4.440474e-08 | 4.440474e-08 | 0.954× | TEST PASS |
| [ger_1x1.txt](HW4/gpu-results/ger_1x1.txt) | GER 1 × 1 (10 repeats) | 3.066 | 2.970 | 0.001 | 0.001 | 0 | 0 | 0.969× | TEST PASS |
| [ger_65x17.txt](HW4/gpu-results/ger_65x17.txt) | GER 65 × 17 (20 repeats) | 2.707 | 2.765 | 0.816 | 0.799 | 4.177164e-08 | 4.177164e-08 | 1.021× | TEST PASS |
| [gemm_default.txt](HW4/gpu-results/gemm_default.txt) | GEMM 16 × 16, batch 1000 | 9.841 | 12.503 | 832.466 | 655.201 | 2.438560e-08 | 3.199161e-08 | 1.271× | TEST PASS |
| [gemm_n1.txt](HW4/gpu-results/gemm_n1.txt) | GEMM 1 × 1, batch 4 | 2.550 | 4.988 | 0.003 | 0.002 | 0 | 0 | 1.956× | TEST PASS |
| [gemm_n17.txt](HW4/gpu-results/gemm_n17.txt) | GEMM 17 × 17, batch 8 | 3.226 | 8.315 | 24.370 | 9.454 | 1.732291e-08 | 1.732291e-08 | 2.578× | TEST PASS |
| [gemm_n32.txt](HW4/gpu-results/gemm_n32.txt) | GEMM 32 × 32, batch 8 | 4.668 | 8.878 | 112.319 | 59.054 | 1.093574e-08 | 1.093574e-08 | 1.902× | TEST PASS |

GER error is the relative Frobenius norm of the whole matrix; GEMM error is the largest relative forward error over the batch. The pass tolerance is 10⁻⁶. The boundary cases test correctness at awkward sizes. At a few microseconds their timings mostly measure launch overhead, so we draw performance conclusions only from the two default workloads.
