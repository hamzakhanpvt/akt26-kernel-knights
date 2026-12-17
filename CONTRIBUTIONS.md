# Contributions

**[Hamza Raza Khan](https://github.com/hamzakhanpvt) and [Hunain Kaisar](https://github.com/Altair098)** worked together as Kernel Knights, Team 1063, on HW1–HW4.

## Team

We credit the four assignments jointly. We kept a shared set of notebooks, source files and results. The table links each part of our work to the evidence a reviewer can inspect.

| Shared work by Hamza and Hunain | Decision or comparison | Evidence |
|---|---|---|
| HW1 · Data quality | We corrected the station clock before removing duplicates, then compared both models on the same 97,979 observations. | [Audit and impact plots](RESULTS.md#hw1--data-cleaning) |
| HW2 · Model evaluation | We compared models on the same chronological folds and weighted a missed unhealthy hour five times as heavily as a false alarm. | [Model scores and alert evaluation](RESULTS.md#hw2--ai-methods) |
| HW3 · Numerical performance | We compared loop, tiled and vendor implementations across matrix sizes and precisions, checking backward error alongside runtime. | [56 benchmark records](HW3/bench_team1063.csv) |
| HW4 · GPU implementation | We compared the rank-1 update and batched matrix multiplication against CPU and cuBLAS references. | [Kernel changes](docs/evidence/) and [seven test logs](HW4/gpu-results/) |

Hamza also coordinated the submission and prepared the repository. He obtained the Slurm allocation, compiled both CUDA programs for the RTX 3090, ran the two default cases and five boundary tests, and collected the [GPU information](HW4/gpu-results/gpu_info.txt) and logs.

The original records track work by assignment and team. The [cell map](docs/notebook-cell-map.md) identifies the instructor material and the cells completed for our submission.

## What we did, per homework

Each record gives the problem, what we changed, where to see it, how it was validated, and the outcome.

### HW1 · Data cleaning ([cell map](docs/notebook-cell-map.md#hw1))

| Problem | What we did | Where | How it was validated | Outcome |
|---|---|---|---|---|
| Team-specific corrupted merge of 12 station files | Six-dimension audit with an issue log | `In [16]`–`In [17]` | Counts per issue; unit check by station-year; clock check from serial hours ([Fig. 1.1](RESULTS.md#hw1--data-cleaning)) | 10 documented issues with counts |
| Duplicates mixed with clock-shifted hours | `clean_basic()`: rebuild time from serial numbers **before** deduplicating; units, sentinels, flat lines, particle order | `In [18]` | Assertions: 12 stations, no duplicate station-hours, all hours inside the training window | 315,648 unique station-hours |
| Choosing an imputer | Masked-value study, 4 methods × 2 pollutants × 2 gap lengths, fitted before the masking window | `In [19]` | RMSE on values hidden on purpose | Carry-forward ≤ 2 h for short gaps; fold-fitted median for long gaps; targets never imputed |
| Fault or real event? | Compared a flat-line fault with a network-wide smog day | `In [20]` | Time plots; ≥ 9 stations agreeing | Faults flagged, episodes kept |
| Leakage in evaluation | Chronological folds grouped by timestamp, all preprocessing inside the pipeline | `In [21]` | Assert that every fold trains strictly before it validates | CV 41.51 ± 8.82 µg/m³ |
| Does cleaning help? | Same model trained on the naive and cleaned data, scored on identical final-year rows | `In [22]` | Same 97,979 rows for both | RMSE 37.275 → 36.987 |
| Bonus: speed | Per-station cleaning in parallel with joblib | `In [23]` | Parallel output asserted equal to serial output | 1.26× at 2 workers |
| Hand-off to HW2 | Export that preserves the label flags HW2 already used | `In [24]` | Organizers' submission check (`In [25]`) passed; label-flag difference printed (21,642) | `beijing_clean_team1063.csv.gz` |

### HW2 · AI methods ([cell map](docs/notebook-cell-map.md#hw2))

| Problem | What we did | Where | How it was validated | Outcome |
|---|---|---|---|---|
| Missing Week 1 input file at the start of Week 2 | Rebuilt the Week 1 export from UCI data with the organizers' team-seeded merge and our repairs | `In [2]` | Assertions on the clock repair and duplicates; row and label counts | 315,648 hours, 307,917 labels |
| Which regressor? | Leaderboard of 6 models (Extra Trees and Elastic Net added beyond the lecture's zoo) on the same 5 folds | `In [14]` | Mean ± SD over folds, wall time | Extra Trees best |
| Is tuning worth it? | Grid search on the top two | `In [15]` | Gain compared with fold SD | Gain 0.16 ≪ SD 9.11, reported honestly |
| Alert threshold | 3 classifiers; threshold minimizing 5·FN + FP on one window, checked on another | `In [16]` | Held-out half of the validation year | Threshold 0.120 |
| Regimes | PCA + k-means (k by two criteria) + DBSCAN; regime as a feature without leakage | `In [17]` | Silhouette and Davies–Bouldin; fold-fitted pipeline | Small gain (0.17), not used |
| Neural nets and forecast | NumPy network with hand-written back-propagation; MLP learning curve; lag-feature forecast | `In [18]` | Loss curve; same origins and folds as persistence | Forecast −12.1 % vs persistence |
| Final answer | Fit once, score once on the test year; model card | `In [19]`–`In [20]` | Test year untouched until this cell | RMSE 37.80; recall 95.3 % |
| Bonus: speed | Same search with 1, 2, 4 workers | `In [21]` | Same best score for every worker count | 3.20× at 4 workers |

### HW3 · Cholesky speed run ([cell map](docs/notebook-cell-map.md#hw3))

The 19 `TODO` cells are ours: `cholesky_threads!` (Ch. 1), `cholesky_tiled!` with `tile_potrf!`/`tile_trsm!`/`tile_update!` (Ch. 2), generic-precision code and mixed-precision refinement (Ch. 3), `cholesky_left!` (Ch. 4), `cholesky_tiled_blas!` and `cholesky_lapack!` (Ch. 5), the benchmark sweep and plots (Ch. 6), roofline measurements (Ch. 7), the written answers and report card (Ch. 8), `cholesky_recursive!` (bonus), and an SVG chart helper. Every implementation was validated by the organizers' `CHECK` cells (37/37 passed) and by the backward-error test on every benchmark row. Results: [HW3/README.md](HW3/README.md).

### HW4 · CUDA ([diffs against the starter](docs/evidence/))

| Problem | What we did | Where | How it was validated | Outcome |
|---|---|---|---|---|
| Empty `ger_kernel` and launch configuration | Row-per-thread kernel with coalesced column access, 32 × 8 blocks, grid striding | [`ger.cu`](HW4/3-ger/ger.cu) | CPU reference + `cublasSger`, error ≤ 10⁻⁶ | 80.7 µs vs cuBLAS 77.0 µs |
| Empty `batch_gemm_kernel` and host code | Block per matrix pair, shared-memory tiles, FMA; allocations, copies, timing, `cublasSgemmStridedBatched` | [`gemm.cu`](HW4/4-gemm/gemm.cu) | CPU reference + cuBLAS, orders 1, 16, 17, 32 | 9.84 µs vs cuBLAS 12.50 µs |
| Silent CUDA failures | `CHECK()` on every call; `TEST PASS` requires both results; non-zero exit on failure | both files | Seven runs on the RTX 3090 | 7/7 `TEST PASS` |
| Running on the cluster | Slurm interactive GPU session, build for `sm_86`, logs saved | [`gpu-results/`](HW4/gpu-results/) | `gpu_info.txt`, `cuda_version.txt` | Logs as submitted |

## What was supplied by others

- **HW1 and HW2 notebooks:** structure, Part A guided demos, task statements and the team-seeded corruption generator by Dr. Rafik Borji. Part B code cells are ours.
- **HW3 notebook:** setup, baseline solver (P1–P5), helpers, roofline model, export cell and all `CHECK` cells by Dr. Hatem Ltaief. `TODO` cells are ours.
- **HW4:** program structure, CPU reference, output format and makefiles from Dr. Ahmad Abdelfattah's [starter repository](https://github.com/abdelfattah83/akt26_gpu_dev/tree/7110cb16d012b71682df318653710c4d67de7e6f). Our changes are the diffs in [`docs/evidence/`](docs/evidence/).
- **Data:** UCI Beijing Multi-Site Air Quality (Song Chen, CC BY 4.0).

The [notebook cell map](docs/notebook-cell-map.md) lists the origin of every code cell.

## AI assistance

We used AI assistants, and want to be exact about how:

- **Assignment preparation (ChatGPT).** We used ChatGPT to draft notebook code, CUDA kernels, interpretations and the original report. We guided the work and reviewed the outputs. The archived runs and report were prepared in December 2026 after the hackathon.
- **Where things ran.** HW1, HW2 and HW3 were executed in the AI assistant's cloud computing environment (for HW3: an Intel Xeon Platinum 8573C machine; see [HW3/README.md](HW3/README.md#how-this-notebook-was-run)). HW4 was compiled and run by Hamza on the university's GPU cluster, and its logs come directly from that terminal session.
- **This repository (Claude).** The README, RESULTS, REPRODUCE and CONTRIBUTIONS pages, the scripts in `scripts/`, and `HW4/run_tests.sh` / `hw4_rerun.sbatch` were prepared with an AI assistant after the hackathon, to document and verify the work. The archived notebooks, data export, benchmark exports and GPU logs were **not** changed (see `SHA256SUMS`).

## Scope

Session 5 (quantum computing and the AutoHPC teaser) and Session 6 (demo day for selected teams) are not part of this repository: the AutoHPC task was for selected teams, which did not include ours, and we did not submit work for the quantum exercise.
