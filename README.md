# Kernel Knights · Team 1063 · Al-Khawarizmi Tour 2026 Hackathon (HPC & AI)

**[Hamza Raza Khan](https://github.com/hamzakhanpvt) and [Hunain Kaisar](https://github.com/Altair098)**  
[Team contributions and evidence](CONTRIBUTIONS.md) · [Results and figures](RESULTS.md) · [Reproduction manual](REPRODUCE.md)

We worked together as Kernel Knights on the four challenges of the Al-Khawarizmi Tour 2026 online hackathon. We used Beijing air-quality data to investigate how cleaning affects predictions, then benchmarked matrix computations on CPUs and an NVIDIA GPU.

| | Challenge | Our implementation | Headline result | Evidence |
|---|---|---|---|---|
| [HW1](HW1/) | Air-quality data cleaning (Python) | Audit and repair of a corrupted 12-station merge; imputation study; leak-free time-series CV | Cleaning cut final-year RMSE from 37.275 to **36.987 µg/m³** on the same 97,979 hours | [notebook](HW1/L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb) · [figures](RESULTS.md#hw1--data-cleaning) |
| [HW2](HW2/) | AI methods (Python) | Six models, tuning, alerts, clustering, NumPy neural network, forecasting and parallel search | Test year: RMSE **37.80 µg/m³** and alert recall **95.3%**. In chronological validation, the 24-hour forecast reduced RMSE by **12.1%** against persistence. | [notebook](HW2/L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb) · [figures](RESULTS.md#hw2--ai-methods) |
| [HW3](HW3/) | Cholesky speed run (Julia) | Threaded, tiled, left-looking, mixed-precision, BLAS-tiled and recursive solvers; roofline | **231.4 GFLOP/s** at N = 4096 (Float64), faster than LAPACK there; all 37 checks passed | [notebook](HW3/AKT26_HW3_Kernel_Knights_Team1063.ipynb) · [56-row benchmark](HW3/bench_team1063.csv) |
| [HW4](HW4/) | CUDA from zero to hero (C++/CUDA) | Coalesced GER kernel and shared-memory batched GEMM kernel, checked against cuBLAS | Batched GEMM **1.27×** faster than cuBLAS on an RTX 3090; 7/7 tests passed | [code](HW4/) · [GPU logs](HW4/gpu-results/) · [diff vs starter](docs/evidence/) |

**Verify the archived results** with Python 3.9 or newer. This check uses only the standard library.

```
python scripts/verify_results.py
```

The verifier compares archived files against the submission checksums, checks the saved execution counts and error outputs, and looks up the reported metrics. The expected result is `69 of 69 checks passed`. To repeat the experiments, follow the manual below.

**Rerun the experiments:** [REPRODUCE.md](REPRODUCE.md) is the step-by-step manual for Windows PowerShell and Linux. It covers the Python environment, data download, the Julia kernel, and the GPU run on a Slurm cluster, a local GPU or Google Colab, with the expected output of each step. After a rerun, `scripts/check_rerun.py` compares your results with ours line by line and marks each one `MATCH`, `DIFFERENT` or `FAIL`.

---

## HW1 · The Air-Quality Data Challenge

The organizers' generator gave each team its own corrupted merge of the UCI Beijing Multi-Site Air Quality data. The task was to find the problems and prove that fixing them helps a "virtual PM2.5 sensor" that estimates PM2.5 from gases, weather, time and station (PM10 excluded).

- **Audit (6 dimensions):** 317,970 rows; 2,322 duplicate uploads; 710 conflicting duplicate groups; 36 spellings of 12 station names; Wanshouxigong CO about 1000× too small in 2014; Dongsi's clock 8 h off in 2015, detected from the hourly serial numbers.
- **Repairs:** one reusable `clean_basic()` that fixes the clock *before* deduplicating, restores units, removes sentinels, and flags flat lines and impossible PM2.5 > PM10 records, while **keeping** real smog episodes that neighbouring stations confirm.
- **Imputation study:** hid known NO2/O3 values; chose a 2-hour carry-forward for short gaps and a fold-fitted median for long gaps. Targets are never imputed.
- **Result** on the same 97,979 untouched final-year hours: RMSE 37.275 → **36.987**, MAE 22.334 → 22.233, R² 0.795 → 0.798.

![HW1 final-year comparison](docs/figures/hw1/task6_final_year_naive_vs_cleaned.png)

Details and caveats (including the two sets of label flags shared with HW2): [HW1/README.md](HW1/README.md).

## HW2 · AI Methods Shoot-out

One model for the agency: a virtual sensor plus an unhealthy-air alert (PM2.5 > 75 µg/m³). Five chronological folds with a 24-hour gap, all preprocessing inside pipelines, and the 2016–17 test year used once.

- **Leaderboard and tuning:** Extra Trees best (CV RMSE 42.64 ± 9.11 after tuning; the tuning gain was smaller than the fold spread).
- **Alert:** histogram boosting with a cost-based threshold (a missed unhealthy hour costs 5 false alarms) of 0.120.
- **Also built:** k-means/DBSCAN pollution regimes, a one-hidden-layer network written from scratch in NumPy, a 24-hour forecast (76.11 vs 86.59 µg/m³ for persistence), and a parallel search reaching 3.20× on 4 workers.
- **Test year (102,753 hours):** RMSE **37.80**, MAE 22.80, R² 0.791; alert precision 70.5 %, recall **95.3 %**. Weakest in winter and at very high concentrations (−59.3 µg/m³ bias above 242 µg/m³), as stated in the model card.

![HW2 test-year evaluation](docs/figures/hw2/task6_test_year_evaluation.png)

Details: [HW2/README.md](HW2/README.md).

## HW3 · The Cholesky Speed Run (Julia)

Starting from the supplied triple-loop Cholesky solver, we wrote the 19 `TODO` cells: a threaded right-looking version with an Amdahl analysis, a tiled task-parallel version with a tile-size sweep, Float32/Float64 and mixed-precision iterative refinement, a left-looking version with zero allocations, a tiled version on BLAS kernels, a 56-run benchmark, a roofline analysis, and a recursive solver (bonus). Every result passes the backward-error test.

| Float64, N = 4096 | Time (s) | GFLOP/s | Backward error |
|---|---:|---:|---:|
| Tiled loops | 0.3397 | 67.4 | 1.90 × 10⁻¹⁵ |
| **Tiled + BLAS (ours)** | **0.0990** | **231.4** | 1.60 × 10⁻¹⁵ |
| LAPACK | 0.1119 | 204.8 | 1.72 × 10⁻¹⁵ |

The winner changes with size and precision (LAPACK leads at N = 2048). See [HW3/README.md](HW3/README.md) and the [full benchmark tables](RESULTS.md#hw3--cholesky-speed-run).

## HW4 · CUDA: From Zero to Hero

We completed two kernels in the instructor's starter code and ran them on an NVIDIA RTX 3090 (CUDA 12.8) through a Slurm cluster:

- **GER** (`A ← A + α·x·yᵀ`): one thread per row walking the columns, so warps make coalesced column-major accesses; grid striding for any width.
- **Batched GEMM** (orders 1–32): one block per matrix pair, A and B staged in shared memory, FMA accumulation.
- Every CUDA/cuBLAS call is error-checked, and `TEST PASS` requires both our result and cuBLAS's to match the CPU reference.

| Default workload (100 repeats) | Ours (µs) | cuBLAS (µs) | cuBLAS ÷ ours |
|---|---:|---:|---:|
| GER 4000 × 2000 | 80.735 | 76.994 | 0.954× |
| GEMM 16 × 16, batch 1000 | **9.841** | 12.503 | **1.271×** |

The exact changes against the starter repository are in [`docs/evidence/`](docs/evidence/). See [HW4/README.md](HW4/README.md).

---

## Repository layout

```
├── README.md            this overview
├── RESULTS.md           all results, tables and figures, with captions and sources
├── REPRODUCE.md         instruction manual (inspect → verify → reproduce)
├── CONTRIBUTIONS.md     who did what, what was supplied, AI assistance
├── requirements.txt     Python environment for HW1–HW2
├── SHA256SUMS           hashes of the archived files from our original submission
├── HW1/                 notebook (executed)
├── HW2/                 notebook (executed) + Week 1 input data
├── HW3/                 notebook (executed) + JSON/CSV exports from the same run
├── HW4/                 CUDA sources, makefiles, original GPU logs, rerun scripts
├── docs/
│   ├── figures/         plots copied byte for byte from the notebook outputs
│   ├── evidence/        our CUDA changes as diffs against the starter code
│   └── notebook-cell-map.md   which notebook cells were supplied and which we wrote
└── scripts/             verify_results.py, extract_figures.py, notebook_cell_map.py,
                         prepare_rerun.py, compare_export.py, check_rerun.py
```

The notebooks, data export, benchmark exports and GPU logs are exactly as submitted (checked by `SHA256SUMS`). Everything else was added to explain and verify them.

## Credits, data and rights

- **Hackathon material.** The notebooks are based on the organizers' assignment notebooks (HW1–HW2: Dr. Rafik Borji; HW3: Dr. Hatem Ltaief), which carry their copyright notices. The CUDA starter code is from Dr. Ahmad Abdelfattah's [akt26_gpu_dev](https://github.com/abdelfattah83/akt26_gpu_dev). The [cell map](docs/notebook-cell-map.md) and the [CUDA diffs](docs/evidence/) separate their code from ours. Lecture slides and notes are not redistributed here.
- **Data.** Song Chen (2017), *Beijing Multi-Site Air Quality*, UCI Machine Learning Repository, [doi:10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `HW2/beijing_clean_team1063.csv.gz` is our derived version of the 2013–2016 training years. It was corrupted by the organizers' team-seeded generator and then repaired by us as described in HW1, with corrupted PM2.5 labels set to missing and short predictor gaps filled (flagged in `*__week1_filled` columns).
- **AI assistance.** We used AI assistants while doing this work; the details are in [CONTRIBUTIONS.md](CONTRIBUTIONS.md#ai-assistance).
- **License.** No license is granted for the organizers' material. Our own additions may be reused for teaching and study with attribution.
