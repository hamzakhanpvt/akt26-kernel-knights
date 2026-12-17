# HW3 · The Cholesky Speed Run (Session 3)

**Notebook:** [AKT26_HW3_Kernel_Knights_Team1063.ipynb](AKT26_HW3_Kernel_Knights_Team1063.ipynb) (Julia), 37 of 37 code cells executed in order.
**Exports from the same run:** [results_team1063.json](results_team1063.json) (all recorded results, written answers and check outcomes) and [bench_team1063.csv](bench_team1063.csv) (the 56 benchmark rows).

**Goal.** The organizers supplied a correct but slow three-nested-loop Cholesky solver for a symmetric positive definite system K α = y. The task was to make it fast on a multicore CPU without losing accuracy: every result must pass the backward-error test η ≤ 10·N·ε.

## What we implemented (the 19 `TODO` cells; see the [cell map](../docs/notebook-cell-map.md#hw3))

| Chapter | Our implementation | Main result (N = 1024 unless stated) |
|---|---|---|
| 1 · Threads | Right-looking Cholesky with the trailing update split across `Threads.@spawn` tasks; Amdahl fit; dependency analysis | Best speed-up only 1.18× at 8 tasks: a barrier after every column dominates |
| 2 · Tiles | Tiled algorithm with one task per tile operation (`tile_potrf!`, `tile_trsm!`, `tile_update!`); tile-size sweep 8 to 512 | Best tile 128: 0.0090 s (112 tasks) vs 0.525 s at tile 8 (357,632 tasks) |
| 3 · Precision | Generic Float32/Float64 code and mixed-precision iterative refinement (factor in Float32, correct in Float64) | Refinement reached η = 8.4 × 10⁻¹⁶ in 4 steps (from 3.0 × 10⁻⁷) |
| 4 · Data movement | Left-looking loop order with contiguous, SIMD-friendly access and no allocations | 0.0427 s vs 0.628 s for the baseline (14.7×), 0 heap bytes |
| 5 · BLAS/LAPACK | Tiled algorithm calling BLAS kernels, with BLAS set to one thread inside tasks to avoid oversubscription | Tiled + BLAS 0.0044 s, 115 % of all-thread LAPACK throughput |
| 6 · Benchmark | 6 implementations × 5 sizes × 2 precisions, each validated, with scaling exponents | Table below |
| 7 · Roofline | Measured peak (354.9 GFLOP/s) and STREAM bandwidth (56.3 GB/s); arithmetic intensity per method; roofline chart | Ridge at 6.30 flop/byte |
| 8 · Report card | Written answers and a deployment recommendation | Float64 Tiled + BLAS for the hourly N ≈ 4000 workload |
| Bonus | Recursive Cholesky (split, factor, panel solve, Schur update, recurse; cutoff 64) | Correct on ragged orders (η = 2.2 × 10⁻¹⁶); slower than tiled (0.033 s vs 0.009 s) |

We also wrote a small SVG chart helper in Julia's standard library (`In [10]`), because Plots.jl was not installed in the run environment.

## Benchmark highlights (Float64, 8 threads)

| N = 4096 | Time (s) | GFLOP/s | Backward error |
|---|---:|---:|---:|
| Tiled loops (ours) | 0.3397 | 67.4 | 1.90 × 10⁻¹⁵ |
| **Tiled + BLAS (ours)** | **0.0990** | **231.4** | 1.60 × 10⁻¹⁵ |
| LAPACK (vendor) | 0.1119 | 204.8 | 1.72 × 10⁻¹⁵ |

The winner depends on size and precision. LAPACK was fastest in Float64 at N = 256, 512 and 2048, and our Tiled + BLAS at N = 1024 and 4096. In Float32 at N = 4096 the two were essentially tied (418.2 vs 416.5 GFLOP/s). The full 56-row table is in [RESULTS.md](../RESULTS.md#hw3--cholesky-speed-run).

**Roofline caveat.** Some achieved-to-roof ratios exceed 100 % (threads 334 %, left-looking 141 %). Our traffic model assumes no cache reuse, so it overcounts memory traffic for these loops. This is a limitation of the simple model, not a measurement error.

## How this notebook was run

Julia 1.11.7 on an Intel Xeon Platinum 8573C cloud machine, with 8 Julia threads, 8 OpenBLAS threads, full mode (`QUICK = false`) and the export timestamp 2026-12-09 22:55:54. The machine was the computing environment of the AI assistant we worked with, not our own hardware. Its hosted Jupyter kernel could not start (a ZeroMQ restriction), so a fresh Julia process ran the cells in notebook order and the outputs were captured into this notebook. All 37 self-checks passed (42/42 on the automatic preview; the instructor's final grade is not known to us). The JSON and CSV exports come from the same run and agree row for row (`python scripts/verify_results.py`).

How to rerun on your own machine: [REPRODUCE.md](../REPRODUCE.md#hw3--cholesky-speed-run-julia).
