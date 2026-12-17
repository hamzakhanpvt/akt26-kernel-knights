# HW4 · CUDA: From Zero to Hero (Session 4)

| Folder | Assignment | Compared with |
|---|---|---|
| [`3-ger`](3-ger/ger.cu) | Rank-1 update of a column-major matrix, `A ← A + α·x·yᵀ` | `cublasSger` |
| [`4-gemm`](4-gemm/gemm.cu) | Batched multiplication `C[b] = A[b]·B[b]` of contiguous column-major square matrices of order 1 to 32 | `cublasSgemmStridedBatched` |

Both programs come from the instructor's starter repository, [abdelfattah83/akt26_gpu_dev](https://github.com/abdelfattah83/akt26_gpu_dev) at commit [`7110cb1`](https://github.com/abdelfattah83/akt26_gpu_dev/tree/7110cb16d012b71682df318653710c4d67de7e6f). The starter supplied the program structure, CPU reference, timing printout and makefiles (which we did not change). Each program checks both the custom kernel and cuBLAS against the CPU reference and times 100 repetitions with CUDA events after a warm-up. Allocation and host–device copies are outside the timed region.

## What we wrote

The exact line-by-line changes against the starter are in [`docs/evidence/hw4_ger_changes_vs_starter.diff`](../docs/evidence/hw4_ger_changes_vs_starter.diff) and [`docs/evidence/hw4_gemm_changes_vs_starter.diff`](../docs/evidence/hw4_gemm_changes_vs_starter.diff). GitHub shows them with colour highlighting.

**GER kernel (`ger_kernel`).** Each thread owns one row. It computes `α·x[row]` once and walks across the columns, so the 32 threads of a warp update 32 consecutive elements of the same column, giving coalesced access in column-major storage. Blocks are 32 × 8. The grid's y-dimension is capped at 65,535 and the kernel strides over the remaining columns, so any matrix width works. Indices use `size_t` to avoid overflow on large matrices.

**Batched GEMM kernel (`batch_gemm_kernel`).** One thread block per matrix pair. The block (32 × 8 threads) first copies A and B into shared memory with coalesced reads, synchronizes once, and then each thread computes its output elements with `fmaf` from shared memory. Orders 1 to 32 are handled with bounds checks, including sizes that are not multiples of the block shape (17).

**Host code we completed for GEMM:** device allocation and copies, CUDA-event timing, kernel launch configuration, the `cublasSgemmStridedBatched` call (leading dimension n, stride n²), copying results back, and cleanup.

**Robustness changes in both programs:** every CUDA and cuBLAS call is checked (`CHECK(...)`), and a failure stops the program with a message. `TEST PASS` now requires **both** the custom and the cuBLAS result to meet the tolerance, and the program exits with an error code otherwise. The error-norm helpers guard against a zero reference norm and non-finite values.

## Measured results (NVIDIA GeForce RTX 3090, compute capability 8.6, driver 570.207, CUDA 12.8.93)

Raw logs: [`gpu-results/`](gpu-results). All seven runs printed `TEST PASS`.

| Default workload, FP32, 100 repeats | Custom (µs) | cuBLAS (µs) | Custom GFLOP/s | cuBLAS GFLOP/s | cuBLAS time ÷ custom time |
|---|---:|---:|---:|---:|---:|
| GER, 4000 × 2000, α = 1.5 | 80.735 | 76.994 | 198.179 | 207.808 | 0.954× |
| GEMM, 1000 pairs of 16 × 16 | 9.841 | 12.503 | 832.466 | 655.201 | **1.271×** |

cuBLAS was about 5 % faster on the large rank-1 update, which is memory-bound, so there is little room to beat it. Our shared-memory kernel was 27 % faster on the batch of small matrices. Error norms were 4.44 × 10⁻⁸ for both GER versions; GEMM's maximum per-matrix forward error was 2.44 × 10⁻⁸ (custom) and 3.20 × 10⁻⁸ (cuBLAS). The five boundary cases (GER 1 × 1 and 65 × 17; GEMM orders 1, 17 and 32) are listed in [RESULTS.md](../RESULTS.md#hw4--cuda-kernels). They take only a few microseconds, so their timings mostly reflect launch overhead rather than kernel quality.

## Build and run

```bash
cd HW4
bash run_tests.sh           # detects the GPU architecture, builds, runs the 7 cases, writes HW4/rerun/
# or, on a Slurm cluster:
sbatch hw4_rerun.sbatch
```

The script never overwrites `gpu-results/`. Full instructions, including an interactive Slurm session and Google Colab, are in [REPRODUCE.md](../REPRODUCE.md#hw4--cuda-kernels-gpu). Performance depends on the GPU, driver, load and input sizes, so new timings will differ from ours. Correctness (`TEST PASS`) should not.
