#!/usr/bin/env bash
# Rebuild both CUDA programs and repeat our seven recorded test cases.
#
# Run on a Linux machine (or a Slurm GPU node) with an NVIDIA GPU, the CUDA Toolkit
# (nvcc and cuBLAS) and make:
#     cd HW4
#     bash run_tests.sh
#
# New logs go to HW4/rerun/. The original measurements in HW4/gpu-results/ are never touched.
# Optional: SM=86 bash run_tests.sh   (force a GPU architecture instead of detecting it)
set -euo pipefail

cd "$(dirname "$0")"
OUT=rerun
mkdir -p "$OUT"

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: run this on a GPU node" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc not found: load CUDA first (for example: module load cuda)" >&2; exit 1; }

nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader | tee "$OUT/gpu_info.txt"
nvcc --version | tee "$OUT/cuda_version.txt"

# Compute capability 8.6 -> 86. Our original run used 86 (RTX 3090).
SM="${SM:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.[:space:]')}"
echo "Building for sm_${SM}"
make -C 3-ger clean >/dev/null
make -C 4-gemm clean >/dev/null
make -C 3-ger sm="$SM"
make -C 4-gemm sm="$SM"

passes=0
run() {
    local log="$OUT/$1"
    shift
    echo "== $* -> $log"
    # pipefail catches errors from the executable and tee, including cleanup errors.
    if ! "$@" 2>&1 | tee "$log"; then
        echo "!! $* exited with an error (see $log)" >&2
    elif grep -qx 'TEST PASS' "$log" && ! grep -q '^TEST FAIL' "$log"; then
        passes=$((passes + 1))
    else
        echo "!! $* did not produce a clean pass (see $log)" >&2
    fi
}

run ger_default.txt  ./3-ger/ger
run gemm_default.txt ./4-gemm/gemm
run ger_1x1.txt      ./3-ger/ger 1 1 10
run ger_65x17.txt    ./3-ger/ger 65 17 20
run gemm_n1.txt      ./4-gemm/gemm 1 4
run gemm_n17.txt     ./4-gemm/gemm 17 8
run gemm_n32.txt     ./4-gemm/gemm 32 8

echo
# Count only the seven commands above, even if older logs remain in rerun/.
echo "$passes of 7 runs reported TEST PASS"
[ "$passes" -eq 7 ]
