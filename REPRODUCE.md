# Instruction manual: how to check and reproduce our results

This manual has three levels. Pick the one you need.

| Level | What it shows | Needs | Time |
|---|---|---|---|
| **1. Inspect** | Read the executed notebooks, figures and logs on GitHub | A browser | – |
| **2. Verify** | Confirm the archived files are unchanged and that the reported numbers are what the runs printed | Any Python 3.9+ | ~5 s |
| **3. Reproduce** | Rerun the experiments yourself | See the table below | 1–2 h in total |

| Assignment | Software | Hardware | Typical run time | Internet |
|---|---|---|---|---|
| HW1 · data cleaning | Python 3.12 + `requirements.txt` | Any CPU, 8 GB RAM | 5–15 min | UCI download (≈ 8 MB) |
| HW2 · AI methods | Python 3.12 + `requirements.txt` | 4+ cores recommended, 8 GB RAM | 20–60 min | UCI download (for the test year) |
| HW3 · Cholesky (Julia) | Julia 1.11 (≥ 1.9) + IJulia + Jupyter | 8 cores recommended | 10–40 min | Julia packages |
| HW4 · CUDA | CUDA Toolkit (`nvcc`, cuBLAS), `make` | NVIDIA GPU (Linux, Slurm or Colab) | < 2 min | – |

Contents: [Level 2](#level-2--verify-in-five-seconds) · [Full replication checklist](#full-replication-checklist) · [Before you start](#before-you-start-what-to-install) · [Get the code](#get-the-code) · [Python setup](#python-setup-hw1-and-hw2) · [Raw data](#raw-data-uci-beijing-multi-site-air-quality) · [Safe working copy](#make-a-safe-working-copy) · [HW1](#hw1--data-cleaning-python) · [HW2](#hw2--ai-methods-python) · [HW3](#hw3--cholesky-speed-run-julia) · [HW4](#hw4--cuda-kernels-gpu) · [Compare with ours](#compare-your-rerun-with-ours) · [Headless runs](#running-notebooks-without-the-browser) · [If a rerun differs](#if-a-rerun-differs) · [Fixed settings](#fixed-settings-and-seeds) · [Troubleshooting](#troubleshooting) · [Verification record](#verification-record)

---

## Level 2 · Verify in five seconds

From the repository root (no packages needed):

```powershell
python scripts/verify_results.py        # Windows: "py scripts/verify_results.py" also works
```

Expected last line: `69 of 69 checks passed.` The script checks:

- every archived notebook, export and log against `SHA256SUMS` (the hashes of our original submission),
- that each notebook ran top to bottom (`In [1]` … `In [n]` in order) with no error outputs,
- that the headline numbers in the README appear in the saved outputs,
- the HW2 input file (315,648 rows, 307,917 labels, 12 stations, no PM10, recorded hash),
- that the HW3 JSON and CSV agree on all 56 rows and all 37 checks passed,
- that all seven HW4 logs say `TEST PASS` with the timings in the README.

---

## Full replication checklist

Follow these in order. Each line links to the detailed section. You can stop after any homework; the four are independent.

| # | Step | Command (Windows PowerShell, from the repository root) | Done when you see |
|---:|---|---|---|
| 1 | [Install the tools](#before-you-start-what-to-install) you need | – | `py -3.12 --version` (and `julia --version` for HW3) |
| 2 | [Get the code](#get-the-code) | `git clone https://github.com/hamzakhanpvt/akt26-kernel-knights.git` | the folder `akt26-kernel-knights` |
| 3 | [Verify the archive](#level-2--verify-in-five-seconds) | `py scripts\verify_results.py` | `69 of 69 checks passed.` |
| 4 | [Create the Python environment](#python-setup-hw1-and-hw2) | `py -3.12 -m venv .venv` then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` | `1.8.0 2.3.3` |
| 5 | [Make a working copy](#make-a-safe-working-copy) | `.\.venv\Scripts\python.exe scripts\prepare_rerun.py --name myrun` | `Working copy ready: reruns/myrun` |
| 6 | [Run HW1](#hw1--data-cleaning-python) in Jupyter | `.\.venv\Scripts\python.exe -m jupyter lab` → Restart Kernel and Run All | `✓ ready to submit` in the last cell |
| 7 | [Run HW2](#hw2--ai-methods-python) in Jupyter | same Jupyter window | model card in `In [20]` |
| 8 | [Register the Julia kernel and run HW3](#hw3--cholesky-speed-run-julia) | `installkernel(...)` once, then Run All | 37 ✅ and `results_team1063.json` written |
| 9 | [Compare your reruns with ours](#compare-your-rerun-with-ours) | `.\.venv\Scripts\python.exe scripts\check_rerun.py reruns\myrun` | `Summary: 0 failed, 0 different` |
| 10 | [Run HW4 on a GPU](#hw4--cuda-kernels-gpu) (cluster, Linux PC or Colab) | `cd HW4` then `bash run_tests.sh` | `7 of 7 runs reported TEST PASS` |
| 11 | [Compare the HW4 logs](#compare-your-rerun-with-ours) | `python scripts/check_rerun.py --hw4 HW4/rerun` | every correctness line `MATCH` |

**Windows and Linux commands.** The commands in this manual are written for Windows PowerShell. On Linux or macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`, `py -3.12` with `python3.12`, `py` with `python3`, and `\` in paths with `/`. HW4 commands are always Bash (Linux), because CUDA runs there.

---

## Before you start: what to install

| Needed for | Software | How to install (Windows) | Check |
|---|---|---|---|
| Steps 3–9 | **Python 3.12** (64-bit) | `winget install --id Python.Python.3.12 -e`, or the installer from [python.org](https://www.python.org/downloads/) with **"Add python.exe to PATH"** ticked | `py -3.12 --version` → `Python 3.12.x` |
| Step 2 (optional) | **Git** | `winget install --id Git.Git -e` (or use **Code → Download ZIP** instead) | `git --version` |
| HW3 only | **Julia 1.11** via juliaup | `winget install --id Julialang.Juliaup -e`, then (new terminal) `juliaup add 1.11.7` and `juliaup default 1.11.7` | `julia --version` → `julia version 1.11.7` |
| HW4 only | NVIDIA GPU + CUDA Toolkit + `make` | Use a Linux GPU machine, a Slurm cluster, or Google Colab (all described in the HW4 section) | `nvidia-smi` and `nvcc --version` |

Open a **new** PowerShell window after each installation, so the new commands are found. Disk space: about 1.5 GB for the Python environment, 0.5 GB for Julia, and a few MB for data and results.

Python 3.13 and 3.14 can also install `requirements.txt` (we tested 3.14.6), but **3.12 is the version of the original runs**, so use it when you want to match our numbers exactly.

---

## Get the code

**With Git (PowerShell or any terminal):**

```powershell
git clone https://github.com/hamzakhanpvt/akt26-kernel-knights.git
cd akt26-kernel-knights
```

**Without Git:** on the repository page click **Code → Download ZIP**, extract it, and open a terminal in the extracted folder.

All commands below are run from the repository root unless a step says otherwise.

---

## Python setup (HW1 and HW2)

Use **Python 3.12** for the HW1 and HW2 environment. The archived notebooks record Python 3.12.16 and scikit-learn 1.8.0. The pinned SciPy 1.18.1 requires Python 3.12 or newer. The standalone archive check above only needs Python 3.9 or newer.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import sklearn, pandas; print(sklearn.__version__, pandas.__version__)"
```

Calling `.\.venv\Scripts\python.exe` directly avoids PowerShell's script-execution policy, so you do not need to "activate" the environment.

**Linux / macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Expected output of the last check: `1.8.0 2.3.3`.

---

## Raw data: UCI Beijing Multi-Site Air Quality

Both Python notebooks start from the original UCI dataset 501 (Song Chen, 2017, [doi:10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G), CC BY 4.0): 12 station files, 420,768 hourly rows, March 2013 to February 2017.

- **Automatic:** if a notebook does not find `beijing-uci.zip` in its own folder, it downloads the archive from `https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip`.
- **Manual (offline machines, or if the download fails):** open the [dataset page](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data), click **Download**, rename the file to `beijing-uci.zip`, and pass it to `prepare_rerun.py --uci` (below), or place it next to the HW1 and HW2 notebooks in your working copy. The notebooks also read the archive if it contains a nested ZIP.

The raw archive is not stored in this repository. It is git-ignored, so it cannot be committed by accident.

---

## Make a safe working copy

**Do not run the notebooks inside `HW1/`, `HW2/` or `HW3/`.** Running them there would overwrite our archived outputs and HW2's input file. Make a working copy instead (the `reruns/` folder is git-ignored):

```powershell
.\.venv\Scripts\python.exe scripts/prepare_rerun.py --name myrun
# with a manually downloaded archive:
.\.venv\Scripts\python.exe scripts/prepare_rerun.py --name myrun --uci C:\path\to\beijing-uci.zip
```

This creates `reruns/myrun/HW1`, `HW2` (with a copy of the archived HW2 input) and `HW3`. Add `--chain` if you want HW2 to use the export from your own HW1 rerun instead.

---

## HW1 · Data cleaning (Python)

1. Start Jupyter from the repository root with the project environment:
   ```powershell
   .\.venv\Scripts\python.exe -m jupyter lab
   ```
2. Open `reruns/myrun/HW1/L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb`. The kernel should be **Python 3 (ipykernel)** from `.venv`.
3. Check the first code cell: `TEAM_ID = 1063`, `TEAM_NAME = "KernelKnights"`. The seed is derived from these (`1000 + 1063 = 2063`), and it determines the team's corrupted merge. Do not change them.
4. **Kernel → Restart Kernel and Run All Cells**, then save.

**What to check (compare with the archived notebook or [RESULTS.md](RESULTS.md#hw1--data-cleaning)):**

Run time: 5–15 minutes. Cells finish one after another; a cell is still running while its `[*]` marker shows.

| Cell | Expected (as printed) |
|---|---|
| `In [1]` | `Team 1063 · KernelKnights · merge seed 2063 · scikit-learn 1.8.0` |
| `In [2]` | `Loaded 420,768 original records from UCI dataset 501.` |
| `In [4]` | `merged export: 317,970 rows` |
| `In [16]` | `710 duplicate groups`; in the issue table `Extra rows by station + serial` = `2322`; clock table: Dongsi, 2015, offset 8.0 h, 8803 rows |
| `In [18]` | stage table, row `After basic repair`: 315648 rows, 12 stations |
| `In [22]` | `Naive    37.275  22.334  0.795` and `Cleaned  36.987  22.233  0.798` |
| `In [24]` | `Wrote beijing_clean_team1063.csv.gz with 315,648 rows` and `differ on 21,642 station-hours` |
| `In [25]` | `… 97,979 common test rows · 315,648 exported rows` and `✓ ready to submit` |

Counts should match exactly. Model scores should match to the printed precision with scikit-learn 1.8.0; another version may change the last digits. Timings (the parallel bonus in `In [23]`) depend on your CPU. You do not need to compare these by eye: step 6 below does it.

5. **Check the export against the archived HW2 input:**
   ```powershell
   .\.venv\Scripts\python.exe scripts/compare_export.py reruns/myrun/HW1/beijing_clean_team1063.csv.gz
   ```
   Expected: `IDENTICAL: the rerun reproduced the archived HW2 input byte for byte.` If it reports differences, read [If a rerun differs](#if-a-rerun-differs).

6. **Compare every HW1 result with ours automatically:**
   ```powershell
   .\.venv\Scripts\python.exe scripts/check_rerun.py reruns/myrun
   ```
   Every HW1 line should say `MATCH`. HW2 and HW3 show `not run` until you have run them. See [Compare your rerun with ours](#compare-your-rerun-with-ours).

**Two sets of label flags.** Tasks 5–6 of HW1 use the label exclusions from our HW1 audit (286,871 usable labels). The export deliberately keeps the earlier exclusion flags already used for HW2 (307,917 labels), so that HW2 stays reproducible. The two differ on 21,642 station-hours, as printed in `In [24]`. This is intended and documented, not a bug.

---

## HW2 · AI methods (Python)

1. In Jupyter, open `reruns/myrun/HW2/L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb`.
   - The folder already contains `beijing_clean_team1063.csv.gz` (our archived input). Keep it compressed.
   - With `--chain`, copy the file produced by your HW1 rerun into this folder first.
   - If the input file is missing, the notebook rebuilds it from the UCI data with the same team-seeded procedure.
   - The notebook always needs the UCI archive (downloaded automatically or `beijing-uci.zip`) for the final test year.
2. Check `TEAM_ID = 1063` in the first code cell. `N_WORKERS` is set to at most 4 automatically.
3. **Restart Kernel and Run All Cells**, then save. Expect 20–60 minutes, most of it in the leaderboard, tuning and bonus cells.

**What to check:**

| Cell | Expected |
|---|---|
| `In [2]` | 315,648 cleaned station-hours · 307,917 labeled hours, 12 stations |
| `In [14]` | Extra trees first, RMSE 42.795 ± 9.517 |
| `In [15]` | Tuned extra trees 42.639 (max_features 0.8, min_samples_leaf 3) |
| `In [16]` | Histogram boosting chosen for alerts, threshold 0.120 (shown as 0.1195 in the table) |
| `In [19]` | Test year: 102,753 rows, RMSE 37.804, MAE 22.799, R² 0.791, precision 0.705, recall 0.953 |
| `In [20]` | Model card filled in |
| `In [21]` | Speed-up table for 1, 2, 4 workers with the same best RMSE (42.639) |

4. **Compare with ours:** `.\.venv\Scripts\python.exe scripts/check_rerun.py reruns/myrun`. Every HW2 line should say `MATCH`; the 4-worker search time is shown as `info` because it depends on your CPU.

Rule we followed: the test year is touched only in Task 6. If you change anything, change it before Task 6 and rerun the whole notebook, not just the last cells.

---

## HW3 · Cholesky speed run (Julia)

**1. Install Julia** (1.11.7 was used; 1.9 or later is required).
- Windows: `winget install --id Julialang.Juliaup -e`, then in a new terminal `juliaup add 1.11.7` and `juliaup default 1.11.7`.
- Linux/macOS: `curl -fsSL https://install.julialang.org | sh`, then the same `juliaup` commands.

**2. Register an 8-thread Jupyter kernel** (once). Start `julia` and run:

```julia
using Pkg
Pkg.add("IJulia")
using IJulia
installkernel("Julia (8 threads)", env=Dict("JULIA_NUM_THREADS"=>"8", "CHOL_QUICK"=>"0", "OPENBLAS_NUM_THREADS"=>"8"))
```

The first `Pkg.add` downloads packages and can take a few minutes. `installkernel` prints the folder where it saved the kernel. If your machine has fewer than 8 cores, use that number in both places. The checks still pass, but timings and speed-ups will differ. The notebook needs only Julia's standard libraries (Plots.jl is optional; without it the notebook draws its own SVG charts), so no other package has to be installed.

*Optional quick test first (about 3 minutes).* The notebook has a QUICK mode with small matrices, meant for checking that everything works before the full run. Register a second kernel for it:

```julia
installkernel("Julia (8 threads, quick)", env=Dict("JULIA_NUM_THREADS"=>"8", "CHOL_QUICK"=>"1", "OPENBLAS_NUM_THREADS"=>"8"))
```

Run the notebook once with **Julia (8 threads, quick)**: every check should print ✅ (the first cell then prints `QUICK = true`). Close it **without saving** (or use a separate working copy), then do the full run below with the normal kernel. Only the full run is comparable with ours.

**3. Run.**
1. Start Jupyter from the Python environment above: `.\.venv\Scripts\python.exe -m jupyter lab`.
2. Open `reruns/myrun/HW3/AKT26_HW3_Kernel_Knights_Team1063.ipynb`.
3. Choose the kernel **Julia (8 threads)** (top right of the notebook, or **Kernel → Change Kernel**). The notebook was saved with Julia 1.11; with another Julia version, Jupyter asks you to select a kernel, so pick **Julia (8 threads)**.
4. **Kernel → Restart Kernel and Run All Cells**. Allow 10–40 minutes; Chapter 6 (the benchmark sweep) takes the longest.
5. Check the first cell's output: `Julia 1.11.7 | Julia threads: 8 | BLAS threads: 8` and `N = 1024 | sizes = [256, 512, 1024, 2048, 4096] | QUICK = false`.
6. Save (**Ctrl + S**). The last cell writes `results_team1063.json` and `bench_team1063.csv` into the same folder, so keep the notebook and both exports from the **same** run together.

**What to check:**
- Every `CHECK` cell prints ✅ (37 checks, 42/42 points). Correctness should reproduce on any machine.
- Every benchmark row passes the backward-error test (η ≤ 10·N·ε).
- Compare the *patterns*, not the exact times: the tiled versions beat the loops by a wide margin, the best tile size is in the middle of the sweep, mixed-precision refinement recovers Float64 accuracy, and the fastest implementation depends on N and precision. Absolute GFLOP/s depend on your CPU.
- Automatic comparison: `.\.venv\Scripts\python.exe scripts/check_rerun.py reruns/myrun`. All HW3 correctness lines should say `MATCH`; times are shown as `info`.

**About our original run.** It ran on the AI assistant's cloud machine (Intel Xeon Platinum 8573C). The hosted Jupyter kernel could not start there (a ZeroMQ restriction), so a fresh Julia process ran the cells in order and the outputs were captured into the notebook. On a normal machine, the steps above run it through Jupyter directly.

---

## HW4 · CUDA kernels (GPU)

You need a Linux environment with an NVIDIA GPU, the CUDA Toolkit (`nvcc` and cuBLAS) and `make`. Choose one of the options below. Each one runs the same script, `HW4/run_tests.sh`, which:
- reads the GPU's compute capability and builds both programs for it (our RTX 3090 was `sm_86`; force a value with `SM=86 bash run_tests.sh`),
- runs the two default workloads and the five boundary cases we recorded,
- writes new logs to `HW4/rerun/`, never touching the original `HW4/gpu-results/`,
- prints `7 of 7 runs reported TEST PASS` and exits with an error if any case fails.

### Option A · Slurm cluster from Windows PowerShell (what we did)

```powershell
ssh <username>@<cluster-login-address>
```

On the login node (Bash):

```bash
git clone https://github.com/hamzakhanpvt/akt26-kernel-knights.git     # or copy the folder with scp
cd akt26-kernel-knights/HW4

# Interactive GPU session (partition names differ between clusters; check with: sinfo)
srun --partition=interactive --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:30:00 --pty bash
module load cuda            # only if your cluster uses modules (see: module avail cuda)
bash run_tests.sh
exit                        # release the GPU when done
```

**If the cluster cannot reach GitHub** (`git clone` fails or hangs on the login node), copy the folder from your own computer instead. In PowerShell on your computer, from the folder that contains `akt26-kernel-knights`:

```powershell
scp -r akt26-kernel-knights <username>@<cluster-login-address>:~/
```

Then continue on the cluster with `cd ~/akt26-kernel-knights/HW4`.

Or, as a batch job: `sbatch hw4_rerun.sbatch`, then `squeue -u $USER` to watch it and `cat hw4-rerun-<jobid>.out` to read the result. Edit the `--partition` line first if your cluster uses a different name.

### Option B · A Linux machine with an NVIDIA GPU

```bash
cd HW4
nvidia-smi && nvcc --version
bash run_tests.sh
```

### Option C · Google Colab

Choose **Runtime → Change runtime type → GPU**, then in one cell:

```bash
!git clone https://github.com/hamzakhanpvt/akt26-kernel-knights.git
%cd akt26-kernel-knights/HW4
!bash run_tests.sh
%cd ..
!python3 scripts/check_rerun.py --hw4 HW4/rerun
```

### Manual commands (equivalent to the script)

```bash
cd HW4
make -C 3-ger sm=86 && make -C 4-gemm sm=86      # use your GPU's value (8.6 -> 86, 7.5 -> 75, 8.0 -> 80, 8.9 -> 89, 9.0 -> 90)
./3-ger/ger              # default: 4000 x 2000, alpha 1.5, 100 repeats
./4-gemm/gemm            # default: 16 x 16, batch 1000, 100 repeats
./3-ger/ger 1 1 10       # arguments: rows columns repeats
./3-ger/ger 65 17 20
./4-gemm/gemm 1 4        # arguments: order(1..32) batch
./4-gemm/gemm 17 8
./4-gemm/gemm 32 8
```

**What to check:** every run prints `TEST PASS` (the custom and cuBLAS results are both within 10⁻⁶ of the CPU reference). The timings depend on the GPU, driver, clocks and load. On a different GPU, check whether the same pattern holds (cuBLAS close to or ahead of us on the large GER, our kernel ahead on the small batched GEMM). To compare with our logs automatically, from the repository root (any Python 3.9+; on the cluster `python3` usually works):

```bash
cd ..                                            # back to the repository root
python3 scripts/check_rerun.py --hw4 HW4/rerun
```

All seven correctness lines should say `MATCH`; your GPU and its timings are listed next to ours as `info`. To view the raw lines instead: `grep -H '^TEST' HW4/rerun/*.txt`.

If you rerun on the same RTX 3090 setup, add the new logs in a separate commit (for example `HW4/rerun-2026-12-xx/`) and keep `gpu-results/` as the original record.

---

## Compare your rerun with ours

`scripts/check_rerun.py` reads the outputs saved in your rerun and compares them, item by item, with our archived run. It needs only Python 3.9+.

```powershell
.\.venv\Scripts\python.exe scripts/check_rerun.py reruns/myrun                  # HW1, HW2, HW3
python3 scripts/check_rerun.py --hw4 HW4/rerun                                  # HW4 (on the GPU machine)
```

Each line starts with one of:

| Status | Meaning |
|---|---|
| `MATCH` | Your rerun printed the same value as our archived run. |
| `DIFFERENT` | The notebook ran, but printed another value (yours is shown next to ours). See [If a rerun differs](#if-a-rerun-differs). |
| `FAIL` | A correctness condition failed: an error in a cell, a failed self-check, or `TEST FAIL`. |
| `info` | Machine-dependent values (timings, GPU, Julia version), shown side by side but not compared. |
| `not run` | That homework was not found in the folder you gave. |

It ends with `Summary: N failed, M different`, and the exit code is non-zero if anything failed. Remember to **save** each notebook (Ctrl + S) before running the comparison, because it reads the saved file.

What it compares: HW1 record counts, both pipelines' RMSE/MAE/R², the export file's hash, and the submission check; HW2 label count, leaderboard and tuned RMSE, alert threshold, test-year scores and alert precision/recall, and the forecast improvement; HW3 the full-run flag, all 37 self-checks in the notebook and in the JSON export, and the backward-error test for every benchmark row; HW4 the `TEST PASS` result of all seven runs.

---

## Running notebooks without the browser

From a working-copy folder, using the project environment. The notebook runs in its own folder, so it finds its data files.

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 `
    --output executed.ipynb reruns/myrun/HW1/L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb
```

(On Linux/macOS, replace the backtick line continuation with `\`.) For HW3, add `--ExecutePreprocessor.kernel_name=<name>`, where `<name>` is the Julia kernel shown by `.\.venv\Scripts\python.exe -m jupyter kernelspec list`.

---

## If a rerun differs

1. **Keep the original.** The archived notebooks, exports and logs are the record of what we submitted. Do not overwrite them.
2. **Save the rerun separately** (for example `reruns/` locally, or a folder such as `HW1/rerun-2026-12-20/` in a separate, clearly labelled commit) together with the versions you used (`pip freeze`, `versioninfo()` in Julia, `nvidia-smi`, `nvcc --version`).
3. **Find the cause.** For the HW1 export, `scripts/compare_export.py` lists differing rows, columns and labels. Typical causes are a different scikit-learn/pandas version, a modified UCI archive, or running cells out of order.
4. **Write down which run produced which number** before quoting it. Our README and RESULTS always refer to the archived runs.

---

## Fixed settings and seeds

| Item | Value | Where |
|---|---|---|
| Team | 1063 · Kernel Knights | first code cell of each notebook |
| HW1 merge seed | 2063 (`1000 + TEAM_ID`) | HW1 `In [1]` |
| HW2 seed | 3063 (`2000 + TEAM_ID`) for models; Week 1 rebuild uses 2063 | HW2 `In [1]`, `In [2]` |
| HW3 seed | 3063 (`2000 + TEAM_ID`) | HW3 `In [1]` |
| Training / test split | train 2013-03-01 to 2016-02-29; test 2016-03-01 to 2017-02-28 | HW1/HW2 |
| CV | 5 chronological folds by timestamp; HW2 uses a 24-hour gap | HW1 `In [21]`, HW2 `In [2]` |
| Alert rule | PM2.5 > 75 µg/m³; a missed hour costs 5 false alarms | HW2 `In [16]` |
| HW3 sizes | N = 256, 512, 1024, 2048, 4096; `QUICK = false`; 8 + 8 threads | HW3 `In [1]` |
| HW4 defaults | GER 4000 × 2000, α = 1.5; GEMM 16 × 16 × 1000; 100 repeats | source files |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No suitable Python runtime found` after `py -3.12` | Python 3.12 is not installed. `py --list` shows what is. Install it with `winget install --id Python.Python.3.12 -e`, open a new PowerShell, and try again. |
| **Julia (8 threads)** does not appear in Jupyter | Restart Jupyter after `installkernel`. `.\.venv\Scripts\python.exe -m jupyter kernelspec list` should list a `julia-…` kernel; if not, repeat step 2 of HW3. |
| `py` is not recognised | Install Python 3.12 from python.org (tick "Add python.exe to PATH") or use `python` instead of `py -3.12`. |
| `pip install` fails building a package | Check the virtual environment’s Python version. Recreate it with Python 3.12 if needed, upgrade pip and install `requirements.txt` again. |
| HW1/HW2 stop at `urlopen` | Download the UCI archive manually and place it as `beijing-uci.zip` next to the notebook. |
| `ValueError: Expected 12 original station CSVs` | The ZIP is not the UCI dataset 501 archive, or it is incomplete. Download it again. |
| HW2 runs out of memory | Close other programs. 8 GB RAM is enough for one notebook at a time. |
| HW3 opens with a Python kernel (`SyntaxError` on `using`) | **Kernel → Change Kernel → Julia (8 threads)**. |
| HW3 prints `Julia threads: 1` | The kernel was not registered with `JULIA_NUM_THREADS`; repeat step 2 of HW3, then restart the kernel. |
| `nvcc: command not found` | `module load cuda` on the cluster, or install the CUDA Toolkit. |
| `CUDA driver version is insufficient for CUDA runtime version` | No GPU in the session (you are on the login node), or the toolkit is newer than the driver. Request a GPU with `srun ... --gres=gpu:1`. |
| `no kernel image is available for execution on the device` | The build target does not match the GPU. Run `bash run_tests.sh` (it detects the value), or set `SM=` to your compute capability without the dot. |
| `verify_results.py` reports a changed file after cloning on Windows | Your Git converted line endings. Clone again after `git config --global core.autocrlf false`; the repository's `.gitattributes` also prevents this. |

---

## Verification record

What was tested while preparing this repository, on 17 December 2026, in a fresh copy:

| Step | Result |
|---|---|
| Archived files vs original submission ZIP (SHA-256 `99a41dbe…cbdbf`) | Identical (`SHA256SUMS`, 19 files) |
| `python scripts/verify_results.py` with Python 3.12.13 and 3.13 | 69 of 69 checks passed |
| `pip install -r requirements.txt` in a clean Python 3.12.13 environment (Linux) | Installed and imported correctly |
| HW4 `ger.cu` and `gemm.cu` with the unmodified makefiles, `sm=86` | Compiled without warnings using `nvcc` 13.0.88 (no GPU available, so not run there) |
| `HW4/run_tests.sh` | Build, logging, failure and all-pass paths exercised with stand-in tools |
| `scripts/prepare_rerun.py`, `scripts/compare_export.py` | Tested on copies, including a deliberately modified export |
| `scripts/check_rerun.py` (added 20 December 2026) | All `MATCH` on a copy of the archived runs; on a deliberately damaged copy it flagged all six injected faults (changed RMSE, missing export, error output, failed notebook check, failed JSON check, `TEST FAIL`) and exited with an error |
| `pip install -r requirements.txt` with Python 3.14.6 (20 December 2026) | Installed and imported (scikit-learn 1.8.0, pandas 2.3.3, NumPy 2.3.5, SciPy 1.18.1) |
| Every "Expected" value quoted in this manual | Checked against the saved notebook outputs (20 December 2026) |
| Full reruns of HW1, HW2, HW3 and HW4 | **Not yet repeated for this repository.** The original runs are the archived ones; see each folder's README for when and where they ran. |

Reruns made after publication will be added to this table with their date, machine and outcome.
