"""Quick offline check of every archived result in this repository.

Runs in a few seconds with any Python 3.9+ and needs no extra packages,
no dataset download, no Julia and no GPU. It confirms that:

  * the archived files are byte-identical to our original submission (SHA256SUMS),
  * each notebook was executed top to bottom with no error outputs,
  * the headline numbers quoted in README.md appear in the saved outputs,
  * the HW2 input file has the documented size, labels and hash,
  * the HW3 JSON and CSV exports agree and every notebook check passed,
  * all seven HW4 GPU logs report TEST PASS with the quoted timings.

Usage (from the repository root):
    python scripts/verify_results.py
"""
import csv
import gzip
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # µ and ✓ on Windows consoles
results = []


def check(name, condition, detail=""):
    results.append((bool(condition), name, detail))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def notebook_text(path):
    """All saved text outputs of a notebook, joined."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    parts = []
    for cell in cells:
        for output in cell.get("outputs", []):
            parts.append("".join(output.get("text", [])))
            for key in ("text/plain", "text/markdown", "text/html"):
                value = output.get("data", {}).get(key, "")
                parts.append(value if isinstance(value, str) else "".join(value))
    return cells, "\n".join(parts)


# 1. Files unchanged since the original submission ---------------------------
for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    digest, name = line.split(maxsplit=1)
    path = ROOT / name.strip().lstrip("*")
    check(f"unchanged: {name.strip()}", path.is_file() and sha256(path) == digest)

# 2. Notebooks: clean top-to-bottom execution and headline numbers -------------
NOTEBOOKS = {
    "HW1/L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb": [
        "Loaded 420,768 original records",
        "merged export: 317,970 rows",
        "Extra rows by station + serial",
        "Naive    37.275  22.334  0.795",
        "Cleaned  36.987  22.233  0.798",
        "97,979 common test rows",
        "315,648 exported rows",
        "differ on 21,642 station-hours",
        "✓ ready to submit",
    ],
    "HW2/L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb": [
        "307,917 labeled hours",
        "Extra trees         42.795",
        "42.639",
        "102753  37.804  22.799  0.791            0.705",
        "0.953",
        "76.11 µg/m³",
        "12.1% reduction",
        "4         29.107     42.639     3.197       0.799",
    ],
    "HW3/AKT26_HW3_Kernel_Knights_Team1063.ipynb": [
        "Julia 1.11.7 | Julia threads: 8 | BLAS threads: 8",
        "QUICK = false",
        "backward error   η = 6.61e-16",
    ],
}
for name, expected in NOTEBOOKS.items():
    cells, text = notebook_text(ROOT / name)
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    counts = [cell.get("execution_count") for cell in code]
    errors = sum(o.get("output_type") == "error" for cell in code for o in cell.get("outputs", []))
    short = name.split("/")[0]
    check(f"{short}: {len(code)} code cells executed in order 1..{len(code)}", counts == list(range(1, len(code) + 1)))
    check(f"{short}: no error outputs", errors == 0, f"{errors} errors")
    for snippet in expected:
        check(f"{short}: output contains '{snippet}'", snippet in text)

hw3_cells, hw3_text = notebook_text(ROOT / "HW3/AKT26_HW3_Kernel_Knights_Team1063.ipynb")
passed_marks = hw3_text.count("✅")
failed_marks = hw3_text.count("❌")
check("HW3: 37 notebook checks shown as passed, none failed", passed_marks == 37 and failed_marks == 0,
      f"{passed_marks} passed, {failed_marks} failed")

# 3. HW2 input file -------------------------------------------------------------
data = gzip.open(ROOT / "HW2/beijing_clean_team1063.csv.gz").read()
rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
check("HW2 input: decompressed SHA-256 matches the recorded value",
      hashlib.sha256(data).hexdigest() == "379ad9e332cb7e1716a87e01e46bdc242a8647704a3d1b199d9801172ade2e93")
check("HW2 input: 315,648 station-hours", len(rows) == 315_648, f"{len(rows):,}")
labels = sum(row["PM2.5"] != "" for row in rows)
check("HW2 input: 307,917 PM2.5 labels", labels == 307_917, f"{labels:,}")
check("HW2 input: 12 stations", len({row["station"] for row in rows}) == 12)
check("HW2 input: PM10 is not a column", "PM10" not in rows[0])

# 4. HW3 exports ----------------------------------------------------------------
hw3 = json.loads((ROOT / "HW3/results_team1063.json").read_text(encoding="utf-8"))
with open(ROOT / "HW3/bench_team1063.csv", newline="", encoding="utf-8") as handle:
    bench_csv = list(csv.DictReader(handle))
key = lambda r: (r["impl"], r["precision"], int(r["N"]))
json_rows = {key(r): r for r in hw3["bench"]}
csv_rows = {key(r): r for r in bench_csv}
check("HW3: JSON and CSV both hold 56 benchmark rows", len(json_rows) == len(csv_rows) == 56)
same = json_rows.keys() == csv_rows.keys() and all(
    abs(float(csv_rows[k][f]) - float(json_rows[k][f])) <= 1e-12 * max(1.0, abs(float(json_rows[k][f])))
    for k in json_rows for f in ("time_s", "gflops", "backward_error"))
check("HW3: JSON and CSV benchmark values agree", same)
checks = hw3["checks"]
check("HW3: all 37 checks pass in the JSON export", len(checks) == 37 and all(c["pass"] for c in checks.values()))
points = sum(c["points"] for c in checks.values() if c["pass"])
check("HW3: automatic preview total is 42/42", points == 42 == sum(c["points"] for c in checks.values()), f"{points}")
check("HW3: full run (QUICK = false), 8 Julia and 8 BLAS threads",
      hw3["env"]["quick"] is False and hw3["env"]["threads"] == 8 and hw3["env"]["blas_threads"] == 8)
eps64, eps32 = 2.0 ** -52, 2.0 ** -23
ok_backward = all(r["backward_error"] <= 10 * r["N"] * (eps64 if r["precision"] == "Float64" else eps32)
                  for r in hw3["bench"])
check("HW3: every benchmark row meets the backward-error test (η ≤ 10·N·ε)", ok_backward)
best = json_rows[("tiled_blas", "Float64", 4096)]
check("HW3: tiled BLAS, Float64, N = 4096 took 0.0990 s at 231.4 GFLOP/s",
      round(best["time_s"], 4) == 0.0990 and round(best["gflops"], 1) == 231.4)

# 5. HW4 GPU logs -----------------------------------------------------------------
logs = sorted(p for p in (ROOT / "HW4/gpu-results").glob("*.txt")
              if p.name.startswith(("ger_", "gemm_")))
check("HW4: seven test logs present", len(logs) == 7, ", ".join(p.name for p in logs))
for log in logs:
    text = log.read_text(encoding="utf-8")
    check(f"HW4: {log.name} reports TEST PASS", "\nTEST PASS\n" in text and "TEST FAIL" not in text)


def timings(name):
    text = (ROOT / "HW4/gpu-results" / name).read_text(encoding="utf-8")
    return [tuple(map(float, m)) for m in re.findall(r"\s([\d.]+)\s+([\d.]+)\s+([\d.e+-]+)\n", text)]


ger, gemm = timings("ger_default.txt"), timings("gemm_default.txt")
check("HW4: GER default 80.735 µs custom vs 76.994 µs cuBLAS",
      ger[0][:2] == (80.735, 198.179) and ger[1][:2] == (76.994, 207.808))
check("HW4: GEMM default 9.841 µs custom vs 12.503 µs cuBLAS",
      gemm[0][:2] == (9.841, 832.466) and gemm[1][:2] == (12.503, 655.201))
gpu = (ROOT / "HW4/gpu-results/gpu_info.txt").read_text(encoding="utf-8").strip()
check("HW4: GPU recorded as RTX 3090, compute capability 8.6", gpu.startswith("NVIDIA GeForce RTX 3090, 8.6"))

# Report -------------------------------------------------------------------------
width = max(len(name) for _, name, _ in results)
for ok, name, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}  {detail if not ok else ''}".rstrip())
failed = sum(not ok for ok, _, _ in results)
print(f"\n{len(results) - failed} of {len(results)} checks passed.")
sys.exit(1 if failed else 0)
