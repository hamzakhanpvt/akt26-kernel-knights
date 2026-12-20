"""Compare YOUR rerun with our archived results, item by item.

Run this after rerunning one or more homeworks (see REPRODUCE.md). It needs only Python 3.9+.

    python scripts/check_rerun.py reruns/myrun            # HW1, HW2, HW3 notebooks in a working copy
    python scripts/check_rerun.py --hw4 HW4/rerun          # HW4 logs written by HW4/run_tests.sh
    python scripts/check_rerun.py reruns/myrun --hw4 HW4/rerun

For every homework it reports:
  MATCH      the rerun printed the same value as our archived run
  DIFFERENT  the rerun ran, but printed something else (the rerun's value is shown)
  FAIL       a correctness condition failed (an error output, a failed check, TEST FAIL)
  not run    that homework was not found in the folder you gave

Counts, model scores and correctness checks should MATCH. Timings depend on the machine, so they are
shown side by side for information only and never count as a difference.
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

NOTEBOOKS = {
    "HW1": "L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb",
    "HW2": "L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb",
    "HW3": "AKT26_HW3_Kernel_Knights_Team1063.ipynb",
}
HW2_INPUT_SHA = "379ad9e332cb7e1716a87e01e46bdc242a8647704a3d1b199d9801172ade2e93"

# (description, regular expression on the notebook's saved outputs, archived value)
HW1_ITEMS = [
    ("Original UCI records", r"Loaded ([\d,]+) original records", "420,768"),
    ("Team-seeded merged rows", r"merged export: ([\d,]+) rows", "317,970"),
    ("Conflicting duplicate groups", r"spread in (\d+) duplicate groups", "710"),
    ("Station-hours after repair", r"After basic repair\s+(\d+)", "315648"),
    ("Naive pipeline RMSE / MAE / R²", r"Naive\s+([\d.]+\s+[\d.]+\s+[\d.]+)", "37.275  22.334  0.795"),
    ("Cleaned pipeline RMSE / MAE / R²", r"Cleaned\s+([\d.]+\s+[\d.]+\s+[\d.]+)", "36.987  22.233  0.798"),
    ("Common final-year test rows", r"([\d,]+) common test rows", "97,979"),
    ("Exported rows", r"Wrote beijing_clean_team1063.csv.gz with ([\d,]+) rows", "315,648"),
    ("Label-flag difference (station-hours)", r"differ on ([\d,]+) station-hours", "21,642"),
    ("Submission check", r"(✓ ready to submit)", "✓ ready to submit"),
]
HW2_ITEMS = [
    ("Labelled training hours", r"([\d,]+) labeled hours", "307,917"),
    ("Extra trees CV RMSE (leaderboard)", r"Extra trees\s+([\d.]+)", "42.795"),
    ("Tuned extra trees CV RMSE", r"Extra trees\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s*\n", "42.639"),
    ("Alert threshold", r"(0\.1195)", "0.1195"),
    ("Test year rows / RMSE / MAE / R²", r"Overall test year\s+(\d+\s+[\d.]+\s+[\d.]+\s+[\d.]+)", "102753  37.804  22.799  0.791"),
    ("Test-year alert precision", r"Overall test year\s+\d+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)", "0.705"),
    ("Test-year alert recall", r"Overall test year\s+([\d.]+)\s+\d+\s+\d+", "0.953"),
    ("24-hour forecast vs persistence (validation)", r"\*\*([\d.]+% reduction)\*\* versus persistence", "12.1% reduction"),
]


def outputs(path):
    """Return (cells, joined text of all saved outputs)."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    parts = []
    for cell in cells:
        for output in cell.get("outputs", []):
            parts.append("".join(output.get("text", [])))
            for key in ("text/plain", "text/markdown"):
                value = output.get("data", {}).get(key, "")
                parts.append(value if isinstance(value, str) else "".join(value))
    return cells, "\n".join(parts)


class Report:
    def __init__(self):
        self.rows, self.failures, self.differences = [], 0, 0

    def add(self, status, item, archived="", rerun=""):
        self.rows.append((status, item, archived, rerun))
        self.failures += status == "FAIL"
        self.differences += status == "DIFFERENT"

    def section(self, title):
        self.rows.append(("##", title, "", ""))

    def show(self):
        for status, item, archived, rerun in self.rows:
            if status == "##":
                print(f"\n=== {item}")
                continue
            extra = ""
            if archived or rerun:
                extra = f"   archived: {archived} | rerun: {rerun}"
            print(f"{status:<10}{item}{extra}")


def norm(text):
    return re.sub(r"\s+", " ", text.replace(",", "")).strip()


def execution(report, label, cells):
    code = [c for c in cells if c["cell_type"] == "code"]
    counts = [c.get("execution_count") for c in code]
    errors = sum(o.get("output_type") == "error" for c in code for o in c.get("outputs", []))
    if None in counts:
        report.add("FAIL", f"{label}: every code cell executed", "all", f"{counts.count(None)} not run")
    else:
        report.add("MATCH", f"{label}: every code cell executed ({len(code)} cells)")
    report.add("FAIL" if errors else "MATCH", f"{label}: no error outputs", "0", str(errors))


def compare_items(report, label, text, items):
    for description, pattern, archived in items:
        found = re.search(pattern, text)
        if not found:
            report.add("DIFFERENT", f"{label}: {description}", archived, "not found in outputs")
        elif norm(found.group(1)) == norm(archived):
            report.add("MATCH", f"{label}: {description}", archived, found.group(1).strip())
        else:
            report.add("DIFFERENT", f"{label}: {description}", archived, found.group(1).strip())


def check_hw1(report, folder):
    report.section("HW1 · data cleaning")
    notebook = folder / "HW1" / NOTEBOOKS["HW1"]
    if not notebook.is_file():
        report.add("not run", "HW1 notebook not found in " + str(folder / "HW1"))
        return
    cells, text = outputs(notebook)
    execution(report, "HW1", cells)
    compare_items(report, "HW1", text, HW1_ITEMS)
    export = folder / "HW1" / "beijing_clean_team1063.csv.gz"
    if export.is_file():
        digest = hashlib.sha256(gzip.open(export).read()).hexdigest()
        same = digest == HW2_INPUT_SHA
        report.add("MATCH" if same else "DIFFERENT", "HW1: export identical to the archived HW2 input",
                   HW2_INPUT_SHA[:12] + "…", digest[:12] + "…")
    else:
        report.add("DIFFERENT", "HW1: export file written", "beijing_clean_team1063.csv.gz", "missing")


def check_hw2(report, folder):
    report.section("HW2 · AI methods")
    notebook = folder / "HW2" / NOTEBOOKS["HW2"]
    if not notebook.is_file():
        report.add("not run", "HW2 notebook not found in " + str(folder / "HW2"))
        return
    cells, text = outputs(notebook)
    execution(report, "HW2", cells)
    compare_items(report, "HW2", text, HW2_ITEMS)
    workers_table = text[text.rfind("Workers"):] if "Workers" in text else ""
    timing = re.search(r"(?m)^4\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", workers_table)
    if timing:
        report.add("info", "HW2: 4-worker search time (s) and speed-up (machine-dependent)",
                   "29.107 s, 3.197×", f"{timing.group(1)} s, {timing.group(3)}×")


def check_hw3(report, folder):
    report.section("HW3 · Cholesky (Julia)")
    notebook = folder / "HW3" / NOTEBOOKS["HW3"]
    if not notebook.is_file():
        report.add("not run", "HW3 notebook not found in " + str(folder / "HW3"))
        return
    cells, text = outputs(notebook)
    execution(report, "HW3", cells)
    env = re.search(r"Julia ([\d.]+) \| Julia threads: (\d+) \| BLAS threads: (\d+)", text)
    quick = re.search(r"QUICK = (true|false)", text)
    if env:
        report.add("info", "HW3: Julia version / threads / BLAS threads", "1.11.7 / 8 / 8",
                   f"{env.group(1)} / {env.group(2)} / {env.group(3)}")
    if quick:
        report.add("MATCH" if quick.group(1) == "false" else "DIFFERENT", "HW3: full run (QUICK = false)",
                   "false", quick.group(1))
    passed, failed = text.count("✅"), text.count("❌")
    report.add("MATCH" if (passed, failed) == (37, 0) else "FAIL",
               "HW3: notebook self-checks passed / failed", "37 / 0", f"{passed} / {failed}")
    results = folder / "HW3" / "results_team1063.json"
    if not results.is_file():
        report.add("FAIL", "HW3: results_team1063.json written by the last cell", "present", "missing")
        return
    data = json.loads(results.read_text(encoding="utf-8"))
    checks = data.get("checks", {})
    ok = sum(c["pass"] for c in checks.values())
    report.add("MATCH" if ok == len(checks) == 37 else "FAIL", "HW3: checks passing in the JSON export",
               "37 / 37", f"{ok} / {len(checks)}")
    eps = {"Float64": 2.0 ** -52, "Float32": 2.0 ** -23}
    bench = data.get("bench", [])
    bad = [r for r in bench if r["backward_error"] > 10 * r["N"] * eps[r["precision"]]]
    report.add("FAIL" if bad or not bench else "MATCH", "HW3: every benchmark row passes η ≤ 10·N·ε",
               "56 rows", f"{len(bench)} rows, {len(bad)} failing")
    for row in bench:
        if (row["impl"], row["precision"], row["N"]) == ("tiled_blas", "Float64", 4096):
            report.add("info", "HW3: Tiled + BLAS, Float64, N = 4096 (machine-dependent)",
                       "0.0990 s, 231.4 GFLOP/s", f"{row['time_s']:.4f} s, {row['gflops']:.1f} GFLOP/s")


def hw4_times(text):
    return re.findall(r"\s([\d.]+)\s+([\d.]+)\s+([\d.e+-]+)\n", text)


def check_hw4(report, folder):
    report.section("HW4 · CUDA")
    logs = ["ger_default", "ger_1x1", "ger_65x17", "gemm_default", "gemm_n1", "gemm_n17", "gemm_n32"]
    if not folder.is_dir():
        report.add("not run", f"HW4 log folder not found: {folder}")
        return
    info = folder / "gpu_info.txt"
    if info.is_file():
        report.add("info", "HW4: GPU", "NVIDIA GeForce RTX 3090, 8.6", info.read_text(encoding="utf-8").strip())
    for name in logs:
        new = folder / f"{name}.txt"
        if not new.is_file():
            report.add("FAIL", f"HW4: {name} log", "TEST PASS", "missing")
            continue
        text = new.read_text(encoding="utf-8", errors="replace")
        passed = "\nTEST PASS" in text and "TEST FAIL" not in text
        report.add("MATCH" if passed else "FAIL", f"HW4: {name} correctness", "TEST PASS",
                   "TEST PASS" if passed else "TEST FAIL or error")
        if name in ("ger_default", "gemm_default") and passed:
            old = (ROOT / "HW4" / "gpu-results" / f"{name}.txt").read_text(encoding="utf-8")
            o, n = hw4_times(old), hw4_times(text)
            if len(o) >= 2 and len(n) >= 2:
                report.add("info", f"HW4: {name} custom / cuBLAS µs (machine-dependent)",
                           f"{o[0][0]} / {o[1][0]}", f"{n[0][0]} / {n[1][0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path, help="working copy made by prepare_rerun.py, e.g. reruns/myrun")
    parser.add_argument("--hw4", type=Path, help="folder with new HW4 logs, e.g. HW4/rerun")
    args = parser.parse_args()
    if not args.folder and not args.hw4:
        parser.error("give a rerun folder, --hw4, or both")

    report = Report()
    if args.folder:
        folder = args.folder if args.folder.is_absolute() else (Path.cwd() / args.folder)
        check_hw1(report, folder)
        check_hw2(report, folder)
        check_hw3(report, folder)
    if args.hw4:
        check_hw4(report, args.hw4 if args.hw4.is_absolute() else Path.cwd() / args.hw4)
    report.show()
    print(f"\nSummary: {report.failures} failed, {report.differences} different "
          "(timings marked 'info' are not compared).")
    sys.exit(1 if report.failures else 0)


if __name__ == "__main__":
    main()
