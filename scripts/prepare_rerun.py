"""Make a fresh working copy for rerunning the notebooks, so the archived results are never overwritten.

Creates reruns/<name>/ (ignored by Git) with:
    HW1/  the HW1 notebook
    HW2/  the HW2 notebook (plus the archived HW2 input, unless --chain is given)
    HW3/  the HW3 notebook

Usage (from the repository root):
    python scripts/prepare_rerun.py                 # reruns/run-YYYYMMDD-HHMM
    python scripts/prepare_rerun.py --name test1
    python scripts/prepare_rerun.py --chain         # HW2 will use the export produced by your HW1 rerun
    python scripts/prepare_rerun.py --uci PATH      # also copy a downloaded UCI archive into HW1 and HW2
"""
import argparse
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = {
    "HW1": "L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb",
    "HW2": "L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb",
    "HW3": "AKT26_HW3_Kernel_Knights_Team1063.ipynb",
}
HW2_INPUT = "beijing_clean_team1063.csv.gz"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=datetime.now().strftime("run-%Y%m%d-%H%M"))
    parser.add_argument("--chain", action="store_true",
                        help="do not copy the archived HW2 input; copy HW1's new export there yourself after HW1")
    parser.add_argument("--uci", type=Path, help="path to a downloaded beijing-uci.zip to place next to HW1 and HW2")
    args = parser.parse_args()

    target = ROOT / "reruns" / args.name
    if target.exists():
        raise SystemExit(f"{target} already exists; choose another --name")
    for folder, notebook in NOTEBOOKS.items():
        (target / folder).mkdir(parents=True)
        shutil.copy2(ROOT / folder / notebook, target / folder / notebook)
    if not args.chain:
        shutil.copy2(ROOT / "HW2" / HW2_INPUT, target / "HW2" / HW2_INPUT)
    if args.uci:
        for folder in ("HW1", "HW2"):
            shutil.copy2(args.uci, target / folder / "beijing-uci.zip")

    print(f"Working copy ready: {target.relative_to(ROOT)}")
    print("Open the notebooks from that folder only. The archived files in HW1-HW3 stay untouched.")
    if args.chain:
        print(f"After HW1 finishes, copy HW1/{HW2_INPUT} into HW2/ before running HW2.")


if __name__ == "__main__":
    main()
