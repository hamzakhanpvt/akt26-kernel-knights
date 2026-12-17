"""Compare a freshly generated HW1 export with the archived HW2 input.

The archived file is HW2/beijing_clean_team1063.csv.gz. A rerun of the HW1 notebook writes a file
with the same name in its own folder. This script reports whether the two are identical and,
if not, exactly where they differ (rows, columns, labels, values).

Usage (from the repository root, inside the project's Python environment):
    python scripts/compare_export.py reruns/<name>/HW1/beijing_clean_team1063.csv.gz
"""
import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED = ROOT / "HW2" / "beijing_clean_team1063.csv.gz"
KEY = ["station", "year", "month", "day", "hour"]


def describe(path):
    raw = gzip.open(path).read()
    frame = pd.read_csv(path, float_precision="round_trip")
    print(f"{path}\n  decompressed SHA-256 {hashlib.sha256(raw).hexdigest()}\n"
          f"  rows {len(frame):,} · PM2.5 labels {frame['PM2.5'].notna().sum():,} · stations {frame['station'].nunique()}")
    return raw, frame


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    old_raw, old = describe(ARCHIVED)
    new_raw, new = describe(Path(sys.argv[1]))
    if old_raw == new_raw:
        print("\nIDENTICAL: the rerun reproduced the archived HW2 input byte for byte.")
        return

    print("\nThe files differ. Details:")
    if list(old.columns) != list(new.columns):
        print(f"  columns only in archived: {sorted(set(old.columns) - set(new.columns))}")
        print(f"  columns only in rerun:    {sorted(set(new.columns) - set(old.columns))}")
    merged = old.merge(new, on=KEY, how="outer", suffixes=("_old", "_new"), indicator=True)
    print(f"  station-hours only in archived: {(merged['_merge'] == 'left_only').sum():,}")
    print(f"  station-hours only in rerun:    {(merged['_merge'] == 'right_only').sum():,}")
    both = merged[merged["_merge"] == "both"]
    for column in [c for c in old.columns if c in new.columns and c not in KEY]:
        a, b = both[f"{column}_old"], both[f"{column}_new"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            differ = ~(np.isclose(a, b, rtol=0, atol=1e-9) | (a.isna() & b.isna()))
        else:
            differ = ~((a.astype(str) == b.astype(str)) | (a.isna() & b.isna()))
        if differ.any():
            print(f"  {column}: {int(differ.sum()):,} station-hours differ")
    labels_old, labels_new = both["PM2.5_old"].notna(), both["PM2.5_new"].notna()
    print(f"  PM2.5 labelled only in archived: {int((labels_old & ~labels_new).sum()):,}; "
          f"only in rerun: {int((~labels_old & labels_new).sum()):,}")
    print("\nIf only formatting differs, the counts above are zero. Otherwise keep both files and "
          "record which one produced which HW2 numbers (see REPRODUCE.md, 'If a rerun differs').")
    sys.exit(1)


if __name__ == "__main__":
    main()
