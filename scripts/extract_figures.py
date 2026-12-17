"""Copy the plots saved inside the executed notebooks into docs/figures/.

Nothing is recomputed. Each image is written byte-for-byte from the notebook
output in which it was produced, so the figures in the README are exactly the
figures from our original runs.

Usage (from the repository root):
    python scripts/extract_figures.py
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

# (notebook, cell index, image number inside that cell) -> output file name
FIGURES = {
    "HW1/L1_Air_Quality_Data_Preprocessing_Notebook_KernelKnights.ipynb": {
        (33, 1): "hw1/task1_unit_and_clock_checks.png",
        (40, 1): "hw1/task3_masked_imputation_rmse.png",
        (43, 1): "hw1/task4_flat_line_vs_regional_episode.png",
        (49, 1): "hw1/task6_final_year_naive_vs_cleaned.png",
    },
    "HW2/L2_Air_Quality_AI_Methods_Notebook_KernelKnights.ipynb": {
        (28, 1): "hw2/task1_leaderboard.png",
        (32, 1): "hw2/task3_alert_confusion_and_threshold.png",
        (34, 1): "hw2/task4_pollution_regimes.png",
        (36, 1): "hw2/task5_numpy_hidden_layer_loss.png",
        (36, 2): "hw2/task5_mlp_learning_curve.png",
        (36, 3): "hw2/task5_forecast_vs_persistence.png",
        (38, 1): "hw2/task6_test_year_evaluation.png",
        (41, 1): "hw2/bonus_search_speedup.png",
    },
    "HW3/AKT26_HW3_Kernel_Knights_Team1063.ipynb": {
        (24, 1): "hw3/ch1_threads_speedup.svg",
        (33, 1): "hw3/ch2_tile_size_sweep.svg",
        (44, 1): "hw3/ch3_precision_and_refinement.svg",
        (68, 1): "hw3/ch6_benchmark_float64_time.svg",
        (68, 2): "hw3/ch6_benchmark_float64_gflops.svg",
        (68, 3): "hw3/ch6_benchmark_float32_time.svg",
        (68, 4): "hw3/ch6_benchmark_float32_gflops.svg",
        (77, 1): "hw3/ch7_roofline.svg",
    },
}


def main():
    written = 0
    for notebook, wanted in FIGURES.items():
        cells = json.loads((ROOT / notebook).read_text(encoding="utf-8"))["cells"]
        for (cell_index, image_number), name in wanted.items():
            images = []
            for output in cells[cell_index].get("outputs", []):
                data = output.get("data", {})
                if "image/png" in data:
                    images.append(("png", data["image/png"]))
                elif "image/svg+xml" in data:
                    images.append(("svg", data["image/svg+xml"]))
            kind, payload = images[image_number - 1]
            target = OUT / name
            if target.suffix[1:] != kind:
                raise ValueError(f"{name}: notebook output is {kind}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if kind == "png":
                text = payload if isinstance(payload, str) else "".join(payload)
                target.write_bytes(base64.b64decode(text))
            else:
                text = payload if isinstance(payload, str) else "".join(payload)
                target.write_text(text, encoding="utf-8")
            written += 1
            print(f"{notebook} cell {cell_index} -> docs/figures/{name}")
    print(f"{written} figures written")


if __name__ == "__main__":
    main()
