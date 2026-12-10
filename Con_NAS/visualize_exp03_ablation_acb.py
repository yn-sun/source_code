from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualization import plot_acb_ablation, plot_metric_comparison, plot_training_histories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", default="results/exp03_ablation_acb")
    parser.add_argument("--output-dir")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    experiment_dir = Path(args.experiment_dir)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_dir / "figures"
    prediction_path = experiment_dir / "figure5_predictions.npz"
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Missing {prediction_path}; run exp03_ablation_acb.py first")
    with np.load(prediction_path, allow_pickle=False) as archive:
        target = archive["target"]
        without_acb = archive["without_acb"]
        full_model = archive["full_model"]
        state = str(archive["state"])
        scheme_id = str(archive["scheme_id"])
    plot_acb_ablation(target, without_acb, full_model,
                      output_dir / "figure5_acb_ablation.png", args.pdf)

    with (experiment_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    plot_metric_comparison(rows, output_dir / "acb_ablation_mse.png", "mse", args.pdf)
    plot_metric_comparison(rows, output_dir / "acb_ablation_mae.png", "mae", args.pdf)
    histories = {row["model"]: experiment_dir / run_name / "history.csv"
                 for row, run_name in zip(rows, ("without_acb", "full"))}
    histories = {name: path for name, path in histories.items() if path.is_file()}
    if histories:
        plot_training_histories(histories, output_dir / "acb_ablation_training_histories.png", args.pdf)
    print(f"Visualized scheme={scheme_id}, state={state}")
    print(f"Experiment 3 figures written to {output_dir}")


if __name__ == "__main__":
    main()
