from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualization import plot_gab_ablation, plot_metric_comparison, plot_training_histories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", default="results/exp04_ablation_gab")
    parser.add_argument("--output-dir")
    parser.add_argument("--axial-layer", type=int, default=8, help="Radial slice number, 1-16")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.axial_layer <= 16:
        parser.error("--axial-layer must be between 1 and 16")
    experiment_dir = Path(args.experiment_dir)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_dir / "figures"
    prediction_path = experiment_dir / "figure6_predictions.npz"
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Missing {prediction_path}; run exp04_ablation_gab.py first")
    with np.load(prediction_path, allow_pickle=False) as archive:
        target = archive["target"]
        without_gab = archive["without_gab"]
        full_model = archive["full_model"]
        control_rods = archive["control_rods"]
        state = str(archive["state"])
        scheme_id = str(archive["scheme_id"])
    plot_gab_ablation(target, without_gab, full_model, control_rods,
                      output_dir / "figure6_gab_ablation.png", args.axial_layer - 1, args.pdf)

    with (experiment_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    plot_metric_comparison(rows, output_dir / "gab_ablation_mse.png", "mse", args.pdf)
    plot_metric_comparison(rows, output_dir / "gab_ablation_mae.png", "mae", args.pdf)
    histories = {row["model"]: experiment_dir / run_name / "history.csv"
                 for row, run_name in zip(rows, ("without_gab", "full"))}
    histories = {name: path for name, path in histories.items() if path.is_file()}
    if histories:
        plot_training_histories(histories, output_dir / "gab_ablation_training_histories.png", args.pdf)
    print(f"Visualized scheme={scheme_id}, state={state}, axial_layer={args.axial_layer}")
    print(f"Experiment 4 figures written to {output_dir}")


if __name__ == "__main__":
    main()
