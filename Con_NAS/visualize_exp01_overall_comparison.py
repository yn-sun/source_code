from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualization import plot_metric_comparison, plot_parameter_counts, plot_training_histories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", default="results/exp01_overall_comparison")
    parser.add_argument("--output-dir")
    parser.add_argument("--state", choices=("BOC", "MOC", "EOC"),
                        help="同时绘制三种状态")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    experiment_dir = Path(args.experiment_dir)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_dir / "figures"
    with (experiment_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("summary.csv contains no models")
    prefix = f"{args.state.lower()}_" if args.state else "table1_"
    states = (args.state,) if args.state else ("BOC", "MOC", "EOC")
    plot_metric_comparison(rows, output_dir / f"{prefix}mse_comparison.png", "mse", args.pdf, states)
    plot_metric_comparison(rows, output_dir / f"{prefix}mae_comparison.png", "mae", args.pdf, states)
    plot_parameter_counts(rows, output_dir / f"{prefix}parameter_counts.png", args.pdf)
    histories = {row["model"]: experiment_dir / row["model_id"] / "history.csv" for row in rows}
    histories = {name: path for name, path in histories.items() if path.is_file()}
    if histories:
        plot_training_histories(histories, output_dir / "training_histories.png", args.pdf)
    print(f"Experiment 1 figures written to {output_dir}")


if __name__ == "__main__":
    main()
