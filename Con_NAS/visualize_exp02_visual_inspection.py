from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualization import plot_axial_comparison, plot_voxel_comparison


def load_prediction_file(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        target = archive["target"]
        predictions = archive["predictions"]
        names = [str(name) for name in archive["model_names"].tolist()]
        state = str(archive["state"])
        scheme_id = str(archive["scheme_id"])
    if target.shape != (16, 15, 15):
        raise ValueError(f"{path}: target must be (16,15,15), got {target.shape}")
    if predictions.ndim != 4 or predictions.shape[1:] != target.shape:
        raise ValueError(f"{path}: predictions must be (models,16,15,15), got {predictions.shape}")
    if len(names) != predictions.shape[0]:
        raise ValueError(f"{path}: model_names does not match predictions")
    return target, dict(zip(names, predictions)), state, scheme_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", default="results/exp02_visual_inspection")
    parser.add_argument("--output-dir")
    parser.add_argument("--state", choices=("BOC", "MOC", "EOC"),
                        help="默认BOC和EOC")
    parser.add_argument("--pdf", action="store_true", help="同时保存矢量PDF图")
    args = parser.parse_args()
    experiment_dir = Path(args.experiment_dir)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_dir / "figures"
    states = (args.state,) if args.state else ("BOC", "EOC")

    for state in states:
        source = experiment_dir / f"predictions_{state}.npz"
        if not source.is_file():
            raise FileNotFoundError(f"Missing {source}; run exp02_visual_inspection.py first")
        target, predictions, saved_state, scheme_id = load_prediction_file(source)
        if saved_state != state:
            raise ValueError(f"{source}: expected state {state}, found {saved_state}")
        if args.state:
            voxel_name = f"{state.lower()}_voxel_comparison.png"
            axial_name = f"{state.lower()}_axial_comparison.png"
        else:
            voxel_name = f"figure_{'1' if state == 'BOC' else '3'}_{state.lower()}_voxel_comparison.png"
            axial_name = f"figure_{'2' if state == 'BOC' else '4'}_{state.lower()}_axial_comparison.png"
        plot_voxel_comparison(target, predictions, state, output_dir / voxel_name, args.pdf)
        plot_axial_comparison(target, predictions, state, output_dir / axial_name, args.pdf)
        print(f"{state}: scheme={scheme_id}, models={len(predictions)}")
    print(f"Experiment 2 figures written to {output_dir}")


if __name__ == "__main__":
    main()
