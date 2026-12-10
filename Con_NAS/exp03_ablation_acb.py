from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import STATE_NAMES, state_to_id
from experiment_common import add_experiment_arguments, model_config, prepare_experiment, run_nas
from model import count_parameters
from train import save_json
from validate import evaluate_discrete_by_state


def choose_scheme(dataset, state_id: int, sample_index: int) -> str:
    schemes = sorted({str(record["scheme_id"]) for record in dataset.records
                      if state_to_id(record["state"]) == state_id})
    if not schemes:
        raise ValueError(f"Test dataset contains no {STATE_NAMES[state_id]} sample")
    if sample_index < 0 or sample_index >= len(schemes):
        raise IndexError(f"--sample-index must be in [0,{len(schemes) - 1}]")
    return schemes[sample_index]


def select_prediction(arrays, scheme_id: str, state_id: int):
    matches = [index for index, (scheme, state) in enumerate(zip(arrays["scheme_id"], arrays["state"]))
               if str(scheme) == scheme_id and int(state) == state_id]
    if not matches:
        raise ValueError(f"No prediction found for scheme={scheme_id}, state={STATE_NAMES[state_id]}")
    index = matches[0]
    return arrays["prediction"][index, 0], arrays["target"][index, 0]


def summary_row(display_name, candidates, supernet, exported, metrics):
    discrete_parameters = np.mean([item["parameter_count"]["trainable"]
                                   for item in exported["architectures"].values()])
    row = {
        "model": display_name,
        "candidate_ops": ",".join(candidates),
        "parameters": int(round(discrete_parameters)),
        "supernet_parameters": count_parameters(supernet)["trainable"],
        "test_mse": metrics["overall"]["mse"],
        "test_mae": metrics["overall"]["mae"],
        "test_mse_valid": metrics["overall"]["mse_valid"],
        "test_mae_valid": metrics["overall"]["mae_valid"],
    }
    for state in STATE_NAMES:
        for metric in ("mse", "mae", "mse_valid", "mae_valid"):
            row[f"{state}_{metric}"] = metrics["per_state"][state][metric]
    return row


def main(default_state="EOC", default_output="results/exp03_ablation_acb"):
    """综合入口和三个状态独立入口共用的实验函数"""
    parser = argparse.ArgumentParser(description=__doc__)
    add_experiment_arguments(parser, default_output)
    parser.add_argument("--state", choices=STATE_NAMES, default=default_state,
                        help="可视化的状态")
    args = parser.parse_args()
    device, datasets, loaders, _ = prepare_experiment(args)
    output_dir = Path(args.output_dir)
    state_id = state_to_id(args.state)
    scheme_id = choose_scheme(datasets[2], state_id, args.sample_index)
    variants = (
        ("without_acb", "Without ACB", ("conv3d", "gab")),
        ("full", "Ours", ("conv3d", "acb", "gab")),
    )
    selected, sample_metrics, rows = {}, {}, []
    target = None

    for run_name, display_name, candidates in variants:
        run_dir = output_dir / run_name
        config = model_config(args, "nas", in_channels=5, candidate_ops=candidates)
        supernet, exported = run_nas(config, loaders, run_dir, args, device)
        # 遍历完整测试集，避免批次数量限制导致选定样本被截断
        metrics, arrays = evaluate_discrete_by_state(
            exported["models"], datasets[2], args.batch_size, device,
            max_batches=None, return_predictions=True,
        )
        save_json(metrics, run_dir / "test_metrics.json")
        rows.append(summary_row(display_name, candidates, supernet, exported, metrics))
        prediction, current_target = select_prediction(arrays, scheme_id, state_id)
        selected[run_name] = prediction
        if target is None:
            target = current_target
        elif not np.allclose(target, current_target):
            raise RuntimeError("Ground-truth arrays differ between ablation runs")
        sample_metrics[run_name] = {
            "display_name": display_name,
            "mse": float(np.mean((prediction - target) ** 2)),
            "mae": float(np.mean(np.abs(prediction - target))),
        }
        save_json(rows, output_dir / "summary.json")

    np.savez_compressed(
        output_dir / "figure5_predictions.npz",
        target=target,
        without_acb=selected["without_acb"],
        full_model=selected["full"],
        state=args.state,
        scheme_id=scheme_id,
    )
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json({"state": args.state, "scheme_id": scheme_id, "models": sample_metrics},
              output_dir / "sample_metrics.json")
    print(f"Experiment 3 complete for scheme {scheme_id}: {output_dir}")


if __name__ == "__main__":
    main()
