from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_common import model_config, prepare_experiment, run_nas, run_static
from model import ALL_MODEL_NAMES, MODEL_DISPLAY_NAMES, count_parameters
from train import save_json
from validate import evaluate, evaluate_discrete_by_state


def elapsed_seconds(run_dir: Path):
    path = run_dir / "history.csv"
    if not path.is_file():
        return 0.0
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return float(rows[-1].get("elapsed_seconds", 0.0)) if rows else 0.0


def main(default_state=None, default_output="results/exp01_overall_comparison"):
    """综合入口和三个状态独立入口共用的实验函数"""
    parser = argparse.ArgumentParser(description=__doc__)
    from experiment_common import add_experiment_arguments
    from dataset import STATE_NAMES
    add_experiment_arguments(parser, default_output)
    parser.add_argument("--models", nargs="+", choices=ALL_MODEL_NAMES, default=list(ALL_MODEL_NAMES))
    parser.add_argument("--state", choices=STATE_NAMES, default=default_state,
                        help="额外输出指定状态的独立指标文件；不指定时仅输出综合结果")
    args = parser.parse_args()
    device, datasets, loaders, _ = prepare_experiment(args)
    output_dir = Path(args.output_dir)
    in_channels = 6 if args.transient else 5
    summary = []

    for name in args.models:
        run_dir = output_dir / name
        config = model_config(args, name, in_channels)
        if name == "nas":
            supernet, exported = run_nas(config, loaders, run_dir, args, device)
            metrics = evaluate_discrete_by_state(exported["models"], datasets[2], args.batch_size,
                                                 device, args.max_val_batches)
            parameter_value = sum(item["parameter_count"]["trainable"]
                                  for item in exported["architectures"].values()) / 3
            extra = {"supernet_parameters": count_parameters(supernet)["trainable"]}
        else:
            model = run_static(name, config, loaders, run_dir, args, device)
            metrics = evaluate(model, loaders[2], device, max_batches=args.max_val_batches)
            parameter_value = count_parameters(model)["trainable"]
            extra = {}
        save_json(metrics, run_dir / "test_metrics.json")
        row = {"model_id": name, "model": MODEL_DISPLAY_NAMES[name],
               "parameters": int(round(parameter_value)), "training_seconds": elapsed_seconds(run_dir), **extra}
        for state in ("BOC", "MOC", "EOC"):
            for metric in ("mse", "mae", "mse_valid", "mae_valid"):
                row[f"{state}_{metric}"] = metrics["per_state"][state][metric]
        row["test_mse"] = metrics["overall"]["mse"]
        row["test_mae"] = metrics["overall"]["mae"]
        summary.append(row)
        save_json(summary, output_dir / "summary.json")

    fieldnames = []
    for row in summary:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)

    if args.state:
        # 条件NAS联合使用三种状态
        state_rows = []
        for row in summary:
            state_row = {key: row[key] for key in
                         ("model_id", "model", "parameters", "training_seconds")}
            for metric in ("mse", "mae", "mse_valid", "mae_valid"):
                state_row[metric] = row[f"{args.state}_{metric}"]
            state_rows.append(state_row)
        state_path = output_dir / f"{args.state.lower()}_summary.csv"
        with state_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(state_rows[0]))
            writer.writeheader()
            writer.writerows(state_rows)
        save_json({"state": args.state, "results": state_rows},
                  output_dir / f"{args.state.lower()}_summary.json")
    print(f"实验一完成：{output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
