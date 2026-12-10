"""模型验证、分状态指标计算、检查点加载和预测结果导出。"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import STATE_NAMES, ReactorCoreDataset, prepare_data
from model import build_model, count_parameters


def _new_accumulator():
    return {"sse": 0.0, "sae": 0.0, "sse_valid": 0.0, "sae_valid": 0.0,
            "count": 0, "valid_count": 0, "samples": 0}


def _update(accumulator, prediction, target, mask):
    error = prediction.double() - target.double()
    mask = mask.double()
    accumulator["sse"] += error.square().sum().item()
    accumulator["sae"] += error.abs().sum().item()
    accumulator["sse_valid"] += (error.square() * mask).sum().item()
    accumulator["sae_valid"] += (error.abs() * mask).sum().item()
    accumulator["count"] += error.numel()
    accumulator["valid_count"] += int(mask.sum().item())
    accumulator["samples"] += target.shape[0]


def _finalize(accumulator):
    return {
        "mse": accumulator["sse"] / max(accumulator["count"], 1),
        "mae": accumulator["sae"] / max(accumulator["count"], 1),
        "mse_valid": accumulator["sse_valid"] / max(accumulator["valid_count"], 1),
        "mae_valid": accumulator["sae_valid"] / max(accumulator["valid_count"], 1),
        "num_voxels": int(accumulator["count"]),
        "num_valid_voxels": int(accumulator["valid_count"]),
        "num_samples": int(accumulator["samples"]),
    }


def evaluate(model, loader, device="cpu", max_batches: int | None = None,
             return_predictions: bool = False):
    """计算完整网格上的论文指标，以及仅统计有效燃料位置的辅助指标。"""
    device = torch.device(device)
    model.eval()
    overall = _new_accumulator()
    per_state = {name: _new_accumulator() for name in STATE_NAMES}
    saved = {"prediction": [], "target": [], "state": [], "scheme_id": []}
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if max_batches is not None and max_batches > 0 and index >= max_batches:
                break
            x = batch["x"].to(device, non_blocking=True)
            target = batch["y"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            prediction = model(x, state)
            _update(overall, prediction, target, mask)
            for state_id, name in enumerate(STATE_NAMES):
                selected = state == state_id
                if selected.any():
                    _update(per_state[name], prediction[selected], target[selected], mask[selected])
            if return_predictions:
                saved["prediction"].append(prediction.float().cpu().numpy())
                saved["target"].append(target.float().cpu().numpy())
                saved["state"].append(state.cpu().numpy())
                saved["scheme_id"].extend(list(batch["scheme_id"]))
    metrics = {"overall": _finalize(overall),
               "per_state": {name: _finalize(per_state[name]) for name in STATE_NAMES}}
    if not return_predictions:
        return metrics
    arrays = {key: np.concatenate(value, axis=0) for key, value in saved.items() if key != "scheme_id"}
    arrays["scheme_id"] = np.asarray(saved["scheme_id"])
    return metrics, arrays


def combine_state_metrics(state_metrics: Mapping[str, Mapping[str, Any]]):
    overall = _new_accumulator()
    per_state = {}
    for name in STATE_NAMES:
        metrics = state_metrics[name]
        count = metrics["num_voxels"]
        valid_count = metrics["num_valid_voxels"]
        overall["sse"] += metrics["mse"] * count
        overall["sae"] += metrics["mae"] * count
        overall["sse_valid"] += metrics["mse_valid"] * valid_count
        overall["sae_valid"] += metrics["mae_valid"] * valid_count
        overall["count"] += count
        overall["valid_count"] += valid_count
        overall["samples"] += metrics["num_samples"]
        per_state[name] = dict(metrics)
    return {"overall": _finalize(overall), "per_state": per_state}


def evaluate_discrete_by_state(discrete_models: Mapping[str, torch.nn.Module], dataset: ReactorCoreDataset,
                               batch_size: int = 4, device="cpu", max_batches: int | None = None,
                               return_predictions: bool = False):
    state_results = {}
    all_predictions = {"prediction": [], "target": [], "state": [], "scheme_id": []}
    for state_id, name in enumerate(STATE_NAMES):
        indices = [i for i, record in enumerate(dataset.records) if int(record["state"]) == state_id]
        if not indices:
            raise ValueError(f"Test dataset has no {name} samples")
        loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
        result = evaluate(discrete_models[name], loader, device, max_batches, return_predictions)
        if return_predictions:
            metrics, predictions = result
            for key in ("prediction", "target", "state"):
                all_predictions[key].append(predictions[key])
            all_predictions["scheme_id"].extend(predictions["scheme_id"].tolist())
        else:
            metrics = result
        state_results[name] = metrics["overall"]
    combined = combine_state_metrics(state_results)
    if not return_predictions:
        return combined
    arrays = {key: np.concatenate(value, axis=0) for key, value in all_predictions.items() if key != "scheme_id"}
    arrays["scheme_id"] = np.asarray(all_predictions["scheme_id"])
    return combined, arrays


def load_model_from_checkpoint(path: str | Path, device="cpu"):
    device = torch.device(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["model_config"]
    model = build_model(**config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint


def save_predictions(arrays: Mapping[str, np.ndarray], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def main():
    parser = argparse.ArgumentParser(description="Validate a trained reactor model")
    parser.add_argument("--data", help="Real .npz/.pkl dataset")
    parser.add_argument("--checkpoint", help="best.pt produced by train.py")
    parser.add_argument("--output-dir", default="results/validation")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--discrete", action="store_true", help="Evaluate NAS argmax model separately per state")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    if not args.data or not args.checkpoint:
        parser.error("--data and --checkpoint are required")
    from train import export_discrete_models, resolve_device, save_json
    device = resolve_device(args.device)
    model, checkpoint = load_model_from_checkpoint(args.checkpoint, device)
    in_channels = checkpoint["model_config"].get("in_channels", 5)
    datasets, loaders, _ = prepare_data(args.data, args.batch_size, args.num_workers, args.seed,
                                        include_control_rod=in_channels == 6, output_dir=args.output_dir)
    if args.discrete:
        if checkpoint["model_config"]["name"] != "nas":
            parser.error("--discrete only applies to a NAS checkpoint")
        exported = export_discrete_models(model, args.output_dir)
        result = evaluate_discrete_by_state(exported["models"], datasets[2], args.batch_size, device,
                                            args.max_batches, args.save_predictions)
    else:
        result = evaluate(model, loaders[2], device, args.max_batches, args.save_predictions)
    if args.save_predictions:
        metrics, predictions = result
        save_predictions(predictions, Path(args.output_dir) / "predictions.npz")
    else:
        metrics = result
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["parameter_count"] = count_parameters(model)
    save_json(metrics, Path(args.output_dir) / "metrics.json")
    print(metrics)


if __name__ == "__main__":
    main()
