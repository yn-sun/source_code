"""静态基线和一阶条件DARTS的训练循环。

NAS默认参数来自论文：预热15轮、搜索50轮、初始权重学习率1.0、架构学习率
6e-4、权重衰减1e-3。论文未指明优化器，因此权重使用带动量0.9的SGD、架构
参数使用Adam，均为明确且可配置的实现选择。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataset import STATE_NAMES, prepare_data
from model import ALL_MODEL_NAMES, build_model, count_parameters


def set_seed(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def save_json(payload: Any, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(type(value).__name__)


def save_history(rows: list[Mapping[str, Any]], path: str | Path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def move_batch(batch: Mapping[str, Any], device: torch.device):
    return (batch["x"].to(device, non_blocking=True), batch["y"].to(device, non_blocking=True),
            batch["state"].to(device, non_blocking=True))


def _batches(loader, maximum: int | None):
    for index, batch in enumerate(loader):
        if maximum is not None and maximum > 0 and index >= maximum:
            break
        yield batch


def _autocast(device: torch.device, amp: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=amp and device.type == "cuda")


def save_checkpoint(path: str | Path, model: nn.Module, model_config: Mapping[str, Any],
                    epoch: int, metrics: Mapping[str, Any]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_state": model.state_dict(),
        "model_config": dict(model_config),
        "epoch": int(epoch),
        "metrics": dict(metrics),
        "parameter_count": count_parameters(model),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_training_checkpoint(path: str | Path, device: torch.device):
    return torch.load(path, map_location=device, weights_only=False)


def train_static_model(
    model: nn.Module,
    train_loader,
    val_loader,
    output_dir: str | Path,
    model_config: Mapping[str, Any],
    epochs: int = 50,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-3,
    device: torch.device | str = "cpu",
    grad_clip: float = 5.0,
    amp: bool = False,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
) -> list[dict[str, Any]]:
    """人工设计对比网络使用的监督训练流程。"""
    from validate import evaluate

    device = torch.device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history = []
    best_mse = math.inf
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, samples = 0.0, 0
        for batch in _batches(train_loader, max_train_batches):
            x, y, state = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp):
                prediction = model(x, state)
                loss = F.mse_loss(prediction, y)
            loss.backward()
            if grad_clip and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            loss_sum += float(loss.detach()) * x.shape[0]
            samples += x.shape[0]
        train_loss = loss_sum / max(samples, 1)
        val = evaluate(model, val_loader, device, max_batches=max_val_batches)
        row = {"epoch": epoch, "phase": "train", "train_loss": train_loss,
               "val_mse": val["overall"]["mse"], "val_mae": val["overall"]["mae"],
               "learning_rate": optimizer.param_groups[0]["lr"], "elapsed_seconds": time.time() - start}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if val["overall"]["mse"] < best_mse:
            best_mse = val["overall"]["mse"]
            save_checkpoint(output_dir / "best.pt", model, model_config, epoch, val)
        save_history(history, output_dir / "history.csv")
        save_checkpoint(output_dir / "last.pt", model, model_config, epoch, val)
    save_json({"history": history, "best_val_mse": best_mse}, output_dir / "training_summary.json")
    return history


def train_conditional_nas(
    model: nn.Module,
    train_loader,
    val_loader,
    output_dir: str | Path,
    model_config: Mapping[str, Any],
    warmup_epochs: int = 15,
    search_epochs: int = 50,
    weight_lr: float = 1.0,
    architecture_lr: float = 6e-4,
    weight_decay: float = 1e-3,
    momentum: float = 0.9,
    device: torch.device | str = "cpu",
    grad_clip: float = 5.0,
    amp: bool = False,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
) -> list[dict[str, Any]]:
    """先预热权重，再交替执行验证集架构更新和训练集权重更新。"""
    from validate import evaluate

    device = torch.device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    weight_parameters = list(model.weight_parameters())
    weight_optimizer = torch.optim.SGD(weight_parameters, lr=weight_lr, momentum=momentum,
                                       weight_decay=weight_decay)
    architecture_optimizer = torch.optim.Adam(model.architecture_parameters(), lr=architecture_lr,
                                               weight_decay=weight_decay)
    history = []
    best_mse = math.inf
    start = time.time()
    total_epochs = warmup_epochs + search_epochs
    model.set_architecture_trainable(False)

    for epoch in range(1, total_epochs + 1):
        searching = epoch > warmup_epochs
        model.train()
        loss_sum, samples = 0.0, 0
        validation_iterator = iter(val_loader)
        for batch in _batches(train_loader, max_train_batches):
            x, y, state = move_batch(batch, device)
            if searching:
                try:
                    val_batch = next(validation_iterator)
                except StopIteration:
                    validation_iterator = iter(val_loader)
                    val_batch = next(validation_iterator)
                x_val, y_val, state_val = move_batch(val_batch, device)
                # 架构参数更新阶段不累积模型权重梯度。
                for parameter in weight_parameters:
                    parameter.requires_grad_(False)
                model.set_architecture_trainable(True)
                architecture_optimizer.zero_grad(set_to_none=True)
                with _autocast(device, amp):
                    val_prediction = model(x_val, state_val)
                    architecture_loss = F.mse_loss(val_prediction, y_val)
                architecture_loss.backward()
                if grad_clip and grad_clip > 0:
                    nn.utils.clip_grad_norm_(list(model.architecture_parameters()), grad_clip)
                architecture_optimizer.step()
                for parameter in weight_parameters:
                    parameter.requires_grad_(True)
                model.set_architecture_trainable(False)

            weight_optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp):
                prediction = model(x, state)
                loss = F.mse_loss(prediction, y)
            loss.backward()
            if grad_clip and grad_clip > 0:
                nn.utils.clip_grad_norm_(weight_parameters, grad_clip)
            weight_optimizer.step()
            loss_sum += float(loss.detach()) * x.shape[0]
            samples += x.shape[0]

        train_loss = loss_sum / max(samples, 1)
        val = evaluate(model, val_loader, device, max_batches=max_val_batches)
        row = {"epoch": epoch, "phase": "search" if searching else "warmup", "train_loss": train_loss,
               "val_mse": val["overall"]["mse"], "val_mae": val["overall"]["mae"],
               "weight_lr": weight_optimizer.param_groups[0]["lr"],
               "architecture_lr": architecture_optimizer.param_groups[0]["lr"] if searching else 0.0,
               "elapsed_seconds": time.time() - start}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if val["overall"]["mse"] < best_mse:
            best_mse = val["overall"]["mse"]
            save_checkpoint(output_dir / "best.pt", model, model_config, epoch, val)
        save_history(history, output_dir / "history.csv")
        save_checkpoint(output_dir / "last.pt", model, model_config, epoch, val)
    model.set_architecture_trainable(True)
    save_json({"history": history, "best_val_mse": best_mse}, output_dir / "training_summary.json")
    return history


def export_discrete_models(model, output_dir: str | Path) -> dict[str, Any]:
    """分别对BOC/MOC/EOC的每个单元执行argmax，并保存权重和拓扑。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    architectures = {}
    discrete_models = {}
    for state, name in enumerate(STATE_NAMES):
        discrete = model.export_discrete(state)
        names, probabilities = model.selected_operations(state)
        architectures[name] = {
            "operations": names,
            "probabilities": probabilities.tolist(),
            "parameter_count": count_parameters(discrete),
            "checkpoint": f"discrete_{name}.pt",
        }
        torch.save({"model_state": discrete.state_dict(), "state": state,
                    "operation_names": names, "parameter_count": count_parameters(discrete)},
                   output_dir / f"discrete_{name}.pt")
        discrete_models[name] = discrete
    save_json(architectures, output_dir / "architectures.json")
    return {"architectures": architectures, "models": discrete_models}


def add_common_training_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--data", help="Real .npz/.pkl dataset")
    parser.add_argument("--output-dir", default="results/single_model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup-epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Default: 1e-3 for static models, 1.0 for NAS")
    parser.add_argument("--architecture-lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--control-rod", action="store_true")


def main():
    parser = argparse.ArgumentParser(description="Train one reactor power predictor")
    parser.add_argument("--model", choices=ALL_MODEL_NAMES, default="nas")
    add_common_training_arguments(parser)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    args = parser.parse_args()

    if not args.data:
        parser.error("必须通过--data提供真实数据集")
    set_seed(args.seed)
    device = resolve_device(args.device)
    datasets, loaders, _ = prepare_data(args.data, args.batch_size, args.num_workers, args.seed,
                                        args.control_rod, args.output_dir)
    in_channels = 6 if args.control_rod else 5
    config = {"name": args.model, "in_channels": in_channels}
    model = build_model(**config)
    print("Parameters:", count_parameters(model), "Device:", device)
    if args.model == "nas":
        history = train_conditional_nas(
            model, loaders[0], loaders[1], args.output_dir, config,
            warmup_epochs=args.warmup_epochs, search_epochs=args.epochs,
            weight_lr=args.learning_rate if args.learning_rate is not None else 1.0,
            architecture_lr=args.architecture_lr, weight_decay=args.weight_decay,
            device=device, amp=args.amp, max_train_batches=args.max_train_batches,
            max_val_batches=args.max_val_batches,
        )
    else:
        history = train_static_model(
            model, loaders[0], loaders[1], args.output_dir, config,
            epochs=args.epochs, learning_rate=args.learning_rate if args.learning_rate is not None else 1e-3,
            weight_decay=args.weight_decay, device=device, amp=args.amp,
            max_train_batches=args.max_train_batches, max_val_batches=args.max_val_batches,
        )
    print(f"Training complete: {len(history)} epochs; outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
