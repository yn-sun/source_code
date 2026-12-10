from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dataset import prepare_data
from model import build_model, count_parameters
from train import (export_discrete_models, resolve_device, save_json, set_seed,
                   train_conditional_nas, train_static_model)
from validate import evaluate, load_model_from_checkpoint


def add_experiment_arguments(parser: argparse.ArgumentParser, default_output: str, transient: bool = False):
    parser.add_argument("--data", help="Real .npz/.pkl dataset; transient study needs control_rod maps")
    parser.add_argument("--output-dir", default=default_output)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50, help="Static epochs or NAS post-warm-up search epochs")
    parser.add_argument("--warmup-epochs", type=int, default=15)
    parser.add_argument("--baseline-lr", type=float, default=1e-3)
    parser.add_argument("--weight-lr", type=float, default=1.0)
    parser.add_argument("--architecture-lr", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=32, help="Manual baseline width (paper does not specify)")
    parser.add_argument("--nas-channels", type=int, default=64, help="Supernet width (paper does not specify)")
    parser.add_argument("--nas-cells", type=int, default=8, help="Mixed-operation cells (paper does not specify)")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="Reuse existing best.pt instead of retraining")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.set_defaults(transient=transient)


def prepare_experiment(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.data:
        raise ValueError("必须通过--data提供数据集")
    set_seed(args.seed)
    device = resolve_device(args.device)
    datasets, loaders, stats = prepare_data(args.data, args.batch_size, args.num_workers, args.seed,
                                            args.transient, output_dir)
    save_json(vars(args), output_dir / "experiment_args.json")
    return device, datasets, loaders, stats


def model_config(args, name: str, in_channels: int, candidate_ops=("conv3d", "acb", "gab")):
    return {
        "name": name,
        "in_channels": in_channels,
        "width": args.width,
        "channels": args.nas_channels,
        "num_cells": args.nas_cells,
        "candidate_ops": tuple(candidate_ops),
        "state_embedding_dim": 8,
        "add_state_channel": True,
        "radial_kernel": 3,
        "axial_kernel": 5,
    }


def run_static(name: str, config, loaders, output_dir, args, device):
    output_dir = Path(output_dir)
    checkpoint = output_dir / "best.pt"
    if args.reuse and checkpoint.is_file():
        model, _ = load_model_from_checkpoint(checkpoint, device)
        return model
    model = build_model(**config)
    print(f"[{name}] parameters={count_parameters(model)}", flush=True)
    train_static_model(model, loaders[0], loaders[1], output_dir, config,
                       epochs=args.epochs, learning_rate=args.baseline_lr,
                       weight_decay=args.weight_decay, device=device, amp=args.amp,
                       max_train_batches=args.max_train_batches, max_val_batches=args.max_val_batches)
    model, _ = load_model_from_checkpoint(checkpoint, device)
    return model


def run_nas(config, loaders, output_dir, args, device):
    output_dir = Path(output_dir)
    checkpoint = output_dir / "best.pt"
    if args.reuse and checkpoint.is_file():
        model, _ = load_model_from_checkpoint(checkpoint, device)
    else:
        model = build_model(**config)
        print(f"[nas] parameters={count_parameters(model)}, candidates={config['candidate_ops']}", flush=True)
        train_conditional_nas(model, loaders[0], loaders[1], output_dir, config,
                              warmup_epochs=args.warmup_epochs, search_epochs=args.epochs,
                              weight_lr=args.weight_lr, architecture_lr=args.architecture_lr,
                              weight_decay=args.weight_decay, device=device, amp=args.amp,
                              max_train_batches=args.max_train_batches, max_val_batches=args.max_val_batches)
        model, _ = load_model_from_checkpoint(checkpoint, device)
    exported = export_discrete_models(model, output_dir)
    return model, exported


def evaluate_with_optional_predictions(model, loader, device, output_dir, args, save_predictions=False):
    result = evaluate(model, loader, device, max_batches=args.max_val_batches, return_predictions=save_predictions)
    if save_predictions:
        metrics, predictions = result
        return metrics, predictions
    return result
