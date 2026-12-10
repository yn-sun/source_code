"""论文各实验共用的数据驱动可视化函数。"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import VALID_POSITION_MASK


def save_figure(fig, path: str | Path, also_pdf: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if also_pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def axial_profile(volume: np.ndarray) -> np.ndarray:
    """在严格的177个有效燃料位置上求各轴向层的平均功率。"""
    volume = np.asarray(volume).squeeze()
    if volume.shape != (16, 15, 15):
        raise ValueError(f"Expected (16,15,15), got {volume.shape}")
    return (volume * VALID_POSITION_MASK[None]).sum(axis=(1, 2)) / VALID_POSITION_MASK.sum()


def _draw_voxels(ax, volume: np.ndarray, title: str, vmin: float, vmax: float):
    volume = np.asarray(volume).squeeze()
    filled = VALID_POSITION_MASK[None].repeat(16, axis=0).astype(bool)
    normalized = np.clip((volume - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    colors = plt.get_cmap("inferno")(normalized)
    colors[..., 3] = 1.0
    ax.voxels(filled, facecolors=colors, edgecolor=(0, 0, 0, 0.12), linewidth=0.08)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("X", labelpad=-8)
    ax.set_ylabel("Y", labelpad=-8)
    ax.set_zlabel("Axial layer", labelpad=-5)
    ax.set_box_aspect((15, 15, 16))
    ax.view_init(elev=25, azim=38)
    ax.set_xticks([0, 7, 14])
    ax.set_yticks([0, 7, 14])
    ax.set_zticks([0, 7, 15])
    ax.tick_params(labelsize=7, pad=-3)


def plot_voxel_comparison(target: np.ndarray, predictions: Mapping[str, np.ndarray],
                          state: str, output_path: str | Path, also_pdf: bool = False):
    """使用真实预测结果复现论文图1和图3的版式。"""
    names = list(predictions)
    values = [target, *predictions.values()]
    vmin = min(float(v.min()) for v in values)
    vmax = max(float(v.max()) for v in values)
    fig = plt.figure(figsize=(16, 8))
    for index, name in enumerate(names):
        ax = fig.add_subplot(2, 4, index + 1, projection="3d")
        mse = float(np.mean((predictions[name] - target) ** 2))
        _draw_voxels(ax, predictions[name], f"{name}\nMSE={mse:.5f}", vmin, vmax)
    fig.suptitle(f"3D power-distribution prediction at {state}", fontsize=15)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.90, wspace=0.05, hspace=0.16)
    save_figure(fig, output_path, also_pdf)


def plot_axial_comparison(target: np.ndarray, predictions: Mapping[str, np.ndarray],
                          state: str, output_path: str | Path, also_pdf: bool = False):
    """复现论文图2和图4的轴向功率对比版式。"""
    names = list(predictions)
    truth = axial_profile(target)
    layers = np.arange(1, 17)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)
    for ax, name in zip(axes.flat, names):
        prediction = axial_profile(predictions[name])
        ax.plot(prediction, layers, "o-", color="red", lw=1.5, ms=4, label="Prediction")
        ax.plot(truth, layers, "s--", color="blue", lw=1.5, ms=4, label="True value")
        ax.fill_betweenx(layers, truth, prediction, where=prediction >= truth,
                         color="red", alpha=0.16, interpolate=True)
        ax.fill_betweenx(layers, truth, prediction, where=prediction < truth,
                         color="blue", alpha=0.16, interpolate=True)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Power")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="best")
    for ax in axes[:, 0]:
        ax.set_ylabel("Layer (bottom to top)")
    fig.suptitle(f"Axial power-distribution prediction at {state}", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, output_path, also_pdf)


def plot_acb_ablation(target: np.ndarray, without_acb: np.ndarray, full_model: np.ndarray,
                      output_path: str | Path, also_pdf: bool = False):
    """按照论文图5绘制两个体素面板和两个轴向功率面板。"""
    vmax = max(target.max(), without_acb.max(), full_model.max())
    vmin = min(target.min(), without_acb.min(), full_model.min())
    fig = plt.figure(figsize=(16, 8))
    for index, (volume, name) in enumerate(((without_acb, "Without ACB"), (full_model, "Ours"))):
        ax = fig.add_subplot(2, 2, index + 1, projection="3d")
        _draw_voxels(ax, volume, name, vmin, vmax)
    truth = axial_profile(target)
    layers = np.arange(1, 17)
    for index, (volume, name) in enumerate(((without_acb, "Without ACB"), (full_model, "Ours"))):
        ax = fig.add_subplot(2, 2, index + 3)
        prediction = axial_profile(volume)
        ax.plot(prediction, layers, "o-", color="red", label="Prediction")
        ax.plot(truth, layers, "s--", color="blue", label="True value")
        ax.fill_betweenx(layers, truth, prediction, color="purple", alpha=0.15)
        ax.set_title(name)
        ax.set_xlabel("Power")
        ax.set_ylabel("Axial layer")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    save_figure(fig, output_path, also_pdf)


def _draw_radial(ax, image: np.ndarray, title: str, cmap: str, vmin=None, vmax=None, rods=None):
    im = ax.imshow(image, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    if rods is not None:
        rows, cols = np.where(rods > 0)
        ax.scatter(cols, rows, facecolors="none", edgecolors="cyan", s=80, linewidths=1.2, label="Control rod")
        if len(rows):
            ax.legend(fontsize=7)
    return im


def plot_gab_ablation(target: np.ndarray, without_gab: np.ndarray, full_model: np.ndarray,
                      control_rods: np.ndarray, output_path: str | Path, axial_layer: int = 8,
                      also_pdf: bool = False):
    """绘制与论文图6对应的控制棒瞬态对比图。"""
    vmax = max(target.max(), without_gab.max(), full_model.max())
    vmin = min(target.min(), without_gab.min(), full_model.min())
    fig = plt.figure(figsize=(15, 9))
    for index, (volume, name) in enumerate(((without_gab, "Without GAB"), (full_model, "Ours"))):
        ax = fig.add_subplot(2, 3, index + 1, projection="3d")
        _draw_voxels(ax, volume, name, vmin, vmax)
    ax = fig.add_subplot(2, 3, 3, projection="3d")
    _draw_voxels(ax, target, "Ground truth", vmin, vmax)
    images = ((without_gab, "Without GAB"), (full_model, "Ours"), (target, "Ground truth"))
    for index, (volume, name) in enumerate(images):
        ax = fig.add_subplot(2, 3, index + 4)
        image = volume[axial_layer]
        im = _draw_radial(ax, image, f"{name} — layer {axial_layer + 1}", "inferno", vmin, vmax, control_rods)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save_figure(fig, output_path, also_pdf)


def plot_metric_comparison(summary_rows: Sequence[Mapping], output_path: str | Path, metric: str = "mse",
                           also_pdf: bool = False, states: Sequence[str] = ("BOC", "MOC", "EOC")):
    """绘制总体架构对比的分组柱状图，也可只绘制一种指定状态。"""
    names = [str(row["model"]) for row in summary_rows]
    states = tuple(states)
    values = np.asarray([[float(row[f"{state}_{metric}"]) for state in states] for row in summary_rows])
    x = np.arange(len(names))
    width = 0.75 / max(len(states), 1)
    fig, ax = plt.subplots(figsize=(max(12, len(names) * 0.9), 6))
    for index, state in enumerate(states):
        offset = (index - (len(states) - 1) / 2) * width
        ax.bar(x + offset, values[:, index], width, label=state)
    ax.set_xticks(x, names, rotation=40, ha="right")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"Architecture comparison — {metric.upper()}")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_path, also_pdf)


def plot_parameter_counts(summary_rows: Sequence[Mapping], output_path: str | Path, also_pdf: bool = False):
    names = [str(row["model"]) for row in summary_rows]
    counts = np.asarray([float(row["parameters"]) / 1000 for row in summary_rows])
    fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.8), 5))
    bars = ax.bar(names, counts, color="steelblue")
    ax.bar_label(bars, fmt="%.0fK", fontsize=8)
    ax.set_ylabel("Trainable parameters (thousands)")
    ax.set_title("Model parameter count")
    ax.tick_params(axis="x", rotation=40)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_path, also_pdf)


def read_history(path: str | Path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_training_histories(history_paths: Mapping[str, str | Path], output_path: str | Path,
                            also_pdf: bool = False):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, path in history_paths.items():
        rows = read_history(path)
        epochs = [int(row["epoch"]) for row in rows]
        axes[0].plot(epochs, [float(row["train_loss"]) for row in rows], label=name)
        axes[1].plot(epochs, [float(row["val_mse"]) for row in rows], label=name)
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation MSE")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, output_path, also_pdf)
