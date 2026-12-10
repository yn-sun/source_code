from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_common import add_experiment_arguments, prepare_experiment
from model import MODEL_DISPLAY_NAMES
from train import export_discrete_models, save_json
from validate import evaluate, evaluate_discrete_by_state, load_model_from_checkpoint

VISUAL_MODELS = ("vggnet", "resnet", "inception_resnet", "unet",
                 "resnet34_3d", "resnet50_3d", "unet_3d", "nas")


def select_sample(arrays, scheme_id: str, state_id: int):
    matches = [i for i, (scheme, state) in enumerate(zip(arrays["scheme_id"], arrays["state"]))
               if str(scheme) == scheme_id and int(state) == state_id]
    if not matches:
        raise ValueError(f"Prediction for scheme={scheme_id}, state={state_id} was not found; evaluate the full test set")
    index = matches[0]
    return arrays["prediction"][index, 0], arrays["target"][index, 0]


def main(default_state=None, default_output="results/exp02_visual_inspection",
         default_experiment_dir="results/exp01_overall_comparison"):
    """综合入口和三个状态独立入口共用的实验函数"""
    parser = argparse.ArgumentParser(description=__doc__)
    from dataset import STATE_NAMES, state_to_id
    add_experiment_arguments(parser, default_output)
    parser.add_argument("--experiment-dir", default=default_experiment_dir,
                        help="实验一检查点所在目录")
    parser.add_argument("--models", nargs="+", choices=VISUAL_MODELS, default=list(VISUAL_MODELS))
    parser.add_argument("--state", choices=STATE_NAMES, default=default_state,
                        help="只保存指定状态；综合入口默认保存BOC和EOC")
    args = parser.parse_args()
    device, datasets, loaders, _ = prepare_experiment(args)
    # 选定样本可能位于任意批次，视觉检查必须遍历完整测试集。
    args.max_val_batches = None
    experiment_dir = Path(args.experiment_dir)
    output_dir = Path(args.output_dir)
    state_ids = (state_to_id(args.state),) if args.state else (0, 2)
    schemes = sorted({str(record["scheme_id"]) for record in datasets[2].records})
    if args.sample_index < 0 or args.sample_index >= len(schemes):
        raise IndexError(f"--sample-index must be in [0,{len(schemes) - 1}]")
    scheme_id = schemes[args.sample_index]
    selected = {state_id: {} for state_id in state_ids}
    targets = {state_id: None for state_id in state_ids}
    metrics = {"scheme_id": scheme_id, "models": {}}

    for name in args.models:
        run_dir = experiment_dir / name
        checkpoint = run_dir / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing {checkpoint}; run Experiment 1 with --models including {name}")
        model, _ = load_model_from_checkpoint(checkpoint, device)
        if name == "nas":
            exported = export_discrete_models(model, run_dir)
            _, arrays = evaluate_discrete_by_state(exported["models"], datasets[2], args.batch_size,
                                                   device, return_predictions=True)
        else:
            _, arrays = evaluate(model, loaders[2], device, return_predictions=True)
        display = MODEL_DISPLAY_NAMES[name]
        metrics["models"][display] = {}
        for state_id in state_ids:
            prediction, target = select_sample(arrays, scheme_id, state_id)
            selected[state_id][display] = prediction
            if targets[state_id] is None:
                targets[state_id] = target
            elif not np.allclose(targets[state_id], target):
                raise RuntimeError("Ground-truth arrays differ between models")
            metrics["models"][display][state_id] = {
                "mse": float(np.mean((prediction - target) ** 2)),
                "mae": float(np.mean(np.abs(prediction - target))),
            }

    for state_id in state_ids:
        state_name = ("BOC", "MOC", "EOC")[state_id]
        names = list(selected[state_id])
        np.savez_compressed(output_dir / f"predictions_{state_name}.npz",
                            target=targets[state_id],
                            predictions=np.stack([selected[state_id][name] for name in names]),
                            model_names=np.asarray(names), state=state_name, scheme_id=scheme_id)
    save_json(metrics, output_dir / "sample_metrics.json")
    print(f"Experiment 2 complete for scheme {scheme_id}: {output_dir}")


if __name__ == "__main__":
    main()
