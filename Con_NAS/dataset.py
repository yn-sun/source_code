from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

AXIAL_LAYERS = 16
CORE_SIZE = 15
STATE_NAMES = ("BOC", "MOC", "EOC")
STATE_TO_ID = {name: i for i, name in enumerate(STATE_NAMES)}
STATE_ALIASES = {"BOL": 0, "MOL": 1, "EOL": 2, "BOC": 0, "MOC": 1, "EOC": 2}

VALID_POSITION_MASK = np.array([
    [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
], dtype=np.float32)
assert int(VALID_POSITION_MASK.sum()) == 177


def state_to_id(value: Any) -> int:
    """将BOC/MOC/EOC整数转换为状态编号0/1/2"""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        key = value.strip().upper()
        if key in STATE_ALIASES:
            return STATE_ALIASES[key]
        if key.isdigit():
            value = int(key)
        else:
            raise ValueError(f"Unknown reactor state: {value!r}")
    index = int(value)
    if index not in (0, 1, 2):
        raise ValueError(f"State must be 0/1/2, got {index}")
    return index


def _first_key(mapping: Mapping[str, Any], names: Sequence[str], required: bool = True) -> str | None:
    for name in names:
        if name in mapping:
            return name
    if required:
        raise KeyError(f"Missing field; expected one of {tuple(names)}; got {tuple(mapping.keys())}")
    return None


def _power_3d(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape == (16, 15, 15):
        return array
    if array.shape == (15, 15, 16):
        return array.transpose(2, 0, 1)
    raise ValueError(f"Power must have shape (16,15,15) or (15,15,16), got {array.shape}")


def _radial(value: Any, name: str, dtype: np.dtype = np.float32) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.shape != (15, 15):
        raise ValueError(f"{name} must have shape (15,15), got {array.shape}")
    return array


def _expand_record(record: Mapping[str, Any], fallback_id: int) -> list[dict[str, Any]]:
    """将包含三种状态的一个方案展开为样本"""
    material_key = _first_key(record, ("materials", "fuel_type", "fuel_types", "type_id"))
    target_key = _first_key(record, ("power", "target", "neutronic_parameter", "Y", "y"))
    burn_key = _first_key(record, ("init_burn", "burnup", "B"))
    use_key = _first_key(record, ("new_or_old", "used_times", "use_count"), required=False)
    rod_key = _first_key(record, ("control_rod", "rod_map", "control_rods"), required=False)
    materials = _radial(record[material_key], material_key, np.int64)
    burn = _radial(record[burn_key], burn_key, np.float32)
    uses = _radial(record[use_key], use_key, np.float32) if use_key else np.zeros((15, 15), np.float32)
    rods = _radial(record[rod_key], rod_key, np.float32) if rod_key else None
    power = np.asarray(record[target_key], dtype=np.float32)
    scheme_id = str(record.get("scheme_id", record.get("id", fallback_id)))

    if power.ndim == 3:
        if "state" not in record and "c" not in record:
            raise ValueError(f"Sample {scheme_id} has one power volume but no state/c field")
        samples = [{
            "scheme_id": scheme_id,
            "state": state_to_id(record.get("state", record.get("c"))),
            "materials": materials,
            "init_burn": burn,
            "new_or_old": uses,
            "power": _power_3d(power),
        }]
        if rods is not None:
            samples[0]["control_rod"] = rods
        return samples

    if power.ndim == 4 and power.shape[0] == 3:
        samples = []
        for state in range(3):
            sample = {
                "scheme_id": scheme_id,
                "state": state,
                "materials": materials.copy(),
                "init_burn": burn.copy(),
                "new_or_old": uses.copy(),
                "power": _power_3d(power[state]),
            }
            if rods is not None:
                sample["control_rod"] = rods.copy()
            samples.append(sample)
        return samples
    raise ValueError(f"Record {scheme_id}: expected power with 3 or 4 dimensions, got {power.shape}")


def load_reactor_records(path: str | Path) -> list[dict[str, Any]]:
    """读取样本主导或方案主导的NPZ"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        material_key = _first_key(arrays, ("materials", "fuel_type", "fuel_types", "type_id"))
        count = len(arrays[material_key])
        records = []
        for i in range(count):
            record: dict[str, Any] = {}
            for key, values in arrays.items():
                if len(values) == count:
                    record[key] = values[i]
                else:
                    record[key] = values
            records.append(record)
    elif path.suffix.lower() in (".pkl", ".pickle"):
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        if isinstance(payload, Mapping):
            payload = payload.get("data", payload.get("records", payload))
        if not isinstance(payload, Sequence):
            raise TypeError("Pickle must contain a list/sequence of sample dictionaries")
        records = list(payload)
    else:
        raise ValueError("Only .npz, .pkl and .pickle datasets are supported")

    samples: list[dict[str, Any]] = []
    for i, record in enumerate(records):
        samples.extend(_expand_record(record, i))
    if not samples:
        raise ValueError("Dataset contains no samples")
    return samples


def split_records_by_scheme(
    records: Sequence[Mapping[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """按scheme_id分组划分，防止同一方案的BOC/MOC/EOC样本跨集合泄漏"""
    if min(train_ratio, val_ratio, test_ratio) < 0 or not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must be nonnegative and sum to one")
    scheme_ids = sorted({str(record["scheme_id"]) for record in records})
    rng = np.random.default_rng(seed)
    rng.shuffle(scheme_ids)
    n = len(scheme_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    # 对样本极少的真实数据，尽可能保证请求的每个数据子集都非空。
    if n >= 3 and train_ratio > 0 and val_ratio > 0 and test_ratio > 0:
        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))
    train_ids = set(scheme_ids[:n_train])
    val_ids = set(scheme_ids[n_train:n_train + n_val])
    test_ids = set(scheme_ids[n_train + n_val:])
    result = []
    for selected in (train_ids, val_ids, test_ids):
        result.append([dict(r) for r in records if str(r["scheme_id"]) in selected])
    return result[0], result[1], result[2]


@dataclass
class NormalizationStats:
    burn_min: float
    burn_max: float
    material_to_index: dict[str, int]

    @classmethod
    def fit(cls, records: Iterable[Mapping[str, Any]], material_to_index: Mapping[Any, int] | None = None):
        records = list(records)
        burn_values = []
        unique_materials: set[int] = set()
        for record in records:
            burn = np.asarray(record["init_burn"], dtype=np.float32)
            burn_values.append(burn[VALID_POSITION_MASK.astype(bool)])
            unique_materials.update(int(v) for v in np.unique(record["materials"]) if int(v) != 0)
        burn_all = np.concatenate(burn_values)
        if material_to_index is None:
            if unique_materials == {1, 2, 3}:
                mapping = {1: 0, 2: 1, 3: 2}
            elif len(unique_materials) == 3:
                mapping = {value: i for i, value in enumerate(sorted(unique_materials))}
            else:
                raise ValueError(
                    "Paper encoding needs exactly three nonzero fuel types; "
                    f"found {sorted(unique_materials)}. Supply an explicit material_to_index mapping."
                )
        else:
            mapping = {int(k): int(v) for k, v in material_to_index.items()}
            if sorted(mapping.values()) != [0, 1, 2]:
                raise ValueError("material_to_index values must be exactly 0, 1, 2")
        return cls(float(burn_all.min()), float(burn_all.max()), {str(k): int(v) for k, v in mapping.items()})

    def to_dict(self) -> dict[str, Any]:
        return {"burn_min": self.burn_min, "burn_max": self.burn_max, "material_to_index": self.material_to_index}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]):
        return cls(float(payload["burn_min"]), float(payload["burn_max"]), dict(payload["material_to_index"]))

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class ReactorCoreDataset(Dataset):
    """编码径向属性，并将其复制到十六个轴向层"""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        stats: NormalizationStats | None = None,
        include_control_rod: bool = False,
    ):
        self.records = [dict(record) for record in records]
        self.stats = stats or NormalizationStats.fit(self.records)
        self.include_control_rod = include_control_rod
        if include_control_rod:
            missing = [r["scheme_id"] for r in self.records if "control_rod" not in r]
            if missing:
                raise ValueError(f"Transient experiment requires control_rod maps; missing in schemes {missing[:5]}")

    def __len__(self):
        return len(self.records)

    def _encode(self, record: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        materials = _radial(record["materials"], "materials", np.int64)
        burn = _radial(record["init_burn"], "init_burn", np.float32) * VALID_POSITION_MASK
        uses = _radial(record.get("new_or_old", np.zeros((15, 15))), "new_or_old", np.float32) * VALID_POSITION_MASK
        target = _power_3d(record["power"]) * VALID_POSITION_MASK[None, :, :]

        one_hot = np.zeros((3, 15, 15), dtype=np.float32)
        for raw_value, index in self.stats.material_to_index.items():
            one_hot[int(index)][materials == int(raw_value)] = 1.0
        unknown = (materials != 0) & (one_hot.sum(axis=0) == 0)
        if unknown.any():
            values = np.unique(materials[unknown]).tolist()
            raise ValueError(f"Unmapped material codes {values}; update normalization_stats.json")
        denominator = max(self.stats.burn_max - self.stats.burn_min, 1e-12)
        burn = ((burn - self.stats.burn_min) / denominator) * VALID_POSITION_MASK
        channels = [one_hot, burn[None, :, :].astype(np.float32), uses[None, :, :].astype(np.float32)]
        if self.include_control_rod:
            rods = _radial(record["control_rod"], "control_rod", np.float32) * VALID_POSITION_MASK
            channels.append(rods[None, :, :])
        radial = np.concatenate(channels, axis=0)
        x = np.repeat(radial[:, None, :, :], AXIAL_LAYERS, axis=1)
        mask = np.repeat(VALID_POSITION_MASK[None, None, :, :], AXIAL_LAYERS, axis=1)
        return x.astype(np.float32), target[None, :, :, :].astype(np.float32), state_to_id(record["state"]), mask.astype(np.float32)

    def __getitem__(self, item: int) -> dict[str, Any]:
        record = self.records[item]
        x, y, state, mask = self._encode(record)
        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "state": torch.tensor(state, dtype=torch.long),
            "mask": torch.from_numpy(mask),
            "scheme_id": str(record["scheme_id"]),
        }


def make_loaders(
    train: Dataset,
    val: Dataset,
    test: Dataset,
    batch_size: int = 4,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=torch.cuda.is_available(), generator=generator)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=torch.cuda.is_available())
    return train_loader, val_loader, test_loader


def prepare_data(
    path: str | Path,
    batch_size: int = 4,
    num_workers: int = 0,
    seed: int = 42,
    include_control_rod: bool = False,
    output_dir: str | Path | None = None,
):
    records = load_reactor_records(path)
    train_records, val_records, test_records = split_records_by_scheme(records, seed=seed)
    stats = NormalizationStats.fit(train_records)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stats.save(output_dir / "normalization_stats.json")
    datasets = [ReactorCoreDataset(part, stats, include_control_rod) for part in (train_records, val_records, test_records)]
    loaders = make_loaders(*datasets, batch_size=batch_size, num_workers=num_workers, seed=seed)
    return datasets, loaders, stats


def save_records_npz(records: Sequence[Mapping[str, Any]], path: str | Path):
    """按照公开NPZ字段约定保存样本主导的记录"""
    records = list(records)
    payload: dict[str, Any] = {
        "materials": np.stack([r["materials"] for r in records]),
        "init_burn": np.stack([r["init_burn"] for r in records]),
        "new_or_old": np.stack([r["new_or_old"] for r in records]),
        "power": np.stack([r["power"] for r in records]),
        "state": np.asarray([r["state"] for r in records], dtype=np.int64),
        "scheme_id": np.asarray([str(r["scheme_id"]) for r in records]),
    }
    if all("control_rod" in r for r in records):
        payload["control_rod"] = np.stack([r["control_rod"] for r in records])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def main():
    parser = argparse.ArgumentParser(description="构建并检查数据集")
    parser.add_argument("--data", required=True, help="真实.npz/.pkl数据集路径")
    parser.add_argument("--transient", action="store_true", help="读取控制棒作为第六输入通道")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", default="results/dataset_check")
    args = parser.parse_args()
    datasets, loaders, stats = prepare_data(args.data, batch_size=args.batch_size,
                                           include_control_rod=args.transient, output_dir=args.output_dir)
    print("Normalization:", stats.to_dict())
    for name, dataset, loader in zip(("train", "val", "test"), datasets, loaders):
        sample = dataset[0]
        print(f"{name}: schemes={len({r['scheme_id'] for r in dataset.records})}, samples={len(dataset)}, "
              f"batches={len(loader)}, x={tuple(sample['x'].shape)}, y={tuple(sample['y'].shape)}")


if __name__ == "__main__":
    main()
