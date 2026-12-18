"""Inspect effective R3 settings and fixed dataset samples without loading weights."""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import platform

import numpy as np

PACKAGES = (
    "jax",
    "jaxlib",
    "flax",
    "optax",
    "orbax-checkpoint",
    "torch",
    "torchvision",
    "numpy",
    "scipy",
    "pillow",
    "pyarrow",
    "datasets",
    "lerobot",
    "mujoco",
    "robosuite",
    "numba",
    "nvidia-cuda-runtime-cu12",
    "jax-cuda12-plugin",
    "jax-cuda12-pjrt",
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def versions():
    result = {}
    for name in PACKAGES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": result}


def leaf(value):
    a = np.asarray(value)
    if a.dtype.kind in "OUS":
        return {"text": a.tolist()}
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }


def tree(value):
    return {key: tree(item) if isinstance(item, dict) else leaf(item) for key, item in value.items()}


def collect(*, samples=False):
    from openpi.training import config

    root = Path.cwd()
    cloud = root == Path("/root/autodl-tmp/openpi")
    cfg = config.get_config("pi0_libero_goal_verified_r3")
    data_root = (
        "/root/autodl-tmp/datasets/verified_initial_pairs_v2"
        if cloud
        else "/data/openpi_triplets/verified_initial_pairs_v2"
    )
    cfg = dataclasses.replace(
        cfg,
        data=dataclasses.replace(
            cfg.data, base_config=dataclasses.replace(cfg.data.base_config, verified_pair_dataset_path=data_root)
        ),
    )
    result = {
        "environment": versions(),
        "factory": {
            "model": dataclasses.asdict(cfg.model),
            "optimizer": dataclasses.asdict(cfg.optimizer),
            "lr_schedule": dataclasses.asdict(cfg.lr_schedule),
            "seed": cfg.seed,
            "batch_size": cfg.batch_size,
            "num_workers": cfg.num_workers,
            "fsdp_devices": cfg.fsdp_devices,
            "ema_decay": cfg.ema_decay,
            "freeze_filter": repr(cfg.freeze_filter),
        },
        "hashes": {},
    }
    paths = [
        "src/openpi/models/pi0.py",
        "src/openpi/models/pi0_config.py",
        "src/openpi/models/gemma.py",
        "src/openpi/training/config.py",
        "src/openpi/training/data_loader.py",
        "src/openpi/training/verified_pairs.py",
        "src/openpi/transforms.py",
        "scripts/train.py",
        "src/openpi/training/checkpoints.py",
        "src/openpi/policies/libero_policy.py",
        "src/openpi/policies/policy.py",
        "examples/libero_para/train_paraphrases_v1.json",
        "examples/libero_para/validation_subset_v1_seed7.json",
        "examples/libero_attention/manifest_v1.json",
        "assets/pi0_libero_goal_lora_canonical/physical-intelligence/libero/norm_stats.json",
    ]
    for name in paths:
        p = root / name
        result["hashes"][name] = sha(p) if p.exists() else None
    pairs = Path(data_root)
    manifest = json.loads((pairs / "manifest.json").read_text())
    result["verified_data"] = {
        "manifest": sha(pairs / "manifest.json"),
        "shards": {p: sha(pairs / p) for p in manifest["shards"]},
    }
    from lerobot.common.datasets import lerobot_dataset

    result["lerobot_dataset_source"] = sha(inspect.getsourcefile(lerobot_dataset))
    if samples:
        from openpi.training import data_loader
        from openpi.training.verified_pairs import MixedVerifiedPairs

        dc = cfg.data.create(cfg.assets_dirs, cfg.model)
        base = data_loader.transform_dataset(
            data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model), dc
        )
        mixed = MixedVerifiedPairs(base, data_root, dc)
        result["data_transform"] = {
            "use_quantile_norm": dc.use_quantile_norm,
            "extra_delta_transform": cfg.data.extra_delta_transform,
            "data_transforms": str(dc.data_transforms),
            "base_length": len(base),
            "mixed_length": len(mixed),
        }
        result["samples"] = {str(i): tree(mixed[i]) for i in (0, 1, 7, 8, 15, 1007)}
    return result


def differences(a, b, prefix=""):
    found = {}
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            found.update(differences(a.get(key), b.get(key), prefix + "/" + key))
    elif a != b:
        found[prefix] = {"local": a, "cloud": b}
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("versions", "collect", "compare"))
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    parser.add_argument("--cloud", type=Path)
    args = parser.parse_args()
    if args.action == "versions":
        data = versions()
    elif args.action == "collect":
        data = collect(samples=args.samples)
    else:
        data = differences(json.loads(args.local.read_text()), json.loads(args.cloud.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
