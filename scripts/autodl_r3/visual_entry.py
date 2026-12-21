# OpenPI has no public API for restoring its data-loader iterator.
# ruff: noqa: SLF001
"""Cloud R3 plus instruction-conditioned visual queries: fresh smoke/train/infer."""

import argparse
import dataclasses
import json
from pathlib import Path

CONFIG = "pi0_libero_goal_r3_visual_query"
ROOT = Path("/root/autodl-tmp")
RUNTIME = ROOT / "artifacts/r3_visual_query_s43_1220"


def build_config(steps, smoke, *, query=True, differential_weight=0.1, exp_prefix="visual_query_r3_seed43"):
    from openpi.training import config

    base = config.get_config("pi0_libero_goal_verified_r3")
    cfg = config.get_config(CONFIG) if query else base
    assert base.data == cfg.data
    assert base.optimizer == cfg.optimizer
    assert base.lr_schedule == cfg.lr_schedule
    assert dataclasses.replace(base.model, visual_query_count=4 if query else 0) == cfg.model
    cfg = dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, differential_loss_weight=differential_weight),
        data=dataclasses.replace(
            cfg.data,
            base_config=dataclasses.replace(
                cfg.data.base_config, verified_pair_dataset_path=str(ROOT / "datasets/verified_initial_pairs_v2")
            ),
        ),
        weight_loader=dataclasses.replace(
            cfg.weight_loader, params_path=str(ROOT / "cache/openpi/openpi-assets/checkpoints/pi0_base/params")
        ),
        fsdp_devices=1,
        batch_size=4,
        seed=43,
        num_workers=0,
        num_train_steps=steps,
        exp_name=exp_prefix + ("_smoke20" if smoke else "_30k"),
        checkpoint_base_dir=str(ROOT / "checkpoints"),
        save_interval=20 if smoke else 1000,
        keep_period=30000,
        log_interval=1,
        overwrite=False,
        wandb_enabled=not smoke,
    )
    assert cfg.model.visual_query_count == (4 if query else 0)
    assert cfg.model.visual_query_condition_on_text
    assert cfg.model.verified_triplet_training
    assert not cfg.model.language_cross_attention
    assert cfg.model.consistency_loss_weight == 1
    assert cfg.model.differential_loss_weight == differential_weight
    return cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "train", "infer"))
    parser.add_argument("--no-diff", action="store_true")
    parser.add_argument("--no-query", action="store_true")
    parser.add_argument("--exp-prefix", default="visual_query_r3_seed43")
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    args = parser.parse_args()
    smoke = args.mode != "train"
    cfg = build_config(
        20 if smoke else 30000,
        smoke,
        query=not args.no_query,
        differential_weight=0 if args.no_diff else 0.1,
        exp_prefix=args.exp_prefix,
    )
    runtime = args.runtime
    import jax

    if jax.default_backend() != "gpu":
        raise RuntimeError("real GPU required")
    if args.mode == "infer":
        import jax.numpy as jnp
        import numpy as np

        from openpi.models import model as model_lib
        from openpi.shared import nnx_utils
        from openpi.training import data_loader

        model = cfg.model.load(model_lib.restore_params(cfg.checkpoint_dir / "19/params", dtype=jnp.bfloat16))
        obs, _ = next(iter(data_loader.create_data_loader(cfg, shuffle=False)))
        sample = nnx_utils.module_jit(model.sample_actions)
        actions = np.asarray(sample(jax.random.key(7), obs, num_steps=10))
        if actions.shape != (4, 10, 32) or not np.isfinite(actions).all():
            raise RuntimeError("visual-query smoke inference failed")
        (runtime / "smoke_inference.json").write_text(json.dumps({"passed": True, "shape": list(actions.shape)}))
        print("SMOKE_INFERENCE_PASSED", actions.shape, flush=True)
        return
    from resume import resume_loader
    from scripts import train

    checkpoints = [
        p for p in cfg.checkpoint_dir.glob("[0-9]*") if p.is_dir() and (p / "_CHECKPOINT_METADATA").is_file()
    ]
    start = max((int(p.name) + 1 for p in checkpoints), default=0)
    if start:
        cfg = dataclasses.replace(cfg, resume=True)
        original = train._data_loader.create_data_loader

        def offset(*a, **kw):
            loader = original(*a, **kw)
            src = loader._data_loader
            src._data_loader = resume_loader(src.torch_loader, start)
            return loader

        train._data_loader.create_data_loader = offset
    (runtime / ("smoke_config.txt" if smoke else "train_config.txt")).write_text(repr(cfg))
    print("VISUAL_QUERY_TRAIN_START", start, "TARGET", cfg.num_train_steps, flush=True)
    train.main(cfg)


if __name__ == "__main__":
    main()
