# OpenPI exposes no public setter for restoring the dataloader iterator.
# ruff: noqa: SLF001
"""Resume the exact seed43 recipe, preserving the random sampler offset."""

import dataclasses
import itertools
from pathlib import Path
import sys


class SkipConsumed:
    def __init__(self, sampler, count):
        self.sampler = sampler
        self.count = count

    def __iter__(self):
        count = min(self.count, len(self.sampler))
        self.count -= count
        yield from itertools.islice(iter(self.sampler), count, None)

    def __len__(self):
        return max(0, len(self.sampler) - self.count)


def resume_loader(old, start):
    import torch

    assert old.num_workers == 0
    assert old.drop_last
    assert old.batch_size == 4
    assert old.generator is old.sampler.generator
    assert old.generator.initial_seed() == 43
    return torch.utils.data.DataLoader(
        old.dataset,
        batch_sampler=SkipConsumed(old.batch_sampler, start),
        collate_fn=old.collate_fn,
        generator=old.generator,
        num_workers=0,
    )


def main():
    from openpi.training import config as configs
    from scripts import train

    start, target = map(int, sys.argv[1:3])
    assert 5000 <= start < target <= 30000
    name = "pi0_libero_goal_verified_r3"
    cfg = configs.get_config(name)
    cfg = dataclasses.replace(
        cfg,
        data=dataclasses.replace(
            cfg.data,
            base_config=dataclasses.replace(
                cfg.data.base_config, verified_pair_dataset_path="/root/autodl-tmp/datasets/verified_initial_pairs_v2"
            ),
        ),
        weight_loader=dataclasses.replace(
            cfg.weight_loader, params_path="/root/autodl-tmp/cache/openpi/openpi-assets/checkpoints/pi0_base/params"
        ),
        fsdp_devices=1,
        batch_size=4,
        seed=43,
        num_workers=0,
        num_train_steps=target,
        exp_name=f"autodl_r3_s43_to_{target}_1217",
        checkpoint_base_dir="/root/autodl-tmp/checkpoints",
        save_interval=1000,
        keep_period=30000,
        log_interval=1,
        resume=True,
        overwrite=False,
        wandb_enabled=True,
    )
    assert cfg.model.verified_triplet_training
    assert cfg.model.consistency_loss_weight == 1
    assert cfg.model.differential_loss_weight == 0.1
    assert cfg.lr_schedule.decay_steps == 30000
    assert not cfg.model.language_cross_attention
    assert cfg.model.visual_query_count == 0
    assert max(int(p.name) for p in cfg.checkpoint_dir.iterdir() if p.name.isdigit()) == start - 1
    run = Path(__file__).resolve().parent / str(target)
    (run / "train_config.txt").write_text(repr(cfg))
    original = train._data_loader.create_data_loader

    def offset(*args, **kw):
        loader = original(*args, **kw)
        src = loader._data_loader
        print("RESUME_SAMPLER", len(src.torch_loader.dataset), start, flush=True)
        src._data_loader = resume_loader(src.torch_loader, start)
        return loader

    train._data_loader.create_data_loader = offset
    restore = train._checkpoints.restore_state

    def checked_restore(*args, **kw):
        state = restore(*args, **kw)
        if int(state.step) != start:
            raise ValueError("unexpected optimizer step")
        print("RESTORED_STEP", int(state.step), flush=True)
        return state

    train._checkpoints.restore_state = checked_restore
    train.main(cfg)


if __name__ == "__main__":
    main()
