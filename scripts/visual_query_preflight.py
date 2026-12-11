"""Real paired-data audit; optionally restore the smoke checkpoint and sample."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from openpi.training import config as config_lib
from openpi.training import data_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="pi0_libero_goal_paired_fm_visual_query")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    config = config_lib.get_config(args.config)
    reference = config_lib.get_config("pi0_libero_goal_lora_para_aug")
    assert config.data == reference.data
    dc = config.data.create(config.assets_dirs, config.model)
    dataset = data_loader.transform_dataset(data_loader.create_torch_dataset(dc, 10, config.model), dc)
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        row = dataset[index]
        assert row["actions"].shape == (10, 32)
        assert np.isfinite(row["actions"]).all()
        assert row["tokenized_prompt_alt"].shape == row["tokenized_prompt"].shape
        assert np.any(row["tokenized_prompt_alt"] != row["tokenized_prompt"])
    record = {"config": args.config, "samples": len(dataset), "same_data_as_e02": True, "checkpoint": str(args.checkpoint)}
    observation = model_lib.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], row))
    if args.checkpoint:
        model = config.model.load(model_lib.restore_params(args.checkpoint / "params", dtype=jnp.bfloat16))
        sample = nnx_utils.module_jit(model.sample_actions)
        actions = np.asarray(sample(jax.random.key(7), observation, num_steps=10))
        assert actions.shape == (1, 10, 32)
        assert np.isfinite(actions).all()
        record["inference_shape"] = list(actions.shape)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
