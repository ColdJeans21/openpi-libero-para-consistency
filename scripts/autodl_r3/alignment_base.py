# Owned policy internals are inspected only to pin sampling and input transforms.
# ruff: noqa: SLF001
"""Compare cached pi0_base on identical observations; no checkpoint transfer."""

import argparse
import copy
import dataclasses
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from openpi.policies import policy_config
from openpi.training import checkpoints
from openpi.training import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if jax.default_backend() != "gpu":
        raise RuntimeError("matched inference probe requires an actual GPU")
    cloud = Path.cwd() == Path("/root/autodl-tmp/openpi")
    cache = Path("/root/autodl-tmp/cache") if cloud else Path.home() / ".cache"
    cfg = config.get_config("pi0_libero_goal_verified_r3")
    cfg = dataclasses.replace(
        cfg, model=dataclasses.replace(cfg.model, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m")
    )
    norm = checkpoints.load_norm_stats(Path("assets/pi0_libero_goal_lora_canonical"), "physical-intelligence/libero")
    policy = policy_config.create_trained_policy(
        cfg, cache / "openpi/openpi-assets/checkpoints/pi0_base", norm_stats=norm
    )
    output = {
        "devices": str(jax.devices()),
        "precision": str(jax.config.jax_default_matmul_precision),
        "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        "rows": [],
    }
    with np.load(args.fixture, allow_pickle=False) as fixture:
        for i, metadata in enumerate(json.loads(str(fixture["metadata"]))):
            obs = {
                key: fixture[f"{i}/{key}"]
                for key in ("observation/image", "observation/wrist_image", "observation/state")
            }
            noise = fixture[f"{i}/noise"]
            for kind in ("canonical", "paraphrase"):
                inputs = {**obs, "prompt": metadata[kind]}
                transformed = policy._input_transform(copy.deepcopy(inputs))
                fingerprints = jax.tree.map(lambda x: hashlib.sha256(np.asarray(x).tobytes()).hexdigest(), transformed)
                row = {"case": i, "instruction": metadata[kind], "kind": kind, "input_sha256": fingerprints}
                for steps in (1, 10):
                    policy._sample_kwargs["num_steps"] = steps
                    actions = np.asarray(policy.infer(copy.deepcopy(inputs), noise=noise)["actions"])
                    if actions.shape != (10, 7) or not np.isfinite(actions).all():
                        raise RuntimeError("nonfinite or incorrect action shape")
                    row[f"steps_{steps}"] = actions.tolist()
                output["rows"].append(row)
                print("fixed case complete", i, kind, flush=True)
    args.output.write_text(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
