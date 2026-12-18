"""Replay byte-identical training inputs through a specified saved policy."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(checkpoint):
    checkpoint = Path(checkpoint)
    if not (checkpoint / "params/manifest.ocdbt").is_file():
        raise ValueError("checkpoint parameters are not committed")
    files = [p for folder in ("params", "assets") for p in (checkpoint / folder).rglob("*") if p.is_file()]
    if any(p.is_symlink() for p in files):
        raise ValueError("reference checkpoint contains links")
    if not (checkpoint / "assets/physical-intelligence/libero/norm_stats.json").is_file():
        raise ValueError("missing reference normalization")
    return {str(p.relative_to(checkpoint)): digest(p) for p in sorted(files)}


def fixtures(output):
    from scripts.autodl_r3.probe import examples

    data = Path.home() / ".cache/huggingface/lerobot/physical-intelligence/libero"
    cases = list(itertools.islice(examples(data), 2))
    if len(cases) != 2:
        raise ValueError("need two fixed training observations")
    metadata, arrays = [], {}
    for index, (episode, frame, text, para, obs, actions) in enumerate(cases):
        metadata.append({"episode": episode, "frame": frame, "canonical": text, "paraphrase": para})
        for key, value in obs.items():
            arrays[f"{index}/{key}"] = value
        arrays[f"{index}/noise"] = np.random.default_rng(7 + episode).standard_normal((10, 32)).astype(np.float32)
        arrays[f"{index}/target"] = actions
    arrays["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(output, **arrays)


def probe(checkpoint, fixture, output):
    import jax

    import openpi.models.pi0 as pi0
    from openpi.policies import policy_config
    from openpi.training import config

    expected = os.environ.get("OPENPI_EXPECTED_SOURCE_ROOT")
    if expected and not Path(pi0.__file__).resolve().is_relative_to(Path(expected).resolve()):
        raise RuntimeError("policy import did not use the pinned source snapshot")

    cfg = config.get_config("pi0_libero_goal_verified_r3")
    policy = policy_config.create_trained_policy(cfg, checkpoint)
    rows = []
    with np.load(fixture, allow_pickle=False) as data:
        for index, item in enumerate(json.loads(str(data["metadata"]))):
            obs = {
                key: data[f"{index}/{key}"]
                for key in ("observation/image", "observation/wrist_image", "observation/state")
            }
            noise = data[f"{index}/noise"]
            outputs = {}
            for kind in ("canonical", "paraphrase"):
                action = np.asarray(policy.infer({**obs, "prompt": item[kind]}, noise=noise)["actions"])
                if action.shape != (10, 7) or not np.isfinite(action).all():
                    raise ValueError("invalid fixed-input action")
                outputs[kind] = action.tolist()
            rows.append(
                {
                    "episode": item["episode"],
                    "frame": item["frame"],
                    "prompts": {kind: item[kind] for kind in ("canonical", "paraphrase")},
                    **outputs,
                }
            )
    Path(output).write_text(
        json.dumps(
            {
                "fixture_sha256": digest(fixture),
                "devices": str(jax.devices()),
                "rows": rows,
                "model_source": str(Path(pi0.__file__).resolve()),
                "model_source_sha256": digest(pi0.__file__),
            },
            allow_nan=False,
        )
    )


def compare(local, remote):
    if not local.get("rows") or not remote.get("rows"):
        raise ValueError("missing fixed-input observations")
    if local["fixture_sha256"] != remote["fixture_sha256"] or len(local["rows"]) != len(remote["rows"]):
        raise ValueError("fixed input mismatch")
    differences = []
    for left, right in zip(local["rows"], remote["rows"], strict=True):
        if any(left[key] != right[key] for key in ("episode", "frame")):
            raise ValueError("different observation identity")
        if left.get("prompts") != right.get("prompts"):
            raise ValueError("different language prompts")
        for kind in ("canonical", "paraphrase"):
            a, b = np.asarray(left[kind]), np.asarray(right[kind])
            if a.shape != (10, 7) or b.shape != a.shape or not np.isfinite([a, b]).all():
                raise ValueError("invalid probe dimensions or values")
            differences.extend(np.abs(a - b).ravel().tolist())
    return {
        "mae": float(np.mean(differences)),
        "max": float(np.max(differences)),
        "scalars": len(differences),
        "scope": "two training observations, not a success-rate estimate",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fixtures", "probe", "manifest"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "fixtures":
        fixtures(args.output)
    elif args.action == "manifest":
        args.output.write_text(json.dumps(manifest(args.checkpoint), indent=2))
    else:
        probe(args.checkpoint, args.fixture, args.output)


if __name__ == "__main__":
    main()
