"""Fixed-input probes. These are training examples, not success-rate estimates."""

import dataclasses
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from openpi_client import image_tools
from PIL import Image
import pyarrow.parquet as pq


def digest(arr):
    return hashlib.sha256(np.asarray(arr).tobytes()).hexdigest()


def examples(data):
    para = json.loads(Path("examples/libero_para/train_paraphrases_v1.json").read_text())["paraphrases"]
    selected = set()
    for line in (data / "meta/episodes.jsonl").read_text().splitlines():
        ep = json.loads(line)
        text = ep["tasks"][0]
        if text not in para or text in selected or ep["length"] < 20:
            continue
        selected.add(text)
        n = ep["episode_index"]
        tb = pq.read_table(
            data / f"data/chunk-{n // 1000:03d}/episode_{n:06d}.parquet",
            columns=["image", "wrist_image", "state", "actions"],
        )
        k = len(tb) // 3

        def img(key, table=tb, frame=k):
            raw = np.asarray(Image.open(io.BytesIO(table[key][frame].as_py()["bytes"])).convert("RGB"))
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(raw, 224, 224))

        obs = {
            "observation/image": img("image"),
            "observation/wrist_image": img("wrist_image"),
            "observation/state": np.array(tb["state"][k].as_py(), np.float32),
        }
        yield n, k, text, para[text][0], obs, np.array(tb["actions"].slice(k, 10).to_pylist(), np.float32)
    assert len(selected) == 10


def run(mode, out):
    cloud = Path("/root/autodl-tmp")
    remote = Path.cwd() == cloud / "openpi"
    cache = cloud / "cache" if remote else Path.home() / ".cache"
    data = cache / "huggingface/lerobot/physical-intelligence/libero"
    ck = (
        cloud / "checkpoints/pi0_libero_goal_verified_r3/autodl_train_5k_seed43/4999"
        if remote
        else Path("/data/openpi_checkpoints/pi0_libero_goal_verified_r3/verified_r3_30k")
        / ("29999" if mode == "base" else mode)
    )
    cases = list(examples(data))
    if mode == "data":
        print([(a, b, c) for a, b, c, *_ in cases])
        return
    import jax

    from openpi.policies import policy_config
    from openpi.training import checkpoints
    from openpi.training import config

    print(mode, jax.devices(), flush=True)
    if remote:
        assert jax.default_backend() == "gpu"
    cfg = config.get_config("pi0_libero_goal_verified_r3")
    norm = checkpoints.load_norm_stats(ck / "assets", "physical-intelligence/libero")
    if mode == "base":
        ck = cache / "openpi/openpi-assets/checkpoints/pi0_base"
        cfg = dataclasses.replace(
            cfg, model=dataclasses.replace(cfg.model, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m")
        )
    p = policy_config.create_trained_policy(cfg, ck, norm_stats=norm)
    rows = []
    for n, k, text, plus, obs, y in cases:
        noise = np.random.default_rng(7 + n).standard_normal((10, 32)).astype(np.float32)

        def pred(t, observation=obs, fixed_noise=noise):
            arr = np.array(p.infer({**observation, "prompt": t}, noise=fixed_noise)["actions"], copy=True)
            assert arr.shape == (10, 7)
            assert np.isfinite(arr).all()
            return arr

        a = pred(text)
        b = pred(plus) if mode != "base" else pred(text)
        rows.append(
            {
                "episode": n,
                "frame": k,
                "text": text,
                "input_hash": [digest(x) for x in [*obs.values(), noise, y]],
                "actions": a.tolist(),
                "mae_xyz": float(abs(a[:5, :3] - y[:5, :3]).mean()),
                "delta_mae": float(abs(a - b).mean()),
            }
        )
        print("OK", n, k, flush=True)
        if mode == "base" and len(rows) == 2:
            break
    result = {
        "mode": mode,
        "device": str(jax.devices()),
        "comparison": "repeat" if mode == "base" else "train paraphrase",
        "rows": rows,
    }
    Path(out).write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    run(*sys.argv[1:])
