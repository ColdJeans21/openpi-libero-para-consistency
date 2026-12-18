import hashlib
import json
from pathlib import Path
import sys


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def collect():
    r = Path("/root/autodl-tmp")
    p = Path.cwd()
    remote = p == r / "openpi"
    cache = r / "cache" if remote else Path.home() / ".cache"
    ck = (
        r / "checkpoints/pi0_libero_goal_verified_r3/autodl_train_5k_seed43/4999"
        if remote
        else Path("/data/openpi_checkpoints/pi0_libero_goal_verified_r3/verified_r3_30k/29999")
    )
    root = r if remote else p.parent
    items = {
        "norm": ck / "assets/physical-intelligence/libero/norm_stats.json",
        "pairs": (r / "datasets" if remote else Path("/data/openpi_triplets"))
        / "verified_initial_pairs_v2/manifest.json",
        "plus": root / "LIBERO-plus/libero/libero/benchmark/task_classification.json",
    }
    for name in [
        "examples/libero/main.py",
        "examples/libero_para/validation_subset_v1_seed7.json",
        "examples/libero_para/train_paraphrases_v1.json",
        "examples/libero_para/eval_openpi.py",
        "examples/libero_plus/eval_language_openpi.py",
        "src/openpi/transforms.py",
        "src/openpi/policies/libero_policy.py",
        "src/openpi/policies/policy.py",
        "src/openpi/training/optimizer.py",
        "src/openpi/training/data_loader.py",
        "scripts/train.py",
        "packages/openpi-client/src/openpi_client/image_tools.py",
    ]:
        items[name] = p / name
    for pattern in ["init_files/libero_goal/*.pruned_init", "bddl_files/libero_goal/*.bddl"]:
        for f in (p / "third_party/libero/libero/libero").glob(pattern):
            items[str(f.relative_to(p))] = f
    base = cache / "openpi/openpi-assets/checkpoints/pi0_base/params"
    for f in base.rglob("*"):
        if f.is_file():
            items["base/" + str(f.relative_to(base))] = f
    return {k: digest(v) if v.is_file() else None for k, v in items.items()}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(collect(), indent=2))
