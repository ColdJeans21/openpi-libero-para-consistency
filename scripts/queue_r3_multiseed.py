"""Run two R3 training seeds after the existing IJCNN work, without preemption."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs/r3_multiseed"
IJCNN = ROOT.parent / "NAACL2027/experiments/ijcnn_1p7b/runs/20261130_v1"
SSD = Path("/data/openpi_checkpoints")
SEEDS = (43, 44)
PROTOCOL = "examples/libero_triplets/verified_protocol_r3_multiseed.md"


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def status(state, **details):
    data = {"state": state, "time": time.time(), "pid": os.getpid(), **details}
    write_json(LOG / "queue_status.json", data)
    print(json.dumps(data, ensure_ascii=False), flush=True)


def dependency_state(core, base_complete):
    state = core.get("state")
    if state == "BLOCKED_OR_FAILED":
        return "BLOCKED_IJCNN_FAILED"
    if state != "COMPLETE":
        return "WAITING_FOR_IJCNN_CORE"
    if not base_complete:
        return "WAITING_FOR_IJCNN_BASE_REFERENCE"
    return "READY"


def dependencies():
    return dependency_state(read_json(IJCNN / "queue_status.json"), (IJCNN / "base_reference/COMPLETE.json").is_file())


def idle():
    # Never interpret a failing nvidia-smi as an empty process list.
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True
    )
    values = [tuple(int(v.strip()) for v in row.split(",")) for row in rows.strip().splitlines()]
    by_gpu = {i: (memory, utilization) for i, memory, utilization in values}
    return not apps.strip() and all(i in by_gpu and by_gpu[i][0] < 1500 and by_gpu[i][1] < 10 for i in (0, 1))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_inputs():
    paths = set((ROOT / "src/openpi").rglob("*.py"))
    paths.update((ROOT / "packages/openpi-client/src").rglob("*.py"))
    for pattern in ("scripts/*.py", "scripts/*.sh", "examples/libero/*.py", "examples/libero_para/*.json",
                    "examples/libero_para/*.py", "examples/libero_plus/*.py"):
        paths.update(ROOT.glob(pattern))
    paths.update([ROOT / PROTOCOL, ROOT / "examples/libero_triplets/verified_protocol_r34.md",
                  Path("/data/openpi_triplets/verified_initial_pairs_v2/manifest.json")])
    # Include every verified shard (small NPZ data) as well as its manifest.
    paths.update(Path("/data/openpi_triplets/verified_initial_pairs_v2").rglob("*.npz"))
    return {str(p): digest(p) for p in sorted(paths)}


def verify_inputs(manifest):
    for name, expected in manifest.items():
        if digest(Path(name)) != expected:
            raise RuntimeError(f"Frozen input changed; review before running: {name}")


def seed_env(seed):
    if seed not in SEEDS:
        raise ValueError(f"Unplanned training seed: {seed}")
    return {
        "START_R": "3", "END_R": "3", "TRAIN_SEED": str(seed), "RUN_SUFFIX": f"_seed{seed}",
        "VERIFIED_LOG_DIR": f"logs/r3_multiseed/seed{seed}", "VERIFIED_PROTOCOL": PROTOCOL,
        "OPENPI_NUM_WORKERS": "0", "OPENPI_CHECKPOINT_STARTUP_STEPS": "2",
        "WANDB_MODE": "offline", "PYTHONUNBUFFERED": "1", "SEED": "7",
    }


def completed(seed):
    p = LOG / f"seed{seed}/STATUS"
    return p.is_file() and p.read_text().strip() == "R3_THROUGH_R3_TRAIN_AND_EVAL_COMPLETE"


def prepare():
    path = LOG / "frozen_inputs.json"
    if path.exists():
        verify_inputs(read_json(path))
    else:
        write_json(path, freeze_inputs())
        write_json(LOG / "plan.json", {
            "training_seeds": SEEDS, "existing_seed": 42, "evaluation_seed": 7,
            "checkpoint_step": 29999, "steps": 30000, "minimum_free_gib": 180,
            "core_dependency": str(IJCNN / "queue_status.json"),
            "base_dependency": str(IJCNN / "base_reference/COMPLETE.json"),
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "seed_environments": {str(s): seed_env(s) for s in SEEDS},
        })


def run():
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG / "queue.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            prepare()
            for seed in SEEDS:
                if completed(seed):
                    continue
                stable = 0
                while stable < 3:
                    state = dependencies()
                    if state.startswith("BLOCKED"):
                        raise RuntimeError(state)
                    if state != "READY":
                        stable = 0
                        status(state, next_training_seed=seed)
                    else:
                        stable = stable + 1 if idle() else 0
                        status("WAITING_FOR_BOTH_GPUS_IDLE", next_training_seed=seed, idle_checks=stable)
                    time.sleep(20)
                verify_inputs(read_json(LOG / "frozen_inputs.json"))
                mount = subprocess.check_output(["findmnt", "-n", "-o", "TARGET", "--target", str(SSD)], text=True)
                if mount.strip() != "/data" or shutil.disk_usage(SSD).free < 180 * 1024**3:
                    raise RuntimeError("Require /data mount and at least180GiB free; no automatic deletion")
                status("RUNNING", training_seed=seed, run=f"verified_r3_30k_seed{seed}")
                with (LOG / f"seed{seed}_runner.log").open("a") as log:
                    subprocess.run(
                        ["bash", "scripts/run_verified_cfd_training.sh", "all"], cwd=ROOT,
                        env={**os.environ, **seed_env(seed)}, stdout=log, stderr=subprocess.STDOUT, check=True,
                    )
                if not completed(seed):
                    raise RuntimeError(f"Seed{seed} runner exited without train/eval completion marker")
            status("COMPLETE", training_seeds=SEEDS)
        except Exception as error:
            status("BLOCKED_OR_FAILED", error=str(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--check", action="store_true", help="Read-only dependency/plan check; no GPU allocation")
    args = parser.parse_args()
    if args.check:
        print(json.dumps({"dependency": dependencies(), "seed_envs": [seed_env(s) for s in SEEDS]}, indent=2))
    elif args.prepare_only:
        prepare()
        status(dependencies(), next_training_seed=43)
    else:
        run()
