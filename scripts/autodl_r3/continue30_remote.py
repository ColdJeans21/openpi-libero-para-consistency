"""Resume the existing seed43 experiment to 30k, evaluate and power down."""

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

ROOT = Path("/root/autodl-tmp")
PROJECT = ROOT / "openpi"
RUNTIME = ROOT / "artifacts/r3_to30k_1219"
HOST = "autodl-container-72mr0a9368-8f11967c"


def verify_audit(expected, actual):
    keys = ("factory", "hashes", "verified_data", "lerobot_dataset_source", "data_transform", "samples")
    changed = [key for key in keys if actual.get(key) != expected.get(key) or key not in actual]
    if actual["environment"]["packages"] != expected["environment"]["packages"]:
        changed.append("environment.packages")
    if changed:
        raise ValueError("seed43 recipe/source/data changed since the verified 15k audit: " + ",".join(changed))


def main():
    if Path.cwd() != PROJECT or Path(__file__).resolve().parent != RUNTIME or socket.gethostname() != HOST:
        raise RuntimeError("wrong instance or runtime")
    lock = (RUNTIME / "driver.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, str(RUNTIME))
    spec = importlib.util.spec_from_file_location("r3_30k_driver", RUNTIME / "run.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    import supervisor as s

    d.D = RUNTIME
    watcher = s.Supervisor(RUNTIME, d)
    old = s.load(RUNTIME / "state.json")
    d.state = old or {"completed": {}, "started": time.time()}
    d.state["completed"] = {int(k): v for k, v in d.state["completed"].items()}
    if old.get("complete"):
        return
    if not d.idle():
        d.save("BUSY_HOLD")
        return
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0",
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID="0",
        PYOPENGL_PLATFORM="egl",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        HF_HUB_OFFLINE="1",
        WANDB_MODE="offline",
        OPENPI_CHECKPOINT_IO_GB="4",
        OPENPI_CHECKPOINT_WAIT="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=":".join(str(PROJECT / p) for p in ("third_party/libero", "src", "packages/openpi-client/src", ".")),
        WANDB_DIR=str(RUNTIME),
    )
    ok = False
    try:
        plan = json.loads((RUNTIME / "plan.json").read_text())
        if plan != {"train_seed": 43, "target": 30000, "eval_seed": 7, "start": 15000}:
            raise ValueError("unapproved continuation plan")
        if shutil.disk_usage(ROOT).free < 45 * 1024**3:
            raise RuntimeError("less than 45 GiB free; preserve existing checkpoints")
        # Inspect the current real source, transformed samples and packages. Never overwrite model code.
        d.job(
            "PREFLIGHT",
            [d.PY, RUNTIME / "alignment.py", "collect", "--samples", "--output", RUNTIME / "current_audit.json"],
            RUNTIME / "preflight.log",
            240,
        )
        verify_audit(
            json.loads((RUNTIME / "expected_audit.json").read_text()),
            json.loads((RUNTIME / "current_audit.json").read_text()),
        )
        (RUNTIME / "preflight_verified.json").write_text(json.dumps({"verified": True, "time": time.time()}))
        watcher.drain_orphan_training()
        watcher.stop_orphan_servers()
        folder = watcher.training(30000)
        watcher.recover_entry(30000, folder)
        watcher.evaluation(30000, folder)
        watcher.note("COMPLETE", shutdown_owner="r3_30k")
        ok = True
    except Exception:
        d.state["error"] = traceback.format_exc()
        watcher.note("FAILED")
    finally:
        watcher.finish(ok)


if __name__ == "__main__":
    main()
