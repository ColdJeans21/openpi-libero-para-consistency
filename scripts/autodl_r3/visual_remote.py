"""Single R3+visual-query experiment, isolated from all previous runs."""

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import time
import traceback

ROOT = Path("/root/autodl-tmp")
PROJECT = ROOT / "openpi"
RUNTIME = ROOT / "artifacts/r3_visual_query_s43_1220"
CONFIG = "pi0_libero_goal_r3_visual_query"


def finite_training(path, final):
    text = path.read_text(errors="replace")
    steps = re.findall(r"Step (\d+):", text)
    if not steps or int(steps[-1]) != final or re.search(r"(?:loss|grad_norm)=[+-]?(?:nan|inf)", text):
        raise ValueError("training did not finish with finite metrics")


def main():
    if socket.gethostname() != "autodl-container-72mr0a9368-8f11967c" or Path.cwd() != PROJECT:
        raise RuntimeError("wrong instance")
    if Path(__file__).resolve().parent != RUNTIME:
        raise RuntimeError("wrong runtime")
    lock = (RUNTIME / "driver.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = importlib.util.spec_from_file_location("visual_driver", RUNTIME / "run.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    d.D = RUNTIME
    old = json.loads((RUNTIME / "state.json").read_text()) if (RUNTIME / "state.json").exists() else {}
    if old.get("complete"):
        return
    d.state = {"completed": {}, "started": time.time(), "config": CONFIG}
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
        OPENPI_POLICY_CONFIG=CONFIG,
    )
    ok = False
    try:
        if shutil.disk_usage(ROOT).free < 65 * 1024**3:
            raise RuntimeError("less than 65GiB free")
        out = RUNTIME / "30000"
        out.mkdir(exist_ok=True)
        smoke = ROOT / "checkpoints" / CONFIG / "visual_query_r3_seed43_smoke20/19"
        if not d.checkpoint(smoke):
            d.job("SMOKE_TRAIN_20", [d.PY, RUNTIME / "visual_entry.py", "smoke"], RUNTIME / "smoke_train.log", 900)
            finite_training(RUNTIME / "smoke_train.log", 19)
        if not (RUNTIME / "smoke_inference.json").exists():
            d.job("SMOKE_INFERENCE", [d.PY, RUNTIME / "visual_entry.py", "infer"], RUNTIME / "smoke_infer.log", 600)
        d.job("train_30000", [d.PY, RUNTIME / "visual_entry.py", "train"], out / "train.log", None)
        finite_training(out / "train.log", 29999)
        dest = ROOT / "checkpoints" / CONFIG / "visual_query_r3_seed43_30k"
        if not d.checkpoint(dest / "29999"):
            raise RuntimeError("final checkpoint incomplete")
        d.state["completed"][30000] = {"checkpoint": str(dest / "29999"), "results": {}}
        d.evaluate(dest, 30000)
        ok = True
    except Exception:
        d.state["error"] = traceback.format_exc()
    finally:
        d.finish(ok)


if __name__ == "__main__":
    main()
