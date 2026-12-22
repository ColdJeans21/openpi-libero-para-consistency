"""Run the two approved noDiff controls sequentially, then shut down once."""

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import time
import traceback

try:
    from .visual_remote import finite_training
except ImportError:
    from visual_remote import finite_training

ROOT = Path("/root/autodl-tmp")
PROJECT = ROOT / "openpi"
RUNTIME = ROOT / "artifacts/r3_nodiff_s43_1221"
VARIANTS = {
    "plain": ("pi0_libero_goal_verified_r3", "r3_nodiff_seed43"),
    "query": ("pi0_libero_goal_r3_visual_query", "r3_query_nodiff_seed43"),
}


def stage_evaluation_helpers(runtime, stage):
    for name in ("server.py", "client.sh"):
        source = runtime / name
        if not source.is_file():
            raise FileNotFoundError("missing evaluation helper: " + str(source))
        target = stage / name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError("evaluation helper changed: " + str(target))
        shutil.copy2(source, target)


def main():
    if socket.gethostname() != "autodl-container-72mr0a9368-8f11967c" or Path.cwd() != PROJECT:
        raise RuntimeError("wrong instance")
    if Path(__file__).resolve().parent != RUNTIME:
        raise RuntimeError("wrong runtime")
    lock = (RUNTIME / "driver.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = importlib.util.spec_from_file_location("nodiff_driver", RUNTIME / "run.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    d.D = RUNTIME
    old = json.loads((RUNTIME / "state.json").read_text()) if (RUNTIME / "state.json").exists() else {}
    if old.get("complete"):
        return
    d.state = {"completed": {}, "started": time.time(), "plan": "R3 noDiff, without/with visual queries"}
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
        OPENPI_NO_DIFF="1",
    )
    completed = {}
    ok = False
    try:
        for variant, (config, prefix) in VARIANTS.items():
            if shutil.disk_usage(ROOT).free < 65 * 1024**3:
                raise RuntimeError("less than 65GiB free")
            stage = RUNTIME / variant
            stage.mkdir(exist_ok=True)
            stage_evaluation_helpers(RUNTIME, stage)
            d.D = stage
            d.state = {"completed": {}, "started": time.time(), "variant": variant}
            (stage / "30000").mkdir(exist_ok=True)
            os.environ["OPENPI_POLICY_CONFIG"] = config
            args = ["--no-diff", "--exp-prefix", prefix, "--runtime", str(stage)]
            if variant == "plain":
                args += ["--no-query"]
            smoke = ROOT / "checkpoints" / config / (prefix + "_smoke20") / "19"
            if not d.checkpoint(smoke):
                d.job(
                    "SMOKE_TRAIN_20",
                    [d.PY, RUNTIME / "visual_entry.py", "smoke", *args],
                    stage / "smoke_train.log",
                    900,
                )
                finite_training(stage / "smoke_train.log", 19)
            if not (stage / "smoke_inference.json").exists():
                d.job(
                    "SMOKE_INFERENCE",
                    [d.PY, RUNTIME / "visual_entry.py", "infer", *args],
                    stage / "smoke_infer.log",
                    600,
                )
            dest = ROOT / "checkpoints" / config / (prefix + "_30k")
            # A committed final checkpoint is reused; each variant is a separate fresh run.
            if not d.checkpoint(dest / "29999"):
                d.job(
                    "train_30000", [d.PY, RUNTIME / "visual_entry.py", "train", *args], stage / "30000/train.log", None
                )
                finite_training(stage / "30000/train.log", 29999)
            if not d.checkpoint(dest / "29999"):
                raise RuntimeError("incomplete final checkpoint")
            d.state["completed"][30000] = {"checkpoint": str(dest / "29999"), "results": {}}
            from result import FILES
            from result import validate

            try:
                results = {name: validate(stage / "30000", name) for name in FILES}
            except (OSError, ValueError, KeyError):
                d.evaluate(dest, 30000)
                results = d.state["completed"][30000]["results"]
            completed[variant] = {"checkpoint": str(dest / "29999"), "results": results}
            d.state["completed"][30000]["results"] = results
            d.save("VARIANT_SAVED")
            (RUNTIME / "completed_variants.json").write_text(json.dumps(completed))
        ok = True
    except Exception:
        error = traceback.format_exc()
        d.state["error"] = error
        d.save("ERROR_SAVED")
    finally:
        error = d.state.get("error")
        d.D = RUNTIME
        d.state = {"completed": completed, "complete": ok, "started": old.get("started", time.time())}
        if error:
            d.state["error"] = error
        d.finish(ok)


if __name__ == "__main__":
    main()
