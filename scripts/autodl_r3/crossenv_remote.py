"""One diagnostic GPU session; never train or power on an instance."""

import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback

ROOT = Path("/root/autodl-tmp")
PROJECT = ROOT / "openpi"
RUNTIME = ROOT / "artifacts/r3_crossenv_1219"
HOST = "autodl-container-72mr0a9368-8f11967c"


def load_driver():
    sys.path.insert(0, str(RUNTIME))
    spec = importlib.util.spec_from_file_location("crossenv_driver", RUNTIME / "run.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.D = RUNTIME
    driver.state = {"completed": {}, "started": time.time(), "purpose": "same-checkpoint environment diagnosis"}
    return driver


def check_reference(expected, actual):
    if not expected or expected != actual:
        raise ValueError("reference parameter/normalization hashes differ")


def repository_changes(project, overlay, plan, digest):
    bad = [
        name
        for name, expected in plan["source_overlay"].items()
        if not (overlay / name).is_file() or digest(overlay / name) != expected
    ]
    for name, expected in plan["repository_hashes"].items():
        base = overlay if name.startswith("src/openpi/") else project
        if not (base / name).is_file() or digest(base / name) != expected:
            bad.append(name)
    return sorted(set(bad))


def main():
    if Path(__file__).resolve().parent != RUNTIME or Path.cwd() != PROJECT or socket.gethostname() != HOST:
        raise RuntimeError("unexpected diagnostic instance or directory")
    lock = (RUNTIME / "driver.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (RUNTIME / "state.json").exists():
        return  # one-shot; do not accidentally rerun a completed or failed paid job
    from crossenv_probe import digest
    from crossenv_probe import manifest

    driver = load_driver()
    native_idle = driver.idle
    driver.idle = lambda: not (ROOT / "artifacts/r3_continue_1217/KEEP_ON").exists() and native_idle()
    if not driver.idle():
        driver.save("BUSY_HOLD", complete=False)
        return  # never stop or power down somebody else's workload
    deadline = time.monotonic() + 6 * 3600
    native_tick = driver.tick

    def tick():
        if time.monotonic() >= deadline:
            raise TimeoutError("six-hour diagnostic session budget exhausted")
        native_tick()

    driver.tick = tick
    os.environ.update(
        CUDA_VISIBLE_DEVICES="0",
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID="0",
        PYOPENGL_PLATFORM="egl",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        HF_HUB_OFFLINE="1",
        WANDB_MODE="offline",
        PYTHONPATH=str(RUNTIME / "source/src")
        + ":"
        + ":".join(str(PROJECT / p) for p in ("third_party/libero", "src", "packages/openpi-client/src", ".")),
        OPENPI_EXPECTED_SOURCE_ROOT=str(RUNTIME / "source/src"),
    )
    ok = False
    try:
        plan = json.loads((RUNTIME / "plan.json").read_text())
        if plan["purpose"] != "crossenv_reference_only" or plan["allow_training"] is not False:
            raise ValueError("not the approved reference-only diagnostic")
        changes = repository_changes(PROJECT, RUNTIME / "source", plan, digest)
        (RUNTIME / "repository_audit.json").write_text(
            json.dumps(
                {
                    "mismatches": changes,
                    "model_source": str(RUNTIME / "source/src/openpi"),
                    "cloud_checkout_modified": False,
                }
            )
        )
        if changes:
            raise ValueError("repository differs; do not silently change evaluation code: " + str(changes))
        if digest(RUNTIME / "fixtures.npz") != plan["fixture_sha256"]:
            raise ValueError("fixed observation archive hash differs")
        # Useful inference can run while the reference checkpoint is being uploaded.
        cloud15 = ROOT / "checkpoints/pi0_libero_goal_verified_r3/autodl_r3_s43_to_15000_1217/14999"
        driver.job(
            "PROBE_CLOUD15",
            [
                sys.executable,
                RUNTIME / "crossenv_probe.py",
                "probe",
                "--checkpoint",
                cloud15,
                "--fixture",
                RUNTIME / "fixtures.npz",
                "--output",
                RUNTIME / "cloud15_probe.json",
            ],
            RUNTIME / "cloud15_probe.log",
            600,
        )
        driver.save("WAITING_FOR_REFERENCE_UPLOAD")
        wait_until = time.monotonic() + 2400
        while not (RUNTIME / "reference.ready").exists():
            if time.monotonic() >= wait_until:
                raise TimeoutError("reference transfer not ready after 40 minutes")
            tick()
        checkpoint = RUNTIME / "reference/29999"
        actual = manifest(checkpoint)
        check_reference(plan["reference_manifest"], actual)
        (RUNTIME / "reference_verified.json").write_text(json.dumps({"verified": True, "files": actual}))
        driver.job(
            "PROBE_REFERENCE",
            [
                sys.executable,
                RUNTIME / "crossenv_probe.py",
                "probe",
                "--checkpoint",
                checkpoint,
                "--fixture",
                RUNTIME / "fixtures.npz",
                "--output",
                RUNTIME / "reference_probe.json",
            ],
            RUNTIME / "reference_probe.log",
            600,
        )
        (RUNTIME / "30000").mkdir(exist_ok=True)
        driver.state["completed"][30000] = {"checkpoint": str(checkpoint), "results": {}}
        driver.evaluate(checkpoint.parent, 30000)
        ok = True
    except Exception:
        driver.state["error"] = traceback.format_exc()
    finally:
        driver.finish(ok)


if __name__ == "__main__":
    main()
