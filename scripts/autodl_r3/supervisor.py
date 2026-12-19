"""Adopt the approved running job and recover its unfinished stages on this instance."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

HOST = "autodl-container-72mr0a9368-8f11967c"
ROOT = Path("/root/autodl-tmp")
RUN = ROOT / "artifacts/r3_continue_1217"
PROJECT = ROOT / "openpi"
CHECKPOINTS = ROOT / "checkpoints/pi0_libero_goal_verified_r3"
TERMINAL = {"COMPLETE", "FAILED", "OTHER_JOB_HOLD", "SHUTDOWN_REQUESTED"}


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default if default is not None else {}


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def identity(pid):
    """PID plus kernel start time prevents an unrelated reused PID being adopted."""
    try:
        p = Path("/proc") / str(pid)
        stat = (p / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return None
        return (stat[19], (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"))
    except OSError:
        return None


def complete(path):
    return all(
        (Path(path) / name).is_file()
        for name in (
            "_CHECKPOINT_METADATA",
            "params/_METADATA",
            "params/manifest.ocdbt",
            "train_state/_METADATA",
            "train_state/manifest.ocdbt",
            "assets/physical-intelligence/libero/norm_stats.json",
        )
    )


def best_checkpoint(target, root=None):
    """Only this approved run's seed43 directories participate in recovery."""
    root = CHECKPOINTS if root is None else root
    candidates = []
    for name in (
        "autodl_train_5k_seed43",
        "autodl_r3_s43_to_10000_1217",
        "autodl_r3_s43_to_15000_1217",
        "autodl_r3_s43_to_30000_1217",
    ):
        folder = root / name
        if not folder.is_dir():
            continue
        candidates.extend(
            p for p in folder.iterdir() if p.name.isdigit() and 4999 <= int(p.name) < target and complete(p)
        )
    return max(candidates, key=lambda p: int(p.name), default=None)


def valid_results(runtime, target, validator):
    try:
        return {name: validator(runtime / str(target), name) for name in ("goal", "para", "plus")}
    except (OSError, ValueError, KeyError):
        return None


def import_driver(runtime):
    sys.path.insert(0, str(runtime))
    spec = importlib.util.spec_from_file_location("r3_cloud_driver", runtime / "run.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


class Supervisor:
    def __init__(self, runtime, driver):
        self.runtime = runtime
        self.driver = driver
        self.meta = load(runtime / "supervisor.json")
        self.meta["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.meta.setdefault("attempts", {})
        self.meta.setdefault("errors", [])

    def note(self, state, **details):
        self.meta.update(state=state, pid=os.getpid(), time=time.time(), **details)
        write(self.runtime / "supervisor.json", self.meta)

    def adopt(self, pid):
        original = identity(pid)
        if original is None:
            self.release_owned_hold()
            return None
        if str(self.runtime / "run.py") not in original[1]:
            raise RuntimeError("existing driver PID does not match the approved run")
        self.note("ATTACHED", adopted_pid=pid)
        while identity(pid) == original:
            state = load(self.runtime / "state.json")
            stage = state.get("stage", "")
            if state.get("complete") and stage in ("SAVED", "SHUTDOWN_REQUESTED", "SHUTDOWN_UNCONFIRMED"):
                self.note("FINALIZING", shutdown_owner="original_driver")
            elif stage in ("ERROR_SAVED", "HOLD"):
                marker = self.runtime / "KEEP_ON"
                if not marker.exists():
                    marker.write_text("supervisor recovery\n")
                    self.meta["owns_hold"] = True
                self.note("RECOVERING", previous_stage=stage)
            else:
                self.note("ATTACHED", previous_stage=stage)
            time.sleep(4)
        self.release_owned_hold()
        return "recover"

    def release_owned_hold(self):
        marker = self.runtime / "KEEP_ON"
        if marker.exists() and marker.read_text() == "supervisor recovery\n":
            marker.unlink()
        self.meta["owns_hold"] = False

    def stop_orphan_servers(self):
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            pid = int(p.name)
            original = identity(pid)
            if original is None:
                continue
            command = original[1]
            server = str(self.runtime / "server.py") in command
            evaluation = str(self.runtime) in command and any(
                script in command
                for script in (
                    "examples/libero/main.py",
                    "examples/libero_para/eval_openpi.py",
                    "examples/libero_plus/eval_language_openpi.py",
                )
            )
            if not server and not evaluation:
                continue
            if os.getpgid(pid) != pid:
                continue
            os.killpg(pid, signal.SIGTERM)
            for _ in range(10):
                if identity(pid) != original:
                    break
                time.sleep(1)
            if identity(pid) == original:
                os.killpg(pid, signal.SIGKILL)

    def drain_orphan_training(self):
        """A detached training process can finish after its driver exits. Let it finish."""
        while True:
            jobs = []
            for p in Path("/proc").iterdir():
                if p.name.isdigit():
                    item = identity(int(p.name))
                    if item and str(self.runtime / "resume.py") in item[1]:
                        jobs.append(int(p.name))
            if not jobs:
                return
            self.note("ORPHAN_TRAINING_FINISHING", pids=jobs)
            time.sleep(15)

    def archive_log(self, target):
        path = self.runtime / str(target) / "train.log"
        if path.exists():
            index = 1
            while path.with_name(f"train_attempt_{index:02d}.log").exists():
                index += 1
            path.rename(path.with_name(f"train_attempt_{index:02d}.log"))

    def training(self, target):
        d = self.driver
        full = CHECKPOINTS / f"autodl_r3_s43_to_{target}_1217" / str(target - 1)
        if complete(full):
            return full.parent
        key = f"train_{target}"
        while not complete(full):
            attempt = self.meta["attempts"].get(key, 0) + 1
            if attempt > 3:
                raise RuntimeError(f"{key} exhausted three recovery attempts")
            self.meta["attempts"][key] = attempt
            source = best_checkpoint(target)
            if source is None:
                raise RuntimeError("no committed seed43 checkpoint")
            if not d.idle():
                raise RuntimeError("GPU busy before recovery")
            start = int(source.name) + 1
            dest = CHECKPOINTS / f"autodl_r3_s43_to_{target}_1217"
            if dest.exists():
                for p in dest.iterdir():
                    if p.name.isdigit() and not complete(p):
                        p.rename(p.with_name(p.name + f".incomplete_{time.time_ns()}"))
            self.archive_log(target)
            self.note("RECOVERING_TRAIN", target=target, start=start, attempt=attempt)
            try:
                return d.resume(source.parent, start, target)
            except Exception:
                self.meta["errors"].append(traceback.format_exc())
                self.note("TRAIN_RETRY", target=target)
                for name in list(d.live):
                    d.stop(name)
                time.sleep(5)
        return full.parent

    def recover_entry(self, target, folder):
        d = self.driver
        record = d.state["completed"].setdefault(target, {})
        record.update(checkpoint=str(folder / str(target - 1)))
        record.setdefault("metrics", {})
        record.setdefault("results", {})
        record["recovery"] = True
        d.save("TRAINED", target=target)

    def archive_eval(self, target):
        """Repeat an unfinished group from its fixed RNG origin, preserving failed output."""
        folder = self.runtime / str(target)
        archive = folder / "previous_evaluations"
        index = 1
        while (archive / str(index)).exists():
            index += 1
        dest = archive / str(index)
        names = [
            "libero_goal_seed7.json",
            "libero_para_seed7",
            "plus_seed7",
            "goal.log",
            "para.log",
            "plus.log",
            "main.log",
            "extra.log",
            "videos",
        ]
        existing = [folder / name for name in names if (folder / name).exists()]
        if existing:
            dest.mkdir(parents=True)
            for path in existing:
                path.rename(dest / path.name)

    def evaluation(self, target, folder):
        d = self.driver
        results = valid_results(self.runtime, target, d.validate)
        if results is not None:
            d.state["completed"][target]["results"] = results
            return
        key = f"eval_{target}"
        while results is None:
            attempt = self.meta["attempts"].get(key, 0) + 1
            if attempt > 3:
                raise RuntimeError(f"{key} exhausted three recovery attempts")
            self.meta["attempts"][key] = attempt
            self.archive_eval(target)
            d.state["completed"][target]["results"] = {}
            self.note("RECOVERING_EVAL", target=target, attempt=attempt)
            try:
                d.evaluate(folder, target)
                results = valid_results(self.runtime, target, d.validate)
                if results is None:
                    raise RuntimeError("evaluation did not validate")
            except Exception:
                self.meta["errors"].append(traceback.format_exc())
                self.note("EVAL_RETRY", target=target)
                for name in list(d.live):
                    d.stop(name)
                time.sleep(5)
        d.state["completed"][target]["results"] = results

    def continue_run(self):
        d = self.driver
        previous = load(self.runtime / "state.json")
        previous["completed"] = {int(k): v for k, v in previous.get("completed", {}).items()}
        previous.pop("error", None)
        previous.pop("complete", None)
        d.state = previous
        ok = False
        try:
            if previous.get("hash_diffs") != [] or not previous.get("input_match"):
                d.diagnose()
            for target in (10000, 15000):
                folder = self.training(target)
                self.recover_entry(target, folder)
                self.evaluation(target, folder)
            ok = True
            self.note("COMPLETE", shutdown_owner="recovery_driver")
        except Exception:
            d.state["error"] = traceback.format_exc()
            self.meta["errors"].append(d.state["error"])
            self.note("FAILED")
        finally:
            self.finish(ok)

    def finish(self, ok):
        d = self.driver
        for name in list(d.live):
            d.stop(name)
        d.state["complete"] = ok
        d.save("SAVED" if ok else "ERROR_SAVED")
        os.sync()
        until = time.time() + (150 if ok else 420)
        while time.time() < until and not (self.runtime / "mirrored.ok").exists():
            if (self.runtime / "KEEP_ON").exists():
                self.note("OTHER_JOB_HOLD")
                d.save("HOLD")
                return
            time.sleep(3)
        d.state["mirrored"] = (self.runtime / "mirrored.ok").exists()
        for attempt in range(1, 4):
            if not d.idle():
                self.note("OTHER_JOB_HOLD")
                d.save("BUSY_HOLD")
                return
            self.note("SHUTDOWN_REQUESTED", attempt=attempt)
            d.state["shutdown_attempt"] = attempt
            d.save("SHUTDOWN_REQUESTED")
            os.sync()
            try:
                result = subprocess.run(
                    ["/bin/bash", "/usr/bin/shutdown"],
                    timeout=30,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                d.state["shutdown_returncode"] = result.returncode
            except (OSError, subprocess.TimeoutExpired) as exc:
                d.state["shutdown_error"] = type(exc).__name__
            time.sleep(45)
        d.save("SHUTDOWN_UNCONFIRMED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adopt-pid", type=int, default=0)
    args = parser.parse_args()
    if socket.gethostname() != HOST or Path.cwd() != PROJECT:
        raise RuntimeError("wrong instance or project")
    if Path(__file__).resolve().parent != RUN:
        raise RuntimeError("wrong runtime path")
    lock = (RUN / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    driver = import_driver(RUN)
    watcher = Supervisor(RUN, driver)
    if args.adopt_pid and watcher.adopt(args.adopt_pid) == "finished":
        return
    watcher.drain_orphan_training()
    watcher.stop_orphan_servers()
    if not driver.idle():
        watcher.note("OTHER_JOB_HOLD")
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
        PYTHONPATH=":".join(str(PROJECT / x) for x in ("third_party/libero", "src", "packages/openpi-client/src", ".")),
    )
    os.environ["WANDB_DIR"] = str(RUN)
    runlock = (RUN / "run.lock").open("a")
    fcntl.flock(runlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    watcher.continue_run()


if __name__ == "__main__":
    main()
