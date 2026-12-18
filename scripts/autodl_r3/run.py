"""One paid session on the original instance. No creation or power-on API."""

import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
import traceback
import urllib.request

from result import FILES
from result import training
from result import validate

R = Path("/root/autodl-tmp")
P = R / "openpi"
D = Path(__file__).resolve().parent
C = R / "checkpoints/pi0_libero_goal_verified_r3"
HOST = "autodl-container-72mr0a9368-8f11967c"
PY = P / ".venv/bin/python"
live = {}
state = {"completed": {}, "started": time.time()}


def save(stage, **extras):
    state.update(stage=stage, time=time.time(), details=extras)
    (D / "state.tmp").write_text(json.dumps(state, indent=2, allow_nan=False))
    (D / "state.tmp").replace(D / "state.json")


def idle():
    if socket.gethostname() != HOST or (D / "KEEP_ON").exists():
        return False

    def query(q):
        return sp.check_output(
            ["nvidia-smi", "--query-" + q, "--format=csv,noheader,nounits"], text=True, timeout=10
        ).strip()

    g = query("gpu=name,memory.used,utilization.gpu")
    if "\n" in g or "RTX PRO 6000" not in g:
        return False
    _, mem, util = g.split(",")
    return int(mem) < 1000 and int(util) < 10 and not query("compute-apps=pid")


def launch(name, cmd, log):
    with log.open("w") as out:
        live[name] = sp.Popen(cmd, stdout=out, stderr=sp.STDOUT, stdin=sp.DEVNULL, cwd=P, start_new_session=True)
    return live[name]


def stop(name):
    p = live.pop(name, None)
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(12)
            except sp.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(8)
        except ProcessLookupError:
            pass


def tick():
    if (D / "STOP_AFTER_SAVE").exists():
        raise TimeoutError("runtime limit or stop requested")
    time.sleep(3)


def job(name, cmd, log, limit):
    start = time.time()
    save(name)
    p = launch(name, cmd, log)
    last = 0
    while p.poll() is None:
        tick()
        if (limit is not None and time.time() - start > limit) or time.time() - log.stat().st_mtime > 900:
            raise TimeoutError(name)
        if time.time() - last > 25:
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 30000))
                steps = re.findall(rb"Step (\d+):", f.read())
            save(name, step=int(steps[-1]) if steps else None)
            last = time.time()
    if p.returncode:
        raise RuntimeError(f"{name} exit {p.returncode}")
    stop(name)


def checkpoint(p):
    return all(
        (p / key).is_file()
        for key in (
            "params/_METADATA",
            "train_state/_METADATA",
            "_CHECKPOINT_METADATA",
            "assets/physical-intelligence/libero/norm_stats.json",
        )
    )


def diagnose():
    job("audit", [sys.executable, D / "audit.py", D / "hashes.json"], D / "audit.log", 180)
    a, b = [json.loads((D / (n + ".json")).read_text()) for n in ["local_hashes", "hashes"]]
    bad = sorted(k for k in set(a) | set(b) if not a.get(k) or a.get(k) != b.get(k))
    state["hash_diffs"] = bad
    if any(
        k in ["norm", "pairs", "plus"] or k.startswith(("base/", "examples/libero_para/train_paraphrases")) for k in bad
    ):
        raise ValueError("data or checkpoint mismatch")
    job("render", [P / ".venv-eval/bin/python", D / "egl.py"], D / "egl.log", 110)
    for name in ["base", "4999"]:
        job("probe_" + name, [PY, "-u", D / "probe.py", name, D / (name + ".json")], D / (name + ".log"), 240)
    a, b = [json.loads((D / (n + ".json")).read_text())["rows"] for n in ["local_base", "base"]]
    if len(a) != 2 or len(b) != 2:
        raise ValueError("missing probe output")
    state["input_match"] = all(x["input_hash"] == y["input_hash"] for x, y in zip(a, b, strict=True))
    if any(x["input_hash"][2:] != y["input_hash"][2:] or x["text"] != y["text"] for x, y in zip(a, b, strict=True)):
        raise ValueError("state, noise, label or task differ")
    diff = [
        abs(i - j)
        for x, y in zip(a, b, strict=True)
        for u, v in zip(x["actions"], y["actions"], strict=True)
        for i, j in zip(u, v, strict=True)
    ]
    state["base_mae"] = sum(diff) / len(diff)
    state["base_max"] = max(diff)
    save("DIAGNOSED")


def resume(prev, start, target):
    out = D / str(target)
    out.mkdir(exist_ok=True)
    dest = C / f"autodl_r3_s43_to_{target}_1217"
    if not checkpoint(prev / str(start - 1)):
        raise RuntimeError("missing source checkpoint")
    if not dest.exists():
        dest.mkdir()

        def link(src, dst):
            try:
                return os.link(src, dst)
            except OSError:
                return shutil.copy2(src, dst)

        shutil.copytree(prev / str(start - 1), dest / str(start - 1), copy_function=link)
        shutil.copy2(prev / "wandb_id.txt", dest / "wandb_id.txt")
    if not checkpoint(dest / str(start - 1)):
        raise RuntimeError("incomplete staged checkpoint")
    for _ in range(12):
        if idle():
            break
        tick()
    else:
        raise RuntimeError("GPU not idle before training")
    job("train_" + str(target), [PY, "-u", D / "resume.py", str(start), str(target)], out / "train.log", None)
    if not checkpoint(dest / str(target - 1)):
        raise RuntimeError("training did not commit")
    state["completed"][target] = {
        "checkpoint": str(dest / str(target - 1)),
        "metrics": training(out / "train.log", start, target),
        "results": {},
    }
    save("TRAINED", target=target)
    return dest


def evaluate(dest, target):
    out = D / str(target)
    ports = {"main": 19431, "extra": 19432}
    for port in ports.values():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    save("LOADING_EVAL", target=target)
    for key, port in ports.items():
        launch(key, [PY, "-u", D / "server.py", str(port), dest / str(target - 1)], out / (key + ".log"))
    until = time.time() + 300
    for key, port in ports.items():
        while time.time() < until:
            if live[key].poll() is not None:
                raise RuntimeError("failed server " + key)
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    f"http://127.0.0.1:{port}/healthz", timeout=3
                ) as res:
                    if res.status == 200:
                        break
            except OSError:
                pass
            tick()
        else:
            raise TimeoutError("server health")

    def client(n):
        launch(n, ["/bin/bash", D / "client.sh", n, str(out), dest.name, str(target - 1)], out / (n + ".log"))

    client("goal")
    client("plus")
    results = state["completed"][target]["results"]
    while len(results) < 3:
        tick()
        for n in FILES:
            if n not in live:
                continue
            if live[n].poll() is None:
                if time.time() - (out / (n + ".log")).stat().st_mtime > 900:
                    raise TimeoutError(n)
                continue
            if live[n].returncode:
                raise RuntimeError("failed client " + n)
            results[n] = validate(out, n)
            stop(n)
            if n == "goal":
                client("para")
            else:
                stop("main" if n == "para" else "extra")
        save("EVALUATING", target=target, active=list(live))
    time.sleep(4)


def finish(ok):
    for name in list(live):
        stop(name)
    state["complete"] = ok
    save("SAVED" if ok else "ERROR_SAVED")
    os.sync()
    until = time.time() + (150 if ok else 420)
    while time.time() < until and not (D / "mirrored.ok").exists():
        if (D / "KEEP_ON").exists():
            save("HOLD")
            return
        time.sleep(3)
    state["mirrored"] = (D / "mirrored.ok").exists()
    for _ in range(3):
        if not idle():
            save("BUSY_HOLD")
            return
        time.sleep(3)
    if not idle():
        save("BUSY_HOLD")
        return
    save("SHUTDOWN_REQUESTED")
    os.sync()
    sp.run(["/bin/bash", "/usr/bin/shutdown"], timeout=30, check=False)
    time.sleep(45)
    save("SHUTDOWN_UNCONFIRMED")


if __name__ == "__main__":
    assert D == R / "artifacts/r3_continue_1217"
    assert Path.cwd() == P
    assert socket.gethostname() == HOST
    lock = (D / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (D / "state.json").exists()
    plan = json.loads((D / "plan.json").read_text())
    targets = plan["targets"]
    assert targets
    assert targets == sorted(set(targets))
    assert all(t in (10000, 15000, 30000) for t in targets)
    assert targets == [10000, 15000]
    assert plan["train_seed"] == 43
    assert plan["eval_seed"] == 7
    if not idle():
        save("BUSY_HOLD")
        sys.exit()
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
        PYTHONPATH=":".join(str(P / x) for x in ("third_party/libero", "src", "packages/openpi-client/src", ".")),
    )
    os.environ["WANDB_DIR"] = str(D)
    ok = False
    try:
        prev = C / "autodl_train_5k_seed43"
        start = 5000
        if not checkpoint(prev / "4999") or not (prev / "wandb_id.txt").is_file():
            raise RuntimeError("missing 5k")
        if shutil.disk_usage(R).free < 45 * 1024**3:
            raise RuntimeError("low disk")
        diagnose()
        for target in targets:
            prev = resume(prev, start, target)
            evaluate(prev, target)
            start = target
        ok = True
    except Exception:
        state["error"] = traceback.format_exc()
    finally:
        finish(ok)
