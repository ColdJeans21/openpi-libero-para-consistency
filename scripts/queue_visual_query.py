"""Serialized visual-query smoke/train/eval jobs, behind the existing R3 queue."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from scripts.queue_r3_multiseed import digest
from scripts.queue_r3_multiseed import idle
from scripts.queue_r3_multiseed import read_json
from scripts.queue_r3_multiseed import verify_inputs
from scripts.queue_r3_multiseed import write_json

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent / "openpi"
LOG = ROOT / "logs/visual_query_queue"
SSD = Path("/data/openpi_checkpoints")
PYTHON = MAIN / ".venv/bin/python"
RUNS = (
    ("pi0_libero_goal_paired_fm_visual_query", "visual_query_fm_seed42"),
    ("pi0_libero_goal_paired_fm_visual_query_unconditioned", "visual_query_fm_unconditioned_seed42"),
)
PROTOCOL = ROOT / "examples/libero_triplets/visual_query_queue.md"


def status(state, **details):
    record = dict(state=state, time=time.time(), pid=os.getpid(), **details)
    write_json(LOG / "queue_status.json", record)
    print(record, flush=True)


def dependency_state(record, seeds_complete):
    if record.get("state") == "BLOCKED_OR_FAILED":
        return "BLOCKED_R3_QUEUE"
    if record.get("state") != "COMPLETE" or not seeds_complete:
        return "WAITING_FOR_R3_MULTISEED"
    return "READY"


def dependencies():
    seed_ok = all(
        (MAIN / f"logs/r3_multiseed/seed{s}/STATUS").is_file()
        and (MAIN / f"logs/r3_multiseed/seed{s}/STATUS").read_text().strip() == "R3_THROUGH_R3_TRAIN_AND_EVAL_COMPLETE"
        for s in (43, 44)
    )
    return dependency_state(read_json(MAIN / "logs/r3_multiseed/queue_status.json"), seed_ok)


def frozen_paths():
    paths = {PROTOCOL}
    for pattern in (
        "src/openpi/**/*.py",
        "packages/openpi-client/src/**/*.py",
        "scripts/*.py",
        "scripts/*.sh",
        "examples/libero*/*.py",
        "examples/libero*/*.json",
        "assets/**/*.json",
    ):
        paths.update(ROOT.glob(pattern))
    # Simulator runtime is shared read-only with the original workspace.
    paths.update((MAIN / "third_party/libero/libero").rglob("*.py"))
    return sorted(p for p in paths if p.is_file())


def prepare():
    LOG.mkdir(parents=True, exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    frozen = LOG / "frozen_inputs.json"
    if frozen.exists():
        verify_inputs(read_json(frozen))
        return
    write_json(frozen, {str(p): digest(p) for p in frozen_paths()})
    write_json(
        LOG / "plan.json",
        {
            "runs": RUNS,
            "training_seed": 42,
            "evaluation_seed": 7,
            "smoke_steps": 20,
            "training_steps": 30000,
            "evaluation_episodes": {"goal": 100, "para": 100, "plus_goal_language": 410},
            "checkpoint_base": str(SSD),
            "minimum_free_gib": 100,
            "dependency": str(MAIN / "logs/r3_multiseed/queue_status.json"),
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "retention": "startup step0 plus latest recovery/final checkpoint; no periodic archives",
        },
    )


def environment():
    return {
        **os.environ,
        "PYTHONPATH": f"{ROOT}/src:{ROOT}/packages/openpi-client/src:{ROOT}",
        "ROOT": str(ROOT),
        "OPENPI_PYTHON": str(PYTHON),
        "LIBERO_RUNTIME_ROOT": str(MAIN / "third_party/libero"),
        "PYTHONUNBUFFERED": "1",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "JAX_PLATFORMS": "cuda",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9",
        "OMP_NUM_THREADS": "2",
        "MALLOC_ARENA_MAX": "2",
        "MALLOC_TRIM_THRESHOLD_": "131072",
        "OPENPI_CHECKPOINT_TRIM_HOST": "1",
        "OPENPI_CHECKPOINT_IO_GB": "4",
        "OPENPI_CHECKPOINT_WAIT": "1",
        "OPENPI_CHECKPOINT_SAVE_FIRST_STEP": "1",
        "OPENPI_CHECKPOINT_STARTUP_STEPS": "2",
        "WANDB_MODE": "offline",
        "LOG_VALIDATION_TO_WANDB": "0",
        "WANDB_ENTITY": "xzzsryouxiwang-shenzhen-university",
        "PATH": f"{Path.home()}/.local/bin:" + os.environ.get("PATH", ""),
    }


def command(args, name, **env):
    with (LOG / f"{name}.log").open("a") as out:
        subprocess.run(args, cwd=ROOT, env={**environment(), **env}, stdout=out, stderr=subprocess.STDOUT, check=True)


def train_command(config, run, steps, target):
    resume = []
    if target.exists():
        if not any(target.glob("[0-9]*/_CHECKPOINT_METADATA")):
            raise RuntimeError(f"Existing checkpoint directory has no completed step: {target}")
        resume = ["--resume"]
    return [
        str(PYTHON),
        "scripts/train.py",
        config,
        "--exp-name",
        run,
        "--checkpoint-base-dir",
        str(SSD),
        "--num-train-steps",
        str(steps),
        "--save-interval",
        "1000" if steps == 30000 else str(steps),
        "--keep-period",
        "30000",
        "--num-workers",
        "0",
        "--seed",
        "42",
        "--log-interval",
        "1",
        "--wandb-enabled" if steps == 30000 else "--no-wandb-enabled",
        *resume,
    ]


def finite_trace(text):
    return bool(re.search(r"Step \d+:", text)) and not re.search(
        r"(?:loss[^:=,]*|grad_norm)\s*[:=]\s*[+-]?(?:nan|inf)\b", text, re.IGNORECASE
    )


def train(config, stem, steps):
    run = f"{stem}_smoke20" if steps == 20 else f"{stem}_30k"
    target = SSD / config / run
    final = target / str(steps - 1) / "_CHECKPOINT_METADATA"
    provenance = Path(str(target) + ".provenance")
    if (provenance / "frozen_inputs.json").is_file():
        verify_inputs(read_json(provenance / "frozen_inputs.json"))
    if not final.is_file():
        if not idle():
            raise RuntimeError("GPU busy before training; not preempting")
        mount = subprocess.check_output(["findmnt", "-n", "-o", "TARGET", "--target", str(SSD)], text=True)
        if mount.strip() != "/data" or shutil.disk_usage(SSD).free < 100 * 1024**3:
            raise RuntimeError("Require /data mounted and100GiB free; no automatic deletion")
        if target.exists() and not (provenance / "frozen_inputs.json").is_file():
            raise RuntimeError(f"Refusing to resume unlabelled run: {target}")
        provenance.mkdir(parents=True, exist_ok=True)
        for source in (LOG / "frozen_inputs.json", LOG / "plan.json", PROTOCOL):
            shutil.copy2(source, provenance / source.name)
        args = train_command(config, run, steps, target)
        write_json(provenance / "command.json", {"argv": args, "cwd": str(ROOT)})
        with (LOG / f"{run}_gpu.csv").open("a") as out:
            monitor = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv", "-l", "5"],
                stdout=out,
                stderr=subprocess.STDOUT,
            )
            try:
                command(args, run)
            finally:
                monitor.terminate()
                monitor.wait(timeout=15)
    if not final.is_file() or not finite_trace((LOG / f"{run}.log").read_text()):
        raise RuntimeError(f"Training not complete or nonfinite metrics: {run}")
    return target


def evaluate(config, stem, target):
    run = f"{stem}_30k"
    common = {
        "RUN_NAME": run,
        "CONFIG_NAME": config,
        "CHECKPOINT_ROOT": str(target),
        "STEPS_STRING": "29999",
        "SERVER_GPU": "1",
        "CLIENT_GPU": "0",
        "PORT": "8011",
        "SEED": "7",
        "GOAL_TRIALS": "10",
    }
    command(["bash", "scripts/run_libero_goal_para_validation.sh"], f"{run}_goal_para", **common)
    command(
        ["bash", "scripts/run_libero_plus_language_eval.sh"],
        f"{run}_plus",
        **common,
        RUN_SPECS_OVERRIDE=f"{run}|{config}|{target}/29999",
    )
    summaries = [
        ROOT / f"reports/validation/{run}/step_29999/libero_goal_seed7.json",
        ROOT / f"reports/validation/{run}/step_29999/libero_para_seed7/summary.json",
        ROOT / f"reports/libero_plus_language/{run}/seed7/summary.json",
    ]
    for path, expected in zip(summaries, (100, 100, 410), strict=True):
        data = read_json(path)
        if data.get("total_episodes") != expected or (expected == 410 and not data.get("complete")):
            raise RuntimeError(f"Incomplete evaluation: {path}")
    write_json(LOG / f"{stem}_complete.json", {"summaries": [str(p) for p in summaries], "complete": True})


def run():
    prepare()
    with (LOG / "queue.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            stable = 0
            while stable < 3:
                state = dependencies()
                if state.startswith("BLOCKED"):
                    raise RuntimeError(state)
                stable = stable + 1 if state == "READY" and idle() else 0
                status("WAITING_FOR_BOTH_GPUS_IDLE" if state == "READY" else state, idle_checks=stable)
                time.sleep(20)
            # Same advisory lock used by the existing OpenPI experiment runners.
            with (MAIN / "logs/verified_cfd_v2/runner.lock").open("a") as gpu_lease:
                fcntl.flock(gpu_lease, fcntl.LOCK_EX)
                if dependencies() != "READY" or not idle():
                    raise RuntimeError("GPU/dependency changed while acquiring shared lease")
                verify_inputs(read_json(LOG / "frozen_inputs.json"))
                command([str(PYTHON), "scripts/visual_query_preflight.py"], "data_preflight", JAX_PLATFORMS="cpu")
                for config, stem in RUNS:
                    status("GPU_SMOKE", config=config)
                    target = train(config, stem, 20)
                    command(
                        [
                            str(PYTHON),
                            "scripts/visual_query_preflight.py",
                            "--config",
                            config,
                            "--checkpoint",
                            str(target / "19"),
                        ],
                        f"{stem}_inference_smoke",
                        CUDA_VISIBLE_DEVICES="1",
                    )
                    write_json(LOG / f"{stem}_smoke_passed.json", {"checkpoint": str(target / "19")})
                for config, stem in RUNS:
                    if read_json(LOG / f"{stem}_complete.json").get("complete"):
                        continue
                    verify_inputs(read_json(LOG / "frozen_inputs.json"))
                    if not idle():
                        raise RuntimeError("Unexpected GPU user before next experiment; not preempting")
                    status("TRAINING", config=config, steps=30000)
                    target = train(config, stem, 30000)
                    status("EVALUATING", config=config)
                    evaluate(config, stem, target)
            status("COMPLETE")
        except Exception as error:
            status("BLOCKED_OR_FAILED", error=str(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        prepare()
        status(dependencies())
    else:
        run()
