import subprocess

import pytest

from scripts import queue_visual_query as queue


@pytest.mark.parametrize(
    ("record", "seeds", "expected"),
    [
        ({}, False, "WAITING_FOR_R3_MULTISEED"),
        ({"state": "COMPLETE"}, False, "WAITING_FOR_R3_MULTISEED"),
        ({"state": "RUNNING"}, True, "WAITING_FOR_R3_MULTISEED"),
        ({"state": "COMPLETE"}, True, "READY"),
        ({"state": "BLOCKED_OR_FAILED"}, True, "BLOCKED_R3_QUEUE"),
    ],
)
def test_dependencies(record, seeds, expected):
    assert queue.dependency_state(record, seeds) == expected


def test_checkpoint_safety_and_independent_smoke(tmp_path):
    target = tmp_path / "new_run"
    cmd = queue.train_command("config", "smoke", 20, target)
    assert "--resume" not in cmd
    assert "--no-wandb-enabled" in cmd
    target.mkdir()
    with pytest.raises(RuntimeError, match="no completed step"):
        queue.train_command("config", "full", 30000, target)
    (target / "1000").mkdir()
    (target / "1000/_CHECKPOINT_METADATA").touch()
    cmd = queue.train_command("config", "full", 30000, target)
    assert "--resume" in cmd
    assert "--wandb-enabled" in cmd
    assert cmd[cmd.index("--seed") + 1] == "42"


def test_nvml_failure_blocks(monkeypatch):
    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "nvidia-smi")

    monkeypatch.setattr(subprocess, "check_output", failed)
    with pytest.raises(subprocess.CalledProcessError):
        queue.idle()


@pytest.mark.parametrize("text", ["", "Step 1: loss=nan", "Step 1: grad_norm=-inf", "Step 1: loss_fm: inf"])
def test_nonfinite_or_empty_trace_rejected(text):
    assert not queue.finite_trace(text)


def test_offline_environment_loads_worktree():
    env = queue.environment()
    assert env["PYTHONPATH"].startswith(str(queue.ROOT / "src"))
    assert env["ROOT"] == str(queue.ROOT)
    assert env["WANDB_MODE"] == "offline"
    assert queue.finite_trace("Step 19: loss=0.03, grad_norm=0.4")
