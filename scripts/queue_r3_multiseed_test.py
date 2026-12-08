import subprocess

import pytest

from scripts import queue_r3_multiseed as queue
from scripts import summarize_language_experiments as summary


@pytest.mark.parametrize(
    ("core", "base", "expected"),
    [({}, False, "WAITING_FOR_IJCNN_CORE"),
     ({"state": "RUNNING"}, True, "WAITING_FOR_IJCNN_CORE"),
     ({"state": "COMPLETE"}, False, "WAITING_FOR_IJCNN_BASE_REFERENCE"),
     ({"state": "BLOCKED_OR_FAILED"}, True, "BLOCKED_IJCNN_FAILED"),
     ({"state": "COMPLETE"}, True, "READY")],
)
def test_dependency_requires_both_finished(core, base, expected):
    assert queue.dependency_state(core, base) == expected


def test_training_seed_is_separate_from_evaluation_seed():
    for seed in (43, 44):
        env = queue.seed_env(seed)
        assert env["TRAIN_SEED"] == str(seed)
        assert env["RUN_SUFFIX"] == f"_seed{seed}"
        assert env["SEED"] == "7"
        assert env["START_R"] == env["END_R"] == "3"
    with pytest.raises(ValueError, match="Unplanned training seed"):
        queue.seed_env(42)


def test_nvml_failure_cannot_launch(monkeypatch):
    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(18, "nvidia-smi")
    monkeypatch.setattr(queue.subprocess, "check_output", failed)
    with pytest.raises(subprocess.CalledProcessError):
        queue.idle()


def test_modified_source_blocks_run(tmp_path):
    p = tmp_path / "model.py"
    p.write_text("original")
    frozen = {str(p): queue.digest(p)}
    queue.verify_inputs(frozen)
    p.write_text("changed")
    with pytest.raises(RuntimeError, match="Frozen input changed"):
        queue.verify_inputs(frozen)


def test_partial_seed_not_counted_in_statistics():
    metric = {"successes": 50, "episodes": 100, "rate": .5}
    rows = [{"run": "verified_r3_30k", "status": "complete", "goal": metric, "para": metric, "plus": metric}]
    rows.extend({"run": f"verified_r3_30k_seed{s}", "status": "pending", "goal": metric, "para": None, "plus": None}
                for s in (43, 44))
    text = summary.multiseed_text(rows)
    assert "1/3" in text
    assert "暂不计算" in text
    rows[1].update(para=metric, plus=metric)
    text = summary.multiseed_text(rows)
    assert "2/3" in text
    assert "50.00% ± 0.00pp" in text
