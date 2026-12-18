import contextlib
import copy
import io
import json
import os
import subprocess
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.autodl_r3 import crossenv
from scripts.autodl_r3 import crossenv_remote
from scripts.autodl_r3.crossenv_probe import compare
from scripts.autodl_r3.crossenv_probe import digest
from scripts.autodl_r3.crossenv_probe import manifest


def probe():
    return {
        "fixture_sha256": "fixed",
        "rows": [
            {
                "episode": 7,
                "frame": 8,
                "prompts": {"canonical": "pick bowl", "paraphrase": "grasp bowl"},
                "canonical": np.zeros((10, 7)).tolist(),
                "paraphrase": np.zeros((10, 7)).tolist(),
            }
        ],
    }


def test_fixed_probe_detects_changed_actions_but_requires_identical_inputs():
    left = probe()
    right = copy.deepcopy(left)
    right["rows"][0]["canonical"][0][0] = 0.7
    result = compare(left, right)
    assert result["mae"] == pytest.approx(0.7 / 140)
    assert result["max"] == 0.7
    right["fixture_sha256"] = "different"
    with pytest.raises(ValueError, match="input mismatch"):
        compare(left, right)


@pytest.mark.parametrize("change", ["nan", "shape", "prompt", "observation"])
def test_malformed_or_misaligned_probe_cannot_produce_a_passing_diagnosis(change):
    right = probe()
    if change == "nan":
        right["rows"][0]["canonical"][0][0] = float("nan")
    elif change == "shape":
        right["rows"][0]["canonical"] = [[0]]
    elif change == "prompt":
        right["rows"][0]["prompts"]["canonical"] = "pick apple"
    else:
        right["rows"][0]["episode"] = 9
    with pytest.raises(ValueError, match="invalid|different"):
        compare(probe(), right)


def test_reference_manifest_catches_parameter_changes_and_missing_normalization(tmp_path):
    for name in ("params/manifest.ocdbt", "params/d/weights", "assets/physical-intelligence/libero/norm_stats.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("one")
    expected = manifest(tmp_path)
    (tmp_path / "params/d/weights").write_text("changed")
    with pytest.raises(ValueError, match="hashes differ"):
        crossenv_remote.check_reference(expected, manifest(tmp_path))
    (tmp_path / "assets/physical-intelligence/libero/norm_stats.json").unlink()
    with pytest.raises(ValueError, match="normalization"):
        manifest(tmp_path)


def deployment(tmp_path, monkeypatch, capsys, gpu, jobs="", *, existing=False):
    if existing:
        (tmp_path / "state.json").write_text('{"stage":"SAVED","complete":true}')
    popen = Mock(return_value=Mock(pid=os.getpid()))
    query = Mock(side_effect=[gpu, jobs] if isinstance(gpu, str) else gpu)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(subprocess, "check_output", query)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"plan.json": "{}"})))
    code = crossenv.DEPLOY.replace(crossenv.REMOTE, str(tmp_path)).replace(
        "/root/autodl-tmp/artifacts/r3_continue_1217", str(tmp_path / "previous")
    )
    with contextlib.suppress(SystemExit):
        exec(compile(code, "diagnostic_deploy", "exec"), {})
    return json.loads(capsys.readouterr().out), popen, query


def test_offline_gpu_waits_and_does_not_launch_a_cpu_or_paid_training_job(tmp_path, monkeypatch, capsys):
    result, popen, _ = deployment(tmp_path, monkeypatch, capsys, FileNotFoundError())
    assert result["state"] == "NO_GPU"
    popen.assert_not_called()


def test_other_users_gpu_job_is_never_interrupted(tmp_path, monkeypatch, capsys):
    result, popen, _ = deployment(tmp_path, monkeypatch, capsys, "RTX PRO 6000, 30000, 70", "9912")
    assert result["state"] == "GPU_BUSY"
    popen.assert_not_called()


def test_completed_remote_queue_cannot_launch_again_on_next_boot(tmp_path, monkeypatch, capsys):
    result, popen, query = deployment(tmp_path, monkeypatch, capsys, "RTX PRO 6000, 0, 0", existing=True)
    assert result["state"] == "EXISTING"
    popen.assert_not_called()
    query.assert_not_called()


def test_gpu_online_launches_exactly_one_detached_diagnostic_not_training(tmp_path, monkeypatch, capsys):
    result, popen, _ = deployment(tmp_path, monkeypatch, capsys, "RTX PRO 6000, 0, 0")
    assert result["state"] == "LAUNCHED"
    popen.assert_called_once()
    args, options = popen.call_args
    assert args[0][-1] == str(tmp_path / "crossenv_remote.py")
    assert options["start_new_session"] is True
    assert all("resume.py" not in str(x) and "train.py" not in str(x) for x in args[0])


def test_finished_local_queue_is_not_restarted(tmp_path, monkeypatch):
    (tmp_path / "finished.json").write_text('{"verified":true}')
    deploy = Mock()
    monkeypatch.setattr(crossenv, "deploy", deploy)
    crossenv.monitor(tmp_path)
    deploy.assert_not_called()


def test_upload_includes_only_parameters_and_assets(tmp_path, monkeypatch):
    client = Mock(ssh=["ssh"])
    created = []

    def remote(code):
        if ".mkdir(parents=True,exist_ok=True)" in code and "/reference/29999" in code:
            created.append(True)

    def rsync(*_args, **_kwargs):
        if not created:
            raise FileNotFoundError("remote reference parent missing")

    client.python.side_effect = remote
    run = Mock(side_effect=rsync)
    monkeypatch.setattr(subprocess, "run", run)
    crossenv.upload(client, tmp_path)
    command = run.call_args.args[0]
    assert command[1:4] == ["--include=params/***", "--include=assets/***", "--exclude=*"]
    assert run.call_args.kwargs["timeout"] < 2400


def test_completion_rejects_mismatched_checkpoint_before_shutdown_ack(tmp_path):
    cloud = tmp_path / "cloud"
    cloud.mkdir()
    (tmp_path / "reference_manifest.json").write_text('{"params/weights":"expected"}')
    (cloud / "reference_verified.json").write_text('{"verified":true,"files":{"params/weights":"wrong"}}')
    with pytest.raises(ValueError, match="checksum mismatch"):
        crossenv.verify(tmp_path)
    assert not (tmp_path / "transfer_verified.json").exists()


def test_monitor_reconnects_then_verifies_and_acknowledges_exactly_once(tmp_path, monkeypatch):
    cloud = tmp_path / "cloud"
    cloud.mkdir()
    (cloud / "state.json").write_text('{"complete":true,"stage":"SAVED"}')
    (tmp_path / "uploaded.json").write_text("{}")
    client = Mock()
    monkeypatch.setattr(crossenv.local, "Client", Mock(return_value=client))
    deploy = Mock(side_effect=[crossenv.local.RemoteError("connection refused"), {"state": "LAUNCHED"}])
    monkeypatch.setattr(crossenv, "deploy", deploy)
    monkeypatch.setattr(crossenv, "pull", Mock())
    monkeypatch.setattr(crossenv, "verify", Mock(return_value={"verified": True}))
    record, notice = Mock(), Mock()
    monkeypatch.setattr(crossenv, "record", record)
    monkeypatch.setattr(crossenv, "notice", notice)
    monkeypatch.setattr(crossenv.time, "sleep", lambda _: None)
    crossenv.monitor(tmp_path)
    assert record.call_args_list[0].kwargs["state"] == "WAITING_OR_RECONNECTING"
    client.python.assert_called_once()
    assert "mirrored.ok" in client.python.call_args.args[0]
    assert json.loads(client.python.call_args.args[1])["verified"] is True
    notice.assert_any_call(tmp_path, "online")
    notice.assert_any_call(tmp_path, "complete", wait=True)
    assert json.loads((tmp_path / "finished.json").read_text())["verified"] is True
    crossenv.monitor(tmp_path)
    assert deploy.call_count == 2  # one refused connection plus one launch, never a duplicate run


def test_isolated_model_snapshot_ignores_cloud_extension_but_catches_changed_eval(tmp_path):
    project, overlay = tmp_path / "cloud", tmp_path / "overlay"
    model, evaluation = "src/openpi/models/pi0.py", "examples/libero/main.py"
    for root, name, content in (
        (project, model, "unrelated extension"),
        (overlay, model, "measured baseline"),
        (project, evaluation, "same evaluation"),
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    plan = {
        "source_overlay": {model: digest(overlay / model)},
        "repository_hashes": {model: digest(overlay / model), evaluation: digest(project / evaluation)},
    }
    assert crossenv_remote.repository_changes(project, overlay, plan, digest) == []
    assert (project / model).read_text() == "unrelated extension"
    (project / evaluation).write_text("different protocol")
    assert crossenv_remote.repository_changes(project, overlay, plan, digest) == [evaluation]
    (overlay / model).write_text("corrupted snapshot")
    assert model in crossenv_remote.repository_changes(project, overlay, plan, digest)
