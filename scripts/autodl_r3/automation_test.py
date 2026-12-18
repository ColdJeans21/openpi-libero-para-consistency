import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.autodl_r3 import local
from scripts.autodl_r3 import resume
from scripts.autodl_r3 import supervisor
from scripts.autodl_r3 import wake


def make_checkpoint(folder):
    for name in (
        "_CHECKPOINT_METADATA",
        "params/_METADATA",
        "params/manifest.ocdbt",
        "train_state/_METADATA",
        "train_state/manifest.ocdbt",
        "assets/physical-intelligence/libero/norm_stats.json",
    ):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    return folder


def test_latest_committed_checkpoint_excludes_partial_foreign_and_future(tmp_path):
    prefix = "autodl_r3_s43_to_10000_1217"
    source = make_checkpoint(tmp_path / "autodl_train_5k_seed43/4999")
    latest = make_checkpoint(tmp_path / prefix / "6000")
    make_checkpoint(tmp_path / prefix / "7000").joinpath("train_state/manifest.ocdbt").unlink()
    make_checkpoint(tmp_path / prefix / "9999")
    make_checkpoint(tmp_path / "different_seed/8000")
    assert supervisor.best_checkpoint(9000, tmp_path) == latest
    assert supervisor.best_checkpoint(5000, tmp_path) == source
    assert supervisor.best_checkpoint(4000, tmp_path) is None


def test_adopting_live_driver_never_starts_training(tmp_path, monkeypatch):
    fake = SimpleNamespace(resume=Mock())
    watcher = supervisor.Supervisor(tmp_path, fake)
    entry = ("start", str(tmp_path / "run.py"))
    monkeypatch.setattr(supervisor, "identity", Mock(side_effect=[entry, entry, None]))
    monkeypatch.setattr(supervisor.time, "sleep", lambda _: None)
    assert watcher.adopt(42) == "recover"
    fake.resume.assert_not_called()


def test_failed_original_driver_is_held_before_takeover(tmp_path, monkeypatch):
    watcher = supervisor.Supervisor(tmp_path, SimpleNamespace())
    (tmp_path / "state.json").write_text('{"stage":"ERROR_SAVED"}')
    entry = ("start", str(tmp_path / "run.py"))
    monkeypatch.setattr(supervisor, "identity", Mock(side_effect=[entry, entry, None]))
    observed = []
    monkeypatch.setattr(supervisor.time, "sleep", lambda _: observed.append((tmp_path / "KEEP_ON").read_text()))
    assert watcher.adopt(12) == "recover"
    assert observed == ["supervisor recovery\n"]
    assert not (tmp_path / "KEEP_ON").exists()


def test_user_keep_on_is_preserved(tmp_path):
    watcher = supervisor.Supervisor(tmp_path, SimpleNamespace())
    p = tmp_path / "KEEP_ON"
    p.write_text("user requested")
    watcher.release_owned_hold()
    assert p.read_text() == "user requested"


def test_resumed_supervisor_releases_only_its_own_hold(tmp_path, monkeypatch):
    (tmp_path / "KEEP_ON").write_text("supervisor recovery\n")
    watcher = supervisor.Supervisor(tmp_path, SimpleNamespace())
    monkeypatch.setattr(supervisor, "identity", lambda _: None)
    watcher.adopt(123)
    assert not (tmp_path / "KEEP_ON").exists()


def test_pid_reuse_cannot_be_adopted(tmp_path, monkeypatch):
    watcher = supervisor.Supervisor(tmp_path, SimpleNamespace())
    monkeypatch.setattr(supervisor, "identity", lambda _: ("different_start", "unrelated_job.py"))
    with pytest.raises(RuntimeError, match="does not match"):
        watcher.adopt(55)


def test_training_resumes_from_latest_state_and_preserves_prior_log(tmp_path, monkeypatch):
    root = tmp_path / "checkpoints"
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    make_checkpoint(root / "autodl_r3_s43_to_10000_1217/6000")
    (runtime / "10000").mkdir()
    (runtime / "10000/train.log").write_text("old training output")
    fake = SimpleNamespace(idle=lambda: True, resume=Mock(return_value="continued"))
    watcher = supervisor.Supervisor(runtime, fake)
    monkeypatch.setattr(supervisor, "CHECKPOINTS", root)
    assert watcher.training(10000) == "continued"
    fake.resume.assert_called_once_with(root / "autodl_r3_s43_to_10000_1217", 6001, 10000)
    assert (runtime / "10000/train_attempt_01.log").read_text() == "old training output"


def test_completed_training_is_never_repeated(tmp_path, monkeypatch):
    root = tmp_path / "cp"
    folder = root / "autodl_r3_s43_to_10000_1217"
    make_checkpoint(folder / "9999")
    fake = SimpleNamespace(resume=Mock())
    monkeypatch.setattr(supervisor, "CHECKPOINTS", root)
    assert supervisor.Supervisor(tmp_path, fake).training(10000) == folder
    fake.resume.assert_not_called()


def test_retry_budget_persists_across_supervisor_restart(tmp_path, monkeypatch):
    watcher = supervisor.Supervisor(tmp_path, SimpleNamespace())
    watcher.meta["attempts"]["train_10000"] = 3
    watcher.note("TRAIN_RETRY")
    monkeypatch.setattr(supervisor, "CHECKPOINTS", tmp_path / "cp")
    restored = supervisor.Supervisor(tmp_path, SimpleNamespace())
    with pytest.raises(RuntimeError, match="exhausted"):
        restored.training(10000)


def test_complete_evaluation_is_reused(tmp_path):
    fake = SimpleNamespace(
        validate=Mock(side_effect=lambda runtime, n: {"name": n}), evaluate=Mock(), state={"completed": {10000: {}}}
    )
    watcher = supervisor.Supervisor(tmp_path, fake)
    watcher.evaluation(10000, tmp_path / "cp")
    fake.evaluate.assert_not_called()
    assert set(fake.state["completed"][10000]["results"]) == {"goal", "para", "plus"}


def test_transfer_requires_both_committed_checkpoints_and_all_six_results(tmp_path, monkeypatch):
    entries = {name: {"episodes": n, "sha256": name} for name, (_, n) in local.FILES.items()}
    snapshot = {
        "state": {"complete": True, "completed": {str(t): {"results": entries} for t in (10000, 15000)}},
        "checkpoints": {"10000": True, "15000": True},
        "boot_id": "testboot",
    }
    monkeypatch.setattr(local, "validate", lambda folder, name: entries[name])
    assert len(local.verify(tmp_path, snapshot)["files"]) == 6
    snapshot["checkpoints"]["15000"] = False
    with pytest.raises(ValueError, match="not committed"):
        local.verify(tmp_path, snapshot)
    snapshot["checkpoints"]["15000"] = True
    monkeypatch.setattr(local, "validate", lambda folder, name: {**entries[name], "sha256": "changed"})
    with pytest.raises(ValueError, match="mismatch"):
        local.verify(tmp_path, snapshot)


def test_host_mismatch_is_terminal(monkeypatch, tmp_path):
    monkeypatch.setattr(local.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 45, "", ""))
    with pytest.raises(local.RemoteError, match="HOST_MISMATCH"):
        local.Client(tmp_path).request("echo ignored")


def test_deploy_uses_absolute_virtual_environment_interpreter(monkeypatch, tmp_path):
    (tmp_path / "approved.json").write_text(json.dumps({"targets": [10000, 15000], "train_seed": 43, "eval_seed": 7}))
    for name in ("local_hashes.json", "local_base.json"):
        (tmp_path / name).write_text("{}")
    client = local.Client(tmp_path)
    calls = []

    def request(cmd, payload=None):
        calls.append(cmd)
        return '{"state":"ATTACHED"}'

    monkeypatch.setattr(client, "request", request)
    assert client.ensure()["state"] == "ATTACHED"
    assert local.PYTHON + " -c " in calls[0]
    assert "&& python3 " not in calls[0]
    compile(local.DEPLOY, "DEPLOY", "exec")


def test_proxy_is_loaded_for_background_wake(tmp_path, monkeypatch):
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    (tmp_path / "network_env.json").write_text('{"HTTPS_PROXY":"http://127.0.0.1:1234","UNRELATED":"ignored"}')
    env = wake.environment(tmp_path / "network_env.json")
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:1234"
    assert "UNRELATED" not in env


def test_failed_wake_can_retry_but_success_and_exhaustion_cannot():
    assert (
        wake.next_event({}, launched=True, history={"online": {"state": "FAILED", "attempts": 1, "time": 0}})
        == "online"
    )
    assert wake.next_event({}, launched=True, history={"online": {"state": "SUCCESS", "attempts": 1}}) is None
    assert wake.next_event({}, launched=True, history={"online": {"state": "FAILED", "attempts": 2}}) is None
    assert wake.next_event({"complete": True, "stage": "SAVED"}, launched=True, history={}) == "complete"


def test_wake_command_targets_explicit_existing_thread(tmp_path):
    session = "12345678-1234-5678-1234-567812345678"
    cmd = wake.command(session, tmp_path, tmp_path)
    assert cmd[-2:] == [session, "-"]
    assert "read-only" in cmd
    assert "--last" not in cmd
    assert not any("dangerously" in x for x in cmd)


def test_wake_failure_is_recorded_without_suppressing_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        wake.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 1, "", "network unavailable")
    )
    record = wake.run_once("12345678-1234-5678-1234-567812345678", tmp_path, tmp_path, "online")
    assert record["state"] == "FAILED"
    assert "network unavailable" in (tmp_path / "wake_online.log").read_text()
    assert (tmp_path / "wake_online.log").stat().st_mode & 0o077 == 0


def test_wake_logs_redact_credentials():
    assert "actual-secret-value" not in wake.redact("actual-secret-value", {"API_KEY": "actual-secret-value"})
    assert "pw@" not in wake.redact("http://u:pw@localhost", {})


@pytest.mark.parametrize("start", [5000, 10000, 14870, 15000])
def test_sampler_offset_preserves_continuous_batch_order(start):
    import itertools

    import torch

    def new():
        return torch.utils.data.DataLoader(
            range(59480),
            batch_size=4,
            drop_last=True,
            shuffle=True,
            generator=torch.Generator().manual_seed(43),
            num_workers=0,
        )

    def stream(loader):
        for _ in range(2):
            for batch in loader:
                yield batch.tolist()

    expected = list(itertools.islice(stream(new()), start, start + 4))
    actual = list(itertools.islice(stream(resume.resume_loader(new(), start)), 4))
    assert actual == expected


def test_full_two_stage_pipeline_cannot_shutdown_at_10k(tmp_path, monkeypatch):
    """Exercise the actual cloud driver order, summary validator, receipts and power gate."""
    import json
    from unittest.mock import MagicMock

    core = supervisor.import_driver(local.SOURCE)
    core.D = tmp_path / "runtime"
    core.D.mkdir()
    core.C = tmp_path / "checkpoints"
    previous = core.C / "autodl_train_5k_seed43"
    make_checkpoint(previous / "4999")
    (previous / "wandb_id.txt").write_text("fixture")
    calls = []

    def train(name, cmd, log, limit):
        start, target = map(int, cmd[-2:])
        make_checkpoint(core.C / f"autodl_r3_s43_to_{target}_1217" / str(target - 1))
        calls.append((start, target))
        log.write_text(
            f"RESTORED_STEP {start}\n"
            + "".join(
                f"Step {i}: differential_evaluated=1.0000, grad_norm=1.0, loss=0.05\n" for i in range(start, target)
            )
        )

    def launch(name, cmd, log):
        process = MagicMock(returncode=0)
        core.live[name] = process
        if name not in local.FILES:
            process.poll.side_effect = [None, 0]
            return
        process.poll.return_value = 0
        calls.append(name)
        path, count = local.FILES[name]
        out = log.parent / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"total_episodes": count, "total_successes": 0, "seed": 7, "complete": True}))
        log.write_text("successful test execution")
        if name == "plus":
            (out.parent / "episodes.jsonl").write_text(
                "".join(json.dumps({"official_id": i, "success": False}) + "\n" for i in range(count))
            )

    monkeypatch.setattr(core, "idle", lambda: True)
    monkeypatch.setattr(core, "job", train)
    monkeypatch.setattr(core, "launch", launch)
    monkeypatch.setattr(core, "tick", lambda: None)
    monkeypatch.setattr(core.time, "sleep", lambda _: None)
    monkeypatch.setattr(core.socket, "socket", MagicMock())
    opener = MagicMock()
    opener.open.return_value.__enter__.return_value.status = 200
    monkeypatch.setattr(core.urllib.request, "build_opener", lambda *a: opener)
    power = Mock()
    monkeypatch.setattr(core.sp, "run", power)
    monkeypatch.setattr(core.os, "sync", lambda: None)
    for start, target in ((5000, 10000), (10000, 15000)):
        previous = core.resume(previous, start, target)
        core.evaluate(previous, target)
        power.assert_not_called()
    assert calls == [(5000, 10000), "goal", "plus", "para", (10000, 15000), "goal", "plus", "para"]
    state = json.loads(json.dumps(core.state))
    state["complete"] = True
    # The mirror is a separate machine in production. Test a complete mirror with matching hashes.
    import shutil

    for target in (10000, 15000):
        shutil.copytree(core.D / str(target), core.D / "cloud" / str(target))
    proof = local.verify(core.D, {"state": state, "checkpoints": {"10000": True, "15000": True}, "boot_id": "fixture"})
    assert len(proof["files"]) == 6
    (core.D / "mirrored.ok").write_text(json.dumps(proof))
    # A different GPU job must inhibit shutdown, even after all evaluation files are saved.
    monkeypatch.setattr(core, "idle", lambda: False)
    core.finish(ok=True)
    power.assert_not_called()
    monkeypatch.setattr(core, "idle", lambda: True)
    core.finish(ok=True)
    power.assert_called_once_with(["/bin/bash", "/usr/bin/shutdown"], timeout=30, check=False)


def test_report_has_no_fabricated_pending_scores(tmp_path):
    from scripts.autodl_r3 import report

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    project = tmp_path / "project"
    (project / "reports").mkdir(parents=True)
    (runtime / "progress.json").write_text('{"stage":"train_10000","details":{"step":6001}}')
    report.render(runtime, project)
    text = (project / "reports/AUTODL_R3_SEED43_CONTINUATION_20261218.md").read_text()
    assert "6001" in text
    assert "待评测" in text
    assert "0.00%" not in text


def test_shutdown_failures_are_bounded_and_recorded(tmp_path, monkeypatch):
    fake = SimpleNamespace(live={}, state={}, idle=lambda: True, save=Mock())
    watcher = supervisor.Supervisor(tmp_path, fake)
    (tmp_path / "mirrored.ok").touch()
    power = Mock(return_value=subprocess.CompletedProcess([], 1))
    monkeypatch.setattr(supervisor.subprocess, "run", power)
    monkeypatch.setattr(supervisor.time, "sleep", lambda _: None)
    monkeypatch.setattr(supervisor.os, "sync", lambda: None)
    watcher.finish(ok=True)
    assert power.call_count == 3
    assert fake.state["shutdown_returncode"] == 1
    fake.save.assert_called_with("SHUTDOWN_UNCONFIRMED")


def test_recovery_shutdown_does_not_touch_other_gpu_job(tmp_path, monkeypatch):
    fake = SimpleNamespace(live={}, state={}, idle=lambda: False, save=Mock())
    watcher = supervisor.Supervisor(tmp_path, fake)
    (tmp_path / "mirrored.ok").touch()
    power = Mock()
    monkeypatch.setattr(supervisor.subprocess, "run", power)
    monkeypatch.setattr(supervisor.os, "sync", lambda: None)
    watcher.finish(ok=True)
    power.assert_not_called()
    fake.save.assert_called_with("BUSY_HOLD")


def test_online_remote_startup_error_is_not_reported_as_waiting_for_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(
        local.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a, 127, "", "virtualenv interpreter missing"),
    )
    with pytest.raises(local.RemoteCommandError, match=r"REMOTE_COMMAND_FAILED\[127\]"):
        local.Client(tmp_path).python("print(1)")


def test_remote_controller_upgrade_code_is_syntactically_valid():
    compile(local.UPGRADE, "UPGRADE", "exec")
    compile(local.DEPLOY, "DEPLOY", "exec")
    compile(local.SNAPSHOT, "SNAPSHOT", "exec")
    assert wake.next_event({"complete": False, "stage": "SHUTDOWN_REQUESTED"}, launched=True, history={}) == "error"


def test_completed_report_preserves_analysis_and_does_not_wait_for_first_step(tmp_path):
    from scripts.autodl_r3 import report

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    project = tmp_path / "project"
    (project / "reports").mkdir(parents=True)
    (runtime / "progress.json").write_text('{"stage":"SAVED","complete":true,"details":{}}')
    (runtime / "automation.json").write_text('{"state":"SSH_UNREACHABLE_AFTER_VERIFIED_TRANSFER"}')
    (runtime / "analysis_appendix.md").write_text("## Local analysis\n\nSaved conclusions.\n")
    report.render(runtime, project)
    text = (project / "reports/AUTODL_R3_SEED43_CONTINUATION_20261218.md").read_text()
    assert "两阶段训练与评测均已完成" in text
    assert "等待该阶段的首个训练步" not in text
    assert "SSH_UNREACHABLE_AFTER_VERIFIED_TRANSFER" in text
    assert "Saved conclusions." in text
