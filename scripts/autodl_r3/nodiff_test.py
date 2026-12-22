from contextlib import nullcontext
import io
import json
import subprocess
from unittest.mock import Mock

import pytest

from scripts.autodl_r3 import nodiff
from scripts.autodl_r3.nodiff_remote import stage_evaluation_helpers


def test_real_evaluator_resolves_helpers_inside_variant_directory(tmp_path, monkeypatch):
    # run.evaluate launches D/server.py and D/client.sh; D is the per-variant directory.
    monkeypatch.syspath_prepend(str(nodiff.local.SOURCE))
    from scripts.autodl_r3 import run as driver

    stage = tmp_path / "plain"
    (stage / "30000").mkdir(parents=True)
    for name in ("server.py", "client.sh"):
        (tmp_path / name).write_text("test helper")
    monkeypatch.setattr(driver, "D", stage)
    monkeypatch.setattr(driver, "save", lambda *a, **kw: None)
    monkeypatch.setattr(driver.socket, "socket", lambda: nullcontext(Mock()))
    launched = []

    def launch(name, command, log):
        launched.append(command)
        assert command[2].is_file(), "actual evaluator tried to launch an absent helper"
        raise RuntimeError("launch path verified")

    monkeypatch.setattr(driver, "launch", launch)
    with pytest.raises(AssertionError, match="absent helper"):
        driver.evaluate(tmp_path / "checkpoints", 30000)
    stage_evaluation_helpers(tmp_path, stage)
    with pytest.raises(RuntimeError, match="launch path verified"):
        driver.evaluate(tmp_path / "checkpoints", 30000)
    assert launched[0][2] == stage / "server.py"
    assert (stage / "client.sh").is_file()


def test_deploy_is_isolated_from_previous_visual_trial():
    compile(nodiff.DEPLOY, "DEPLOY", "exec")
    assert nodiff.REMOTE in nodiff.DEPLOY
    assert nodiff.visual.REMOTE not in nodiff.DEPLOY
    assert "nodiff_remote.py" in nodiff.DEPLOY


def test_known_eval_path_failure_is_archived_and_rearmed_without_training(tmp_path, monkeypatch):
    root = tmp_path / "run"
    (root / "plain/30000").mkdir(parents=True)
    (root / "plain/30000/main.log").write_text(f"can't open file '{root}/plain/server.py': [Errno 2]")
    (root / "state.json").write_text('{"error":"failed server main"}')
    (root / "plain/state.json").write_text('{"stage":"ERROR_SAVED"}')
    (root / "mirrored.ok").write_text('{"verified":false}')
    (root / "nodiff_remote.py").write_text("old worker")
    cp = tmp_path / "checkpoint"
    for key in (
        "_CHECKPOINT_METADATA",
        "params/_METADATA",
        "params/manifest.ocdbt",
        "train_state/_METADATA",
        "train_state/manifest.ocdbt",
    ):
        target = cp / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("committed")
    code = nodiff.DEPLOY.replace(nodiff.REMOTE, str(root)).replace(
        "/root/autodl-tmp/checkpoints/pi0_libero_goal_verified_r3/r3_nodiff_seed43_30k/29999", str(cp)
    )
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(json.dumps({"source_manifest.json": "{}", "nodiff_remote.py": "fixed worker"}))
    )
    monkeypatch.setattr(
        subprocess, "check_output", lambda cmd, **kw: "RTX PRO 6000, 0, 0" if "--query-gpu" in cmd[1] else ""
    )

    def launch(*args, **kwargs):
        raise RuntimeError("ready to launch repaired evaluator")

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(RuntimeError, match="ready to launch"):
        exec(compile(code, "DEPLOY", "exec"), {"__name__": "repair_test"})
    assert not (root / "state.json").exists()
    assert not (root / "plain/state.json").exists()
    assert not (root / "mirrored.ok").exists()
    assert (root / "nodiff_remote.py").read_text() == "fixed worker"
    assert list((root / "repairs").glob("*/state.json"))
    assert (cp / "_CHECKPOINT_METADATA").is_file()


def test_one_control_cannot_be_reported_as_both_complete(tmp_path):
    status = {"state": {"complete": True, "completed": {"plain": {}}}, "checkpoint_committed": True}
    with pytest.raises(ValueError, match="exactly the two"):
        nodiff.verify(tmp_path, status)


def test_partial_checkpoint_blocks_acknowledgement(tmp_path):
    with pytest.raises(ValueError, match="both noDiff"):
        nodiff.verify(tmp_path, {"state": {"complete": True}, "checkpoint_committed": False})


def test_both_controls_need_matching_result_ledgers(tmp_path, monkeypatch):
    results = {name: {"sha256": name, "episodes": n} for name, (_, n) in nodiff.FILES.items()}
    status = {
        "state": {"complete": True, "completed": {v: {"results": results} for v in nodiff.VARIANTS}},
        "checkpoint_committed": True,
    }
    monkeypatch.setattr(nodiff, "validate", lambda _, name: results[name])
    proof = nodiff.verify(tmp_path, status)
    assert set(proof["results"]) == {"plain", "query"}
    monkeypatch.setattr(nodiff, "validate", Mock(return_value={"sha256": "wrong"}))
    with pytest.raises(ValueError, match="counts or hashes"):
        nodiff.verify(tmp_path, status)
