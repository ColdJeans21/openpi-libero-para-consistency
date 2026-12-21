from unittest.mock import Mock

import pytest

from scripts.autodl_r3 import nodiff


def test_deploy_is_isolated_from_previous_visual_trial():
    compile(nodiff.DEPLOY, "DEPLOY", "exec")
    assert nodiff.REMOTE in nodiff.DEPLOY
    assert nodiff.visual.REMOTE not in nodiff.DEPLOY
    assert "nodiff_remote.py" in nodiff.DEPLOY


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
