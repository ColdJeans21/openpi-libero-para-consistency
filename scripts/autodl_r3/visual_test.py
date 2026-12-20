import pytest

from scripts.autodl_r3 import visual
from scripts.autodl_r3.visual_remote import finite_training


def test_nonfinite_smoke_cannot_launch_formal_training(tmp_path):
    path = tmp_path / "train.log"
    path.write_text("Step 19: loss=nan, grad_norm=0.1")
    with pytest.raises(ValueError, match="finite metrics"):
        finite_training(path, 19)


def test_partial_smoke_cannot_launch_formal_training(tmp_path):
    path = tmp_path / "train.log"
    path.write_text("Step 18: loss=0.1, grad_norm=0.1")
    with pytest.raises(ValueError, match="did not finish"):
        finite_training(path, 19)


def test_complete_finite_smoke_passes(tmp_path):
    path = tmp_path / "train.log"
    path.write_text("Step 19: loss=0.1, grad_norm=0.1")
    finite_training(path, 19)


def test_cloud_deploy_code_compiles_and_does_not_overwrite_model_source():
    compile(visual.DEPLOY, "DEPLOY", "exec")
    assert "'visual_remote.py'" in visual.DEPLOY
    assert "source differs:" in visual.DEPLOY


def test_r3_continuation_and_new_visual_run_are_distinct():
    assert visual.REMOTE != visual.base.REMOTE
    assert "visual_query" in visual.CONFIG
