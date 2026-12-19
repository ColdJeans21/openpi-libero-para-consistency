import copy
from unittest.mock import Mock

import pytest

from scripts.autodl_r3 import continue30
from scripts.autodl_r3 import continue30_remote
from scripts.autodl_r3 import supervisor
from scripts.autodl_r3.automation_test import make_checkpoint


def audit():
    return {
        **dict.fromkeys(
            ("factory", "hashes", "verified_data", "lerobot_dataset_source", "data_transform", "samples"), "same"
        ),
        "environment": {"packages": {"jax": "0.5.3"}},
    }


@pytest.mark.parametrize("key", ["factory", "hashes", "verified_data", "samples", "data_transform"])
def test_changed_training_inputs_stop_before_paid_training(key):
    expected = audit()
    actual = copy.deepcopy(expected)
    actual[key] = "changed"
    with pytest.raises(ValueError, match="changed since"):
        continue30_remote.verify_audit(expected, actual)


def test_expected_audit_passes_but_package_drift_fails():
    expected = audit()
    continue30_remote.verify_audit(expected, copy.deepcopy(expected))
    actual = copy.deepcopy(expected)
    actual["environment"]["packages"]["jax"] = "different"
    with pytest.raises(ValueError, match="environment.packages"):
        continue30_remote.verify_audit(expected, actual)


def test_recovery_uses_latest_30k_checkpoint_not_15k_or_partial(tmp_path):
    make_checkpoint(tmp_path / "autodl_r3_s43_to_15000_1217/14999")
    newest = make_checkpoint(tmp_path / "autodl_r3_s43_to_30000_1217/21000")
    make_checkpoint(tmp_path / "autodl_r3_s43_to_30000_1217/22000").joinpath("train_state/manifest.ocdbt").unlink()
    make_checkpoint(tmp_path / "unrelated_seed/25000")
    assert supervisor.best_checkpoint(30000, tmp_path) == newest


def test_unfinished_training_cannot_get_success_receipt(tmp_path):
    with pytest.raises(ValueError, match="not committed or run incomplete"):
        continue30.verify(tmp_path, {"state": {"complete": False}, "checkpoint_committed": True})


def test_result_mirror_must_match_remote_counts_and_hashes(tmp_path, monkeypatch):
    entries = {name: {"sha256": name, "episodes": n} for name, (_, n) in continue30.FILES.items()}
    status = {"state": {"complete": True, "completed": {"30000": {"results": entries}}}, "checkpoint_committed": True}
    monkeypatch.setattr(continue30, "validate", lambda _, name: entries[name])
    assert continue30.verify(tmp_path, status)["verified"]
    monkeypatch.setattr(continue30, "validate", Mock(return_value={"sha256": "different"}))
    with pytest.raises(ValueError, match="hashes/counts differ"):
        continue30.verify(tmp_path, status)


def test_deployment_source_is_valid_python():
    compile(continue30.DEPLOY, "DEPLOY", "exec")
