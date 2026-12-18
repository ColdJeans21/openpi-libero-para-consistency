import json

import pytest

from scripts.analyze_r3_counterfactual import analyze


def fixture(folder):
    (folder / "paired_audit_verified.json").write_text(json.dumps({"verified": True, "identical_initial_states": 40}))
    for model in ("teacher", "r3"):
        path = folder / model
        path.mkdir()
        (path / "summary.json").write_text(json.dumps({"complete": True, "total_episodes": 160, "total_successes": 80}))
        rows = []
        for family in ("a", "b"):
            for state in range(20):
                for target in range(2):
                    for wording in ("canonical", "paraphrase"):
                        rows.append(  # noqa: PERF401
                            {
                                "case_id": f"{family}:{state}:{target}:{wording}",
                                "pair_id": family,
                                "state_index": state,
                                "target_index": target,
                                "wording": wording,
                                "instruction": f"{target} {wording}",
                                "initial_observation_sha256": f"{family}:{state}",
                                "manifest_sha256": "frozen",
                                "success": (family == "a") == (model == "r3"),
                                "wrong_goal_at_end": False,
                            }
                        )
        (path / "episodes.jsonl").write_text("\n".join(json.dumps(row) for row in rows))


def test_bootstrap_keeps_all_four_rollouts_and_stratifies_family(tmp_path):
    fixture(tmp_path)
    result = analyze(tmp_path)
    assert result["physical_states"] == 40
    assert result["metrics"]["individual"]["r3"] == 0.5
    assert result["metrics"]["individual"]["teacher"] == 0.5
    # Opposite, constant family effects cancel in every stratified state resample.
    # A rollout-level bootstrap or unstratified family mix would invent uncertainty.
    assert result["metrics"]["all_four"]["paired_state_ci95_pp"] == [0, 0]
    assert result["paired_cases"]["gained"] == 80
    assert result["paired_cases"]["lost"] == 80


def test_scene_mismatch_cannot_be_reported_as_an_improvement(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "r3/episodes.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[0]["initial_observation_sha256"] = "different scene"
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="unmatched initial"):
        analyze(tmp_path)


def test_partial_test_cannot_be_integrated(tmp_path):
    fixture(tmp_path)
    (tmp_path / "r3/summary.json").write_text('{"complete":false,"total_episodes":159}')
    with pytest.raises(ValueError, match="complete 160-case"):
        analyze(tmp_path)


def test_summary_cannot_disagree_with_episode_successes(tmp_path):
    fixture(tmp_path)
    (tmp_path / "r3/summary.json").write_text(
        json.dumps({"complete": True, "total_episodes": 160, "total_successes": 81})
    )
    with pytest.raises(ValueError, match="summary and episode success counts differ"):
        analyze(tmp_path)
