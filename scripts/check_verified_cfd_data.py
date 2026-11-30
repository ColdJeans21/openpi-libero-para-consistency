"""Validate the real normalized mixed dataset before allocating training GPUs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from openpi.training import config
from openpi.training import data_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, nargs="+", default=[0, 1, 2], choices=range(5))
    runs = parser.parse_args().runs
    c = config.get_config(f"pi0_libero_goal_verified_r{runs[0]}")
    dc = c.data.create(c.assets_dirs, c.model)
    base = data_loader.create_torch_dataset(dc, c.model.action_horizon, c.model)
    base = data_loader.transform_dataset(base, dc)
    from openpi.training.verified_pairs import MixedVerifiedPairs

    mixed = MixedVerifiedPairs(base, dc.verified_pair_dataset_path, dc)
    if c.model.verified_triplet_training:
        reference = config.get_config("pi0_libero_goal_verified_r2")
        reference_dc = reference.data.create(reference.assets_dirs, reference.model)
        old = MixedVerifiedPairs([], reference_dc.verified_pair_dataset_path, reference_dc)
        assert len(mixed.pairs) == len(old.pairs)
        for actual, previous in zip(mixed.pairs, old.pairs, strict=True):
            for field in ("actions", "paired_actions", "state", "tokenized_prompt"):
                np.testing.assert_array_equal(actual[field], previous[field])
            np.testing.assert_array_equal(actual["tokenized_prompt_third"], previous["tokenized_prompt_alt"])
            for camera in actual["image"]:
                np.testing.assert_array_equal(actual["image"][camera], previous["image"][camera])
    counts = []
    for i in range(16):
        sample = mixed[i]
        assert sample["actions"].shape == sample["paired_actions"].shape == (10, 32)
        assert np.isfinite(sample["actions"]).all()
        assert np.isfinite(sample["paired_actions"]).all()
        negative = bool(sample["pair_is_negative"])
        counts.append(negative)
        if not negative:
            np.testing.assert_array_equal(sample["actions"], sample["paired_actions"])
        assert sample["tokenized_prompt_alt"].shape == sample["tokenized_prompt"].shape
        if c.model.verified_triplet_training:
            assert sample["tokenized_prompt_third"].shape == sample["tokenized_prompt"].shape
            if negative:
                assert not np.array_equal(sample["tokenized_prompt"], sample["tokenized_prompt_third"])
                assert not np.array_equal(sample["tokenized_prompt_alt"], sample["tokenized_prompt_third"])
                assert not np.array_equal(sample["tokenized_prompt"], sample["tokenized_prompt_alt"])
            else:
                np.testing.assert_array_equal(sample["tokenized_prompt"], sample["tokenized_prompt_third"])
    assert sum(counts) == 2
    # Every run must have literally equal data configuration; losses are the only switches.
    for r in runs[1:]:
        other = config.get_config(f"pi0_libero_goal_verified_r{r}")
        assert c.data == other.data
        assert c.batch_size == other.batch_size
        assert c.seed == other.seed
    p = Path(dc.verified_pair_dataset_path) / "manifest.json"
    print(
        json.dumps(
            {
                "runs": runs,
                "verified_triplet_training": c.model.verified_triplet_training,
                "all_verified_action_labels_match_r2": c.model.verified_triplet_training,
                "training_paraphrases_sha256": hashlib.sha256(Path(dc.paired_prompt_path).read_bytes()).hexdigest(),
                "base_samples": len(base),
                "mixed_pairs": len(mixed),
                "counterfactual_orientations": len(mixed.pairs),
                "manifest_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "first16_negative": counts,
                "data_equivalent_across_runs": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
