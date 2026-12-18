"""Small fixed-state render/dynamics probe; no policy or learned weights."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    arrays, cases = {}, []
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    for task_id in (0, 1):
        task = suite.get_task(task_id)
        env = OffScreenRenderEnv(
            bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
            camera_heights=256,
            camera_widths=256,
        )
        try:
            env.seed(7)
            env.reset()
            initial = suite.get_task_init_states(task_id)[0]
            obs = env.set_init_state(initial)
            for step in range(20):
                action = [0, 0, 0, 0, 0, 0, -1] if step < 10 else [0.04, 0.02, 0, 0, 0, 0, -1]
                obs, _, _, _ = env.step(action)
                if step not in (9, 19):
                    continue
                key = f"task{task_id}_step{step + 1}"
                for camera in ("agentview_image", "robot0_eye_in_hand_image"):
                    arrays[key + "/" + camera] = obs[camera].copy()
                arrays[key + "/state"] = np.concatenate(
                    [obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_gripper_qpos"]]
                )
            cases.append(
                {
                    "task_id": task_id,
                    "language": task.language,
                    "initial_sha256": hashlib.sha256(np.asarray(initial).tobytes()).hexdigest(),
                }
            )
        finally:
            env.close()
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "mujoco", "robosuite", "numba", "Pillow")}
    arrays["metadata"] = np.array(json.dumps({"cases": cases, "versions": versions, "seed": 7}))
    np.savez_compressed(args.output, **arrays)
    print(json.dumps({"output": args.output, "cases": cases, "versions": versions}))


if __name__ == "__main__":
    main()
