import json
from pathlib import Path

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np

suite = benchmark.get_benchmark_dict()["libero_goal"]()
task = suite.get_task(0)
env = OffScreenRenderEnv(
    bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
    camera_heights=256,
    camera_widths=256,
)
env.seed(7)
env.reset()
obs = env.set_init_state(suite.get_task_init_states(0)[0])
for _i in range(10):
    obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
assert obs["agentview_image"].shape == (256, 256, 3)
np.savez(
    "/root/autodl-tmp/artifacts/r3_continue_1217/fresh.npz",
    image=obs["agentview_image"][::-1, ::-1],
    wrist=obs["robot0_eye_in_hand_image"][::-1, ::-1],
    pos=obs["robot0_eef_pos"],
    quat=obs["robot0_eef_quat"],
    gripper=obs["robot0_gripper_qpos"],
    prompt=task.language,
)
env.close()
print(json.dumps({"egl_rollout_steps": 10, "image_shape": [256, 256, 3], "task": task.language, "passed": True}))
fresh = np.load("/root/autodl-tmp/artifacts/r3_continue_1217/fresh.npz")
old = Path("/root/autodl-tmp/logs/smoke_observation.npz")
diffs = {}
if old.exists():
    ref = np.load(old)
    for key in ["image", "wrist", "pos", "quat", "gripper"]:
        diffs[key] = float(np.abs(fresh[key].astype(float) - ref[key].astype(float)).mean())
Path("/root/autodl-tmp/artifacts/r3_continue_1217/egl.json").write_text(
    json.dumps({"task": str(fresh["prompt"]), "mae_vs_cloud_smoke": diffs})
)
