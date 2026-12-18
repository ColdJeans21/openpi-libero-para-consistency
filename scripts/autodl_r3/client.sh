#!/bin/bash
set -eo pipefail
cd /root/autodl-tmp/openpi
source /root/autodl-tmp/openpi_env.sh
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/third_party/libero:$PWD/packages/openpi-client/src:$PWD"
out="$2"
py="$PWD/.venv-eval/bin/python"
run="$3"
case "$1" in
goal) exec "$py" examples/libero/main.py --args.host 127.0.0.1 --args.port 19431 --args.task-suite-name libero_goal --args.num-trials-per-task 10 --args.seed 7 --args.video-out-path "$out/videos" --args.summary-path "$out/libero_goal_seed7.json";;
para) exec "$py" examples/libero_para/eval_openpi.py --libero-para-root /root/autodl-tmp/LIBERO-Para --host 127.0.0.1 --port 19431 --gpu 0 --seed 7 --task-manifest "$PWD/examples/libero_para/validation_subset_v1_seed7.json" --model-name "$run-step$4" --output-dir "$out/libero_para_seed7";;
plus) exec "$py" examples/libero_plus/eval_language_openpi.py --libero-plus-root /root/autodl-tmp/LIBERO-plus --suite libero_goal --host 127.0.0.1 --port 19432 --gpu 0 --seed 7 --model-name "$run" --max-tasks -1 --output-dir "$out/plus_seed7";;
esac
