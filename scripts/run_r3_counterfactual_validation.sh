#!/usr/bin/env bash
# Reuse final E07/R3 weights on the entire frozen counterfactual test split.
set -Eeuo pipefail
cd /home/gml/xz/openpi
ROOT="$PWD"
OUT="$ROOT/reports/r3_counterfactual_20261219"
LOG="$ROOT/logs/r3_counterfactual_20261219"
mkdir -p "$OUT" "$LOG"
exec 9>"$LOG/runner.lock"
flock -n 9
checkpoint_teacher="$ROOT/checkpoints/pi0_libero_goal_lora_consistency/teacher_consistency_lam1_30k/29999"
checkpoint_r3="$ROOT/checkpoints/pi0_libero_goal_verified_r3/verified_r3_30k/29999"
for checkpoint in "$checkpoint_teacher" "$checkpoint_r3"; do
  test -f "$checkpoint/_CHECKPOINT_METADATA"
done
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo WAITING_FOR_LOCAL_GPU > "$LOG/STATUS"
  sleep 10
done
servers=()
clients=()
cleanup() {
  for pid in "${servers[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  for name in openpi-r3-cf-teacher-1219 openpi-r3-cf-r3-1219; do
    docker stop -t 10 "$name" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT
trap 'echo FAILED > "$LOG/STATUS"' ERR
trap 'exit 130' INT TERM
echo STARTING > "$LOG/STATUS"
for model in teacher r3; do
  checkpoint="$checkpoint_teacher"; port=18531
  if [[ "$model" == r3 ]]; then checkpoint="$checkpoint_r3"; port=18532; fi
  python3 - "$port" <<'PY'
import socket,sys
with socket.socket() as s:s.bind(('127.0.0.1',int(sys.argv[1])))
PY
  setsid env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 \
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    .venv/bin/python -u scripts/serve_attention_policy.py --model "$model" --checkpoint "$checkpoint" \
      --beta 0 --port "$port" > "$LOG/${model}_server.log" 2>&1 < /dev/null &
  pid=$!; servers+=("$pid")
  ready=0
  for _ in $(seq 1 150); do
    kill -0 "$pid"
    if python3 - "$port" <<'PY'
import socket,sys
with socket.socket() as s:
 s.settimeout(.2);sys.exit(s.connect_ex(('127.0.0.1',int(sys.argv[1]))))
PY
    then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]]
  docker run --rm --name "openpi-r3-cf-${model}-1219" --gpus device=1 --network host \
    -e MUJOCO_GL=egl -e MUJOCO_EGL_DEVICE_ID=0 -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e PYOPENGL_PLATFORM=egl -e PYTHONUNBUFFERED=1 \
    -e PYTHONPATH=/app/src:/app/packages/openpi-client/src:/app/third_party/libero \
    -v "$ROOT:/app" --entrypoint /.venv/bin/python libero:latest \
    /app/examples/libero_attention/eval_counterfactual.py \
      --manifest /app/examples/libero_attention/manifest_v1.json \
      --output-dir "/app/reports/r3_counterfactual_20261219/$model" \
      --audit-dir "/app/reports/r3_counterfactual_20261219/${model}_scene_audit" \
      --split test --model "$model" --beta 0 --port "$port" \
      > "$LOG/${model}_eval.log" 2>&1 &
  clients+=("$!")
done
echo RUNNING_BOTH_160_EPISODES > "$LOG/STATUS"
for i in 0 1; do
  wait "${clients[$i]}"
  kill -TERM -- "-${servers[$i]}" 2>/dev/null || true
done
.venv/bin/python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);a=r/'teacher_scene_audit';b=r/'r3_scene_audit'
assert {p.name for p in a.glob('*.json')}=={p.name for p in b.glob('*.json')}
assert len(list(a.glob('*.json')))==40
assert all(json.loads(p.read_text())==json.loads((b/p.name).read_text()) for p in a.glob('*.json'))
for model in ['teacher','r3']:
 s=json.loads((r/model/'summary.json').read_text())
 assert s['complete'] and s['total_episodes']==160
(r/'paired_audit_verified.json').write_text(json.dumps({'identical_initial_states':40,'episodes_per_model':160,'verified':True},indent=2))
PY
echo COMPLETE > "$LOG/STATUS"
