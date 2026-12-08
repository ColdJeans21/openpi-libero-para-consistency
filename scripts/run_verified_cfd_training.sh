#!/usr/bin/env bash
# Launch only after verified collection and source tests have passed.
set -Eeuo pipefail
cd /home/gml/xz/openpi
# User services do not inherit the interactive shell PATH. Evaluation uses uv.
export PATH="${HOME}/.local/bin:${PATH}"
command -v uv >/dev/null || { echo "uv is required for downstream evaluation" >&2; exit 1; }
PHASE="${1:-all}"
[[ "$PHASE" =~ ^(smoke|all)$ ]]
START_R="${START_R:-0}"
END_R="${END_R:-2}"
[[ "$START_R" =~ ^[01234]$ && "$END_R" =~ ^[01234]$ && "$START_R" -le "$END_R" ]]
TRAIN_SEED="${TRAIN_SEED:-42}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
[[ "$TRAIN_SEED" =~ ^[0-9]+$ && "$RUN_SUFFIX" =~ ^[a-zA-Z0-9_]*$ ]]
# A changed seed must never resume or overwrite a historical seed42 experiment.
[[ "$TRAIN_SEED" == 42 || "$RUN_SUFFIX" == "_seed${TRAIN_SEED}" ]]
LOG="${VERIFIED_LOG_DIR:-logs/verified_cfd_v2}"
PROTOCOL="${VERIFIED_PROTOCOL:-examples/libero_triplets/verified_protocol_v2.md}"
DATA=/data/openpi_triplets/verified_initial_pairs_v2
SSD=/data/openpi_checkpoints
mkdir -p "$LOG" logs/verified_cfd_v2
exec 9>logs/verified_cfd_v2/runner.lock
flock 9
trap 'echo FAILED_CHECK_LOGS > "$LOG/STATUS"' ERR
[[ "$(findmnt -n -o TARGET --target "$SSD")" == /data ]]
# Assignment propagates NVML failure; an unavailable driver is not an idle GPU.
gpu_processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
[[ -z "$gpu_processes" ]] || { echo 'GPU busy; not starting'; exit 1; }
python3 - "$DATA/manifest.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
assert m['completed'] and len(m['shards']) >= 20
PY
# Actual transformed dataset validation before loading large weights.
JAX_PLATFORMS=cpu .venv/bin/python scripts/check_verified_cfd_data.py --runs $(seq "$START_R" "$END_R") > "$LOG/data_check.json"
run_train() {
  local cfg="$1" run="$2" steps="$3" target link provenance save_interval keep_period
  save_interval="$steps"
  keep_period="$steps"
  if [[ "$steps" == 30000 ]]; then save_interval=1000; keep_period=5000; fi
  target="$SSD/$cfg/$run"
  provenance="${target}.provenance"
  link="$PWD/checkpoints/$cfg/$run"
  if [[ -f "$provenance/TRAINING_SEED.txt" ]]; then
    [[ "$(cat "$provenance/TRAINING_SEED.txt")" == "$TRAIN_SEED" ]] || { echo 'Seed mismatch'; return 1; }
  elif [[ -d "$target" && "$TRAIN_SEED" != 42 ]]; then
    echo "Existing non-default seed run lacks seed provenance: $target"; return 1
  fi
  mkdir -p "$(dirname "$target")" "$(dirname "$link")"
  if [[ -L "$link" ]]; then [[ "$(readlink "$link")" == "$target" ]];
  elif [[ -e "$link" ]]; then echo "Unexpected checkpoint path $link"; return 1;
  else ln -s "$target" "$link"; fi
  if [[ ! -f "$target/$((steps-1))/_CHECKPOINT_METADATA" ]]; then
    local resume=()
    if [[ -d "$target" ]]; then
      if find "$target" -regextype posix-extended -maxdepth 2 -regex "$target/[0-9]+/_CHECKPOINT_METADATA" -print -quit | read -r _; then resume=(--resume);
      else echo "Incomplete directory without resumable checkpoint: $target"; return 1; fi
    fi
    local wandb=(--no-wandb-enabled)
    if [[ "$steps" == 30000 ]]; then wandb=(--wandb-enabled); fi
    mkdir -p "$provenance"
    printf '%s\n' "$TRAIN_SEED" > "$provenance/TRAINING_SEED.txt"
    if [[ ! -f "$provenance/CODE_START_COMMIT.txt" ]]; then
      git rev-parse HEAD > "$provenance/CODE_START_COMMIT.txt"
      cp "$PROTOCOL" "$provenance/EXPERIMENT_PROTOCOL.md"
      cp "$DATA/manifest.json" "$provenance/VERIFIED_DATA_MANIFEST.json"
      cp "$LOG/data_check.json" "$provenance/DATA_CHECK.json"
      printf 'config=%s\nrun=%s\nbase=pi0_base\nnum_workers=%s\nprotocol=%s\n' "$cfg" "$run" "${OPENPI_NUM_WORKERS:-2}" "$PROTOCOL" > "$provenance/RUN_LABEL.txt"
    fi
    echo "TRAINING $run" > "$LOG/STATUS"
    if [[ -f "$LOG/train_$run.log" ]]; then
      cp "$LOG/train_$run.log" "$LOG/train_$run.log.before_$(date +%Y%m%d_%H%M%S)"
    fi
    env CUDA_VISIBLE_DEVICES=0,1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
      MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 OPENPI_CHECKPOINT_TRIM_HOST=1 \
      OPENPI_CHECKPOINT_IO_GB=4 OPENPI_CHECKPOINT_WAIT=1 OPENPI_CHECKPOINT_SAVE_FIRST_STEP=1 \
      OPENPI_CHECKPOINT_STARTUP_STEPS="${OPENPI_CHECKPOINT_STARTUP_STEPS:-1}" \
      WANDB_MODE="${WANDB_MODE:-online}" WANDB_ENTITY=xzzsryouxiwang-shenzhen-university \
      .venv/bin/python scripts/train.py "$cfg" --checkpoint-base-dir "$SSD" --exp-name "$run" \
      --num-train-steps "$steps" --save-interval "$save_interval" --keep-period "$keep_period" \
      --num-workers "${OPENPI_NUM_WORKERS:-2}" --seed "$TRAIN_SEED" \
      --log-interval 1 "${wandb[@]}" "${resume[@]}" > "$LOG/train_$run.log" 2>&1
  fi
  test -f "$target/$((steps-1))/_CHECKPOINT_METADATA"
  if [[ -d "$provenance" ]]; then cp "$provenance/"* "$target/"; fi
  # Reject nonfinite optimizer/loss traces rather than queue the full experiment.
  .venv/bin/python - "$LOG/train_$run.log" <<'PY'
import re,sys
s=open(sys.argv[1]).read()
assert re.search(r'Step \d+:',s), 'No training-step metrics'
assert not re.search(r'(?:loss[^:=,]*|grad_norm)\s*[:=]\s*(?:nan|inf)\b',s,re.I), 'Nonfinite training metrics'
PY
  cp "$PROTOCOL" "$target/EXPERIMENT_PROTOCOL.md"
  cp "$DATA/manifest.json" "$target/VERIFIED_DATA_MANIFEST.json"
  cp "$LOG/data_check.json" "$target/DATA_CHECK.json"
  git rev-parse HEAD > "$target/CODE_COMMIT.txt"
  git diff -- src/openpi scripts examples/libero_triplets > "$target/WORKTREE.patch"
  nvidia-smi > "$target/GPU.txt"
  printf 'config=%s\nrun=%s\nbase=pi0_base\nnum_workers=%s\nprotocol=%s\n' "$cfg" "$run" "${OPENPI_NUM_WORKERS:-2}" "$PROTOCOL" > "$target/RUN_LABEL.txt"
}
for r in 0 1 2 3 4; do
  (( r >= START_R && r <= END_R )) || continue
  cfg="pi0_libero_goal_verified_r$r"
  run="verified_r${r}_smoke20${RUN_SUFFIX}"
  if [[ ! -f "$SSD/$cfg/$run/SMOKE_PASSED" ]]; then
    run_train "$cfg" "$run" 20
    date --iso-8601=seconds > "$SSD/$cfg/$run/SMOKE_PASSED"
  fi
done
echo ALL_GPU_SMOKES_PASSED > "$LOG/STATUS"
[[ "$PHASE" == all ]] || exit 0
for r in 0 1 2 3 4; do
  (( r >= START_R && r <= END_R )) || continue
  cfg="pi0_libero_goal_verified_r$r"
  run="verified_r${r}_30k${RUN_SUFFIX}"
  run_train "$cfg" "$run" 30000
  echo "EVALUATING $run" > "$LOG/STATUS"
  env RUN_NAME="$run" CONFIG_NAME="$cfg" CHECKPOINT_ROOT="$PWD/checkpoints/$cfg/$run" \
    STEPS_STRING=29999 SERVER_GPU=1 CLIENT_GPU=0 PORT=8000 SEED=7 GOAL_TRIALS=10 \
    bash scripts/run_libero_goal_para_validation.sh
  env RUN_SPECS_OVERRIDE="$run|$cfg|$PWD/checkpoints/$cfg/$run/29999" bash scripts/run_libero_plus_language_eval.sh
  python3 scripts/summarize_language_experiments.py
  # Report generation reads raw summaries and leaves missing scores blank.
done
echo "R${START_R}_THROUGH_R${END_R}_TRAIN_AND_EVAL_COMPLETE" > "$LOG/STATUS"
python3 scripts/summarize_language_experiments.py
