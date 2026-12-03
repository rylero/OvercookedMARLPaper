#!/bin/bash
# Train converged Demo Cook Simple (fixed paper recipe) partner seeds and update the SP/XP matrix after each seed.
# Incomplete runs with a params checkpoint are resumed instead of restarted.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
mkdir -p runs/ippo

SEEDS="${*:-1 2 3}"

for seed in ${SEEDS}; do
  run_dir="runs/ippo/demo_cook_simple_fixed_seed${seed}"
  log_jsonl="${run_dir}/log.jsonl"
  params="${run_dir}/params.safetensors"
  extra=()
  if [[ -f "${log_jsonl}" && -f "${params}" ]]; then
    last_update=$(python3 -c "import json; lines=[ln for ln in open('${log_jsonl}', encoding='utf-8') if ln.strip()]; print(json.loads(lines[-1])['update'] if lines else 0)")
    if [[ "${last_update}" -ge 457 ]]; then
      echo "=== skipping finished seed ${seed} (update ${last_update}) ==="
      continue
    fi
    extra+=(--resume --max-timesteps 29949952)
    echo "=== resuming fixed seed ${seed} from update ${last_update} ($(date -Iseconds)) ==="
  else
    echo "=== starting fixed seed ${seed} ($(date -Iseconds)) ==="
  fi
  uv run python -u train.py \
    --layout demo_cook_simple \
    --view 2 \
    --negative-rewards \
    --random-positions \
    --sample-recipe-on-delivery \
    --arch paper \
    --timesteps 29949952 \
    --envs 256 \
    --steps 256 \
    --minibatches 64 \
    --epochs 4 \
    --lr 0.00025 \
    --lr-decay cosine \
    --grad-norm 0.25 \
    --warmup 0.05 \
    --tag fixed \
    --seed "${seed}" \
    --shaping-horizon 15000000 \
    --ent-coef 0.01 \
    "${extra[@]}" \
    >> "runs/ippo/sweep_fixed_seed${seed}.log" 2>&1
  echo "=== finished fixed seed ${seed} ($(date -Iseconds)) ==="
  uv run python -u eval_xp.py | tee -a runs/ippo/xp_eval.log
done
echo "=== all requested seeds done ($(date -Iseconds)) ==="
