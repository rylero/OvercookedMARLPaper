#!/bin/bash
# Demo Cook IPPO, one run after another, so the GPU is not shared.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p runs/ippo

common=(
  uv run python -u train.py
  --layout demo_cook_simple
  --view 2
  --negative-rewards
  --random-positions
  --sample-recipe-on-delivery
  --arch paper
  --timesteps 29949952
  --envs 256
  --steps 256
  --minibatches 8
  --epochs 4
  --lr 0.00025
  --grad-norm 0.25
  --warmup 0.05
)

echo "starting paper"
"${common[@]}" --tag paper --shaping-horizon 15000000 --ent-coef 0.01 \
  > runs/ippo/sweep_paper.log 2>&1
echo "starting ent"
"${common[@]}" --tag ent --shaping-horizon 15000000 --ent-coef 0.04 \
  > runs/ippo/sweep_ent.log 2>&1
echo "starting noshape"
"${common[@]}" --tag noshape --shaping-horizon 0 --ent-coef 0.01 \
  > runs/ippo/sweep_noshape.log 2>&1
echo sweep done
