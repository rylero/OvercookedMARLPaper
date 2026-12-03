#!/bin/bash
# Paper Demo Cook with official apply structure: vmapped CNN, split heads,
# 64 minibatches, cosine LR.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p runs/ippo

echo "starting fixed"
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
  --shaping-horizon 15000000 \
  --ent-coef 0.01 \
  > runs/ippo/sweep_fixed.log 2>&1
echo fixed done
