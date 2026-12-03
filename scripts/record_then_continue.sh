#!/bin/bash
# Wait for the paper run to finish, record a GIF, then continue the sweep.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "waiting for paper to finish"
while ! grep -q '^stopped ' runs/ippo/sweep_paper.log 2>/dev/null; do
  sleep 5
done
echo "paper finished"

# Stop the original sweep so it does not start noshape on the GPU.
pkill -f '[s]weep_demo_cook.sh' || true
pkill -f '[t]rain.py' || true
sleep 2

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
echo "recording gif"
bash scripts/record_paper_gif.sh

echo "starting noshape"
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
  --minibatches 8 \
  --epochs 4 \
  --lr 0.00025 \
  --grad-norm 0.25 \
  --warmup 0.05 \
  --tag noshape \
  --shaping-horizon 0 \
  --ent-coef 0.01 \
  > runs/ippo/sweep_noshape.log 2>&1

echo "starting ent"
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
  --minibatches 8 \
  --epochs 4 \
  --lr 0.00025 \
  --grad-norm 0.25 \
  --warmup 0.05 \
  --tag ent \
  --shaping-horizon 15000000 \
  --ent-coef 0.04 \
  > runs/ippo/sweep_ent.log 2>&1

echo sweep done
