#!/bin/bash
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.2
uv run python -u record_gif.py \
  --arch paper \
  --params runs/ippo/demo_cook_simple_paper_seed0/params.safetensors \
  --out runs/ippo/demo_cook_simple_paper_seed0/episode.gif \
  --layout demo_cook_simple \
  --view 2 \
  --negative-rewards \
  --random-positions \
  --sample-recipe-on-delivery \
  --tries 8 \
  --fps 12
