#!/bin/bash
# Wait for the official trainer to write weights, then record a GIF.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PARAMS=runs/ippo/demo_cook_simple_jaxmarl_seed0/params.safetensors
echo "waiting for $PARAMS"
while [ ! -f "$PARAMS" ]; do
  sleep 10
done
# Let the trainer finish writing and release the GPU.
sleep 5
echo "recording jaxmarl gif"
uv run python -u record_jaxmarl_gif.py \
  --params "$PARAMS" \
  --out runs/ippo/demo_cook_simple_jaxmarl_seed0/episode.gif \
  --layout demo_cook_simple \
  --view 2 \
  --negative-rewards \
  --random-positions \
  --sample-recipe-on-delivery \
  --tries 8 \
  --fps 12
echo gif done
