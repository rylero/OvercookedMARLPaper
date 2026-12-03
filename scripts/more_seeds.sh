#!/bin/bash
# Extra seeds for cross-play. Seed 0 is already trained for K=1, 2, and 4.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000

if pgrep -f "[p]ython protocol_k.py" >/dev/null; then
  echo "a protocol run is already active"
  exit 1
fi

for seed in 1 2; do
  for k in 1 2 4; do
    echo "starting k=${k} seed=${seed}"
    uv run python protocol_k.py --k "${k}" --seed "${seed}" --timesteps 8000000 --out runs/protocol
  done
  echo "evaluating with seeds finished so far"
  uv run python protocol_k.py --eval --out runs/protocol
done
echo "extra seeds done"
