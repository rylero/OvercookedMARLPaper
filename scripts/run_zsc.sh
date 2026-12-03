#!/bin/bash
# Held-out ZSC + B_live snapshot retention for the finished M=2 A cells.
set -eu
trap '' HUP
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5

mkdir -p runs/matrix/m2
exec > >(tee -a runs/matrix/m2/zsc.log) 2>&1
echo "=== ZSC eval start $(date -Iseconds) ==="
uv run python -u eval_zsc.py --out runs/matrix/m2/zsc.json
echo "=== ZSC eval done $(date -Iseconds) ==="
