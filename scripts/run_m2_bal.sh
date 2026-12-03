#!/bin/bash
# Re-record B_live vs {seed0, seed5} with a stratified mix + per-partner advantage
# norm so the tape cannot silently drop one dialect. Do not train A until both
# partner waves climb. Finished runs/matrix/m2 is left untouched.
set -eu
trap '' HUP
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6

OUT=runs/matrix/m2_bal
mkdir -p "${OUT}"
exec > >(tee -a "${OUT}/queue.log") 2>&1

finished() {
  local dir="$1"
  local need="$2"
  local log="${dir}/log.jsonl"
  [[ -f "${log}" ]] || return 1
  python3 -c "
import json
lines=[ln for ln in open('${log}', encoding='utf-8') if ln.strip()]
print(json.loads(lines[-1])['update'] if lines else 0)
" | awk -v need="${need}" '{ exit !($1+0 >= need) }'
}

echo "=== M=2 balanced B_live start $(date -Iseconds) ==="

if finished "${OUT}" 292; then
  echo "=== skipping finished B_live ==="
else
  echo "=== B_live stratified {0,5} + group adv $(date -Iseconds) ==="
  uv run python -u matrix.py \
    --phase blive \
    --pool 0,5 \
    --tag matrix_m2_bal \
    --out "${OUT}" \
    --blive "${OUT}"
  echo "=== B_live done $(date -Iseconds) ==="
fi

echo "=== M=2 balanced B_live done $(date -Iseconds) ==="
echo "A cells + ZSC are launched by scripts/run_m2_bal_rest.sh"
