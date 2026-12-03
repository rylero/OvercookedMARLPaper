#!/bin/bash
# Record B_live vs {seed0, seed5}, then train A on i.i.d. / block K=1 / K=32.
set -eu
trap '' HUP
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6

OUT=runs/matrix/m2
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

echo "=== M=2 queue start $(date -Iseconds) ==="

if finished "${OUT}" 292; then
  echo "=== skipping finished B_live ==="
else
  echo "=== B_live vs pool 0,5 $(date -Iseconds) ==="
  uv run python -u matrix.py \
    --phase blive \
    --pool 0,5 \
    --out "${OUT}" \
    --blive "${OUT}"
  echo "=== B_live done $(date -Iseconds) ==="
fi

for spec in "iid 1" "block 1" "iid 32" "block 32"; do
  set -- ${spec}
  schedule="$1"
  k="$2"
  cell="${OUT}/${schedule}_k${k}"
  if finished "${cell}" 292; then
    echo "=== skipping finished A ${schedule} K=${k} ==="
    continue
  fi
  echo "=== A ${schedule} K=${k} $(date -Iseconds) ==="
  uv run python -u matrix.py \
    --phase subject \
    --schedule "${schedule}" \
    --k "${k}" \
    --blive "${OUT}" \
    --out "${OUT}"
  echo "=== A ${schedule} K=${k} done $(date -Iseconds) ==="
done

echo "=== M=2 queue done $(date -Iseconds) ==="
