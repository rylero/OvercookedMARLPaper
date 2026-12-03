#!/bin/bash
# After the live m2_bal B_live finishes: train the four A cells, then ZSC + collapse.
# Waits — does not start a second JAX job while B_live is on the GPU.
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

blive_busy() {
  ps -ef | grep "[m]atrix.py --phase blive" | grep -q "m2_bal"
}

echo "=== m2_bal follow-on waiting for B_live $(date -Iseconds) ==="
while blive_busy || ! finished "${OUT}" 292; do
  sleep 30
done
echo "=== B_live ready, starting A cells $(date -Iseconds) ==="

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
    --tag matrix_m2_bal \
    --blive "${OUT}" \
    --out "${OUT}"
  echo "=== A ${schedule} K=${k} done $(date -Iseconds) ==="
done

echo "=== collapse eval on m2_bal $(date -Iseconds) ==="
uv run python -u eval_collapse.py --blive "${OUT}" --out "${OUT}/collapse.json"
echo "=== ZSC eval on m2_bal $(date -Iseconds) ==="
uv run python -u eval_zsc.py --blive "${OUT}" --out "${OUT}/zsc.json"
echo "=== m2_bal follow-on done $(date -Iseconds) ==="
