#!/bin/bash
# After the current protocol run exits, train K=2 and K=4 on the same budget.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000

echo "waiting for the current protocol_k.py process"
while pgrep -f "[p]ython protocol_k.py" >/dev/null; do
  sleep 30
done

python3 - <<'PY'
import json
path = "runs/protocol/k1/seed0/log.jsonl"
last = json.loads(open(path, encoding="utf-8").read().splitlines()[-1])
if last["update"] != 487:
    raise SystemExit(f"k=1 stopped at update {last['update']}, not launching k=2 or k=4")
print("k=1 finished", flush=True)
PY

echo "starting k=2"
uv run python protocol_k.py --k 2 --seed 0 --timesteps 8000000 --out runs/protocol
echo "starting k=4"
uv run python protocol_k.py --k 4 --seed 0 --timesteps 8000000 --out runs/protocol
echo "evaluating self-play"
uv run python protocol_k.py --eval --out runs/protocol
echo "follow-up done"
