#!/bin/bash
# After seeds 8-11 exit, train 12-15. Do not start a second train.py on the same GPU.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000

echo "waiting for train_partner_seeds / train.py to exit ($(date -Iseconds))"
while ps -ef | grep -E '[t]rain_partner_seeds.sh|[u]v run python -u train.py' >/dev/null; do
  sleep 30
done

echo "starting seeds 12-15 ($(date -Iseconds))"
bash scripts/train_partner_seeds.sh 12 13 14 15
echo "seeds 12-15 done ($(date -Iseconds))"
