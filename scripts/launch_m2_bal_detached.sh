#!/bin/bash
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
mkdir -p runs/matrix/m2_bal
if ps -ef | grep -E "matrix.py|run_m2_bal.sh" | grep -v grep >/dev/null; then
  echo "already running:"
  ps -ef | grep -E "matrix.py|run_m2_bal.sh" | grep -v grep
  exit 0
fi
setsid nohup bash scripts/run_m2_bal.sh </dev/null >>runs/matrix/m2_bal/nohup.out 2>&1 &
echo "detached pid $!"
sleep 1
ps -ef | grep -E "matrix.py|run_m2_bal.sh" | grep -v grep || true
