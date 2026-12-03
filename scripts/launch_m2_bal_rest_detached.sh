#!/bin/bash
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
mkdir -p runs/matrix/m2_bal
if ps -ef | grep -E "[r]un_m2_bal_rest.sh" >/dev/null; then
  echo "already waiting/running:"
  ps -ef | grep -E "[r]un_m2_bal_rest.sh"
  exit 0
fi
setsid nohup bash scripts/run_m2_bal_rest.sh </dev/null >>runs/matrix/m2_bal/rest_nohup.out 2>&1 &
echo "detached pid $!"
sleep 1
ps -ef | grep -E "[r]un_m2_bal_rest.sh" || true
