#!/bin/bash
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
mkdir -p runs/matrix/m2
if ps -ef | grep -E "[e]val_collapse.py|[r]un_collapse.sh" >/dev/null; then
  echo "already running:"
  ps -ef | grep -E "[e]val_collapse.py|[r]un_collapse.sh"
  exit 0
fi
setsid nohup bash scripts/run_collapse.sh </dev/null >>runs/matrix/m2/collapse_nohup.out 2>&1 &
echo "detached pid $!"
sleep 1
ps -ef | grep -E "[e]val_collapse.py|[r]un_collapse.sh" || true
