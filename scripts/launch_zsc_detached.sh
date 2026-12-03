#!/bin/bash
# Run ZSC eval in its own session so it survives the Cursor parent dying.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
mkdir -p runs/matrix/m2
if ps -ef | grep -E "[e]val_zsc.py|[r]un_zsc.sh" >/dev/null; then
  echo "already running:"
  ps -ef | grep -E "[e]val_zsc.py|[r]un_zsc.sh"
  exit 0
fi
setsid nohup bash scripts/run_zsc.sh </dev/null >>runs/matrix/m2/zsc_nohup.out 2>&1 &
echo "detached pid $!"
sleep 1
ps -ef | grep -E "[e]val_zsc.py|[r]un_zsc.sh" || true
