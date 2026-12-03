#!/bin/bash
# Serve the dashboard in its own session so it survives the Cursor parent dying.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
mkdir -p runs
if ps -ef | grep -E "[d]ashboard.py --watch" >/dev/null; then
  echo "already running:"
  ps -ef | grep -E "[d]ashboard.py --watch"
  exit 0
fi
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
setsid nohup uv run python -u dashboard.py --watch --family matrix --host 127.0.0.1 --port 8765 \
  </dev/null >>runs/dashboard.log 2>&1 &
echo "detached pid $!"
sleep 1
ps -ef | grep -E "[d]ashboard.py --watch" || true
