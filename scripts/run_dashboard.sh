#!/bin/bash
# Rebuild the dashboard HTML from current logs. Pass --watch to serve.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
uv run python -u dashboard.py --root runs --out runs/dashboard.html --family matrix "$@"
