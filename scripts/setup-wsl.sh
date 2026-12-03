#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"

uv --version
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

cd /mnt/c/Users/ryan/Dev/paperv6000
mkdir -p "${HOME}/.venvs"
export UV_PROJECT_ENVIRONMENT="${HOME}/.venvs/paperv6000"
uv sync
uv run python -c "import jax; print(jax.__version__); print(jax.default_backend()); print(jax.devices())"
