#!/bin/bash
# Official JaxMARL IPPO-RNN trainer, paper hyperparameters, Demo Cook Simple.
set -eu
cd /mnt/c/Users/ryan/Dev/paperv6000/baselines/IPPO
export PATH="/root/.local/bin:${PATH}"
export UV_PROJECT_ENVIRONMENT=/root/.venvs/paperv6000
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HYDRA_FULL_ERROR=1
mkdir -p /mnt/c/Users/ryan/Dev/paperv6000/runs/ippo
echo "starting official jaxmarl paper trainer"
uv run python -u ippo_rnn_overcooked_v2.py hydra.job.chdir=false \
  > /mnt/c/Users/ryan/Dev/paperv6000/runs/ippo/sweep_jaxmarl.log 2>&1
echo jaxmarl paper trainer done
