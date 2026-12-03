# OvercookedMARLPaper

Authhor note: This is the latest version of the paper, after the restart due to problems with the HeMAC enviorment.

Partner non-stationarity vs. diversity in cooperative MARL on JaxMARL [OvercookedV2](https://arxiv.org/html/2503.17821v1). Local checkout directory may still be `paperv6000`.

The layout `cramped_room_v2` has two ingredients and a recipe indicator, and each chef sees one cell around itself. Primary experiments use `demo_cook_simple`.

JAX does not publish NVIDIA GPU wheels for native Windows. `uv sync` in PowerShell installs the CPU build. The CUDA 13 build is installed in WSL Ubuntu, with the virtualenv on the Linux filesystem.

```powershell
uv sync
uv run python main.py
```

```bash
# Ubuntu WSL
curl -LsSf https://astral.sh/uv/install.sh | sh
cd /mnt/c/Users/ryan/Dev/paperv6000
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/paperv6000 uv sync
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/paperv6000 uv run python main.py
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/paperv6000 uv run python train.py
```

`train.py` is shared-parameter IPPO. Score is the sparse return, 20 per correct soup. The default run is `cramped_room_v2` with a one-cell view, 256 kitchens, and about 10 million timesteps.
