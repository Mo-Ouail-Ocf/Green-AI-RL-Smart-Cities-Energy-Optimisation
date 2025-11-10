# RL-CityLearn: Multi-Agent Energy Management

## Problem and Environment Overview

The CityLearn challenge (2023 Phase 2) simulates a district of 9 commercial buildings in New Orleans, USA. The goal is to use reinforcement learning (RL) to manage energy storage systems (like batteries) and HVAC controls to minimize costs and carbon emissions while meeting demand. 

Key elements:
- **Observations**: Weather data, building loads, energy prices, battery states (e.g., SOC - state of charge).
- **Actions**: Continuous controls for charging/discharging batteries and adjusting HVAC setpoints (bounded, e.g., [-1, 1]).
- **Rewards**: Negative costs (electricity + carbon + peak demand penalties); episodes run over 8760 hourly steps (1 year).
- **Multi-Agent**: One agent per building; independent policies coordinate implicitly via shared grid.
- **Challenge**: Sparse rewards, long horizons, and inter-agent dependencies make learning hard—agents must balance local optimization with global grid stability.

This setup uses RLlib's SAC for training, with wrappers for stable learning.

## Quick Start with uv

uv is a fast Python tool for managing projects and dependencies. It handles virtualenvs, installs, and syncs automatically.

### 1. Install uv
Download and install uv globally (one-time):
- On macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- On Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`
- Verify: `uv --version`

### 2. Setup Project
```bash
# Clone or init repo
git clone  <link-to-repo> 
cd rl-citylearn

# Init with uv (creates pyproject.toml and .venv)
uv init --python 3.9

# Install and sync deps (creates lockfile for reproducibility)
uv add citylearn==2.5.0 ray[rllib]==2.10.0 torch gymnasium
uv sync
```

This sets up a `.venv` with all packages. Activate if needed: `source .venv/bin/activate` (or `.venv\Scripts\activate` on Windows).

### 3. Run Training
```bash
uv run python train.py
```

- Trains SAC agents for `N_EPISODES` iterations.
- Evaluates every 10 steps, exporting UI data to `./outputs/ui_exports/`.
- Outputs: Console logs for rewards; check exports for simulations.
- Use https://citylearnui.netlify.app/admin/rec-dashboard to visualize results.

## Configuration Tips
- For faster training: Edit `train.py` to add `num_rollout_workers=4` in config.
- Scale rewards if flat: Add a `RewardScaler` wrapper (scale=0.001).
- Visualize: Use CityLearn UI on exported `SimulationData` folders.

## Troubleshooting
- Flat rewards: Increase batch size to 1024; try PPO instead of SAC.
- No exports: Add `eval_env.render(); eval_env.close()` after eval loops.
- Deprecations: Update Ray via `uv add --upgrade ray[rllib]`.

See CityLearn docs for schema details: https://intelligent-environments-lab.github.io/CityLearn/. MIT License.