"""Train one SAC agent for one (variant, seed).

    uv run python -m pendulum_sac.train --variant fix --seed 0

SAC keeps every Stable-Baselines3 default hyperparameter, for every variant;
only the observation (see envs.py) differs between variants. Episode returns
during training are logged by SB3's Monitor to runs/<variant>/seed<n>/monitor.csv.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from pendulum_sac.envs import VARIANTS, make_env

TRAIN_SEEDS = (0, 1, 2)
TOTAL_STEPS = 50_000
RUNS_DIR = Path("runs")


def run_dir(variant: str, seed: int, runs_dir: str | Path = RUNS_DIR) -> Path:
    return Path(runs_dir) / variant / f"seed{seed}"


def make_model(env, seed: int | None) -> SAC:
    """SAC with all hyperparameters at their SB3 defaults. Do not add any here."""
    return SAC("MlpPolicy", env, seed=seed, device="cpu")


def train(variant: str, seed: int, steps: int = TOTAL_STEPS, runs_dir: str | Path = RUNS_DIR) -> float:
    """Train, save model.zip and monitor.csv in run_dir(); return wall-clock seconds."""
    start = time.perf_counter()
    # One thread per process: parallel runs don't fight over cores, and results
    # don't depend on how many cores the machine has.
    torch.set_num_threads(1)
    out = run_dir(variant, seed, runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    # A directory as filename -> SB3 writes <dir>/monitor.csv (not monitor.monitor.csv).
    env = Monitor(make_env(variant), str(out))
    model = make_model(env, seed)
    model.learn(total_timesteps=steps)
    model.save(out / "model.zip")
    env.close()
    return time.perf_counter() - start


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=TOTAL_STEPS)
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    a = p.parse_args()
    seconds = train(a.variant, a.seed, a.steps, a.runs_dir)
    print(f"{a.variant} seed {a.seed}: {a.steps} steps in {seconds:.0f} s -> {run_dir(a.variant, a.seed, a.runs_dir)}")


if __name__ == "__main__":
    main()
