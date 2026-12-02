"""Evaluate trained agents and a random policy on the held-out reset seeds.

    uv run python -m pendulum_sac.evaluate

Writes results/eval_returns.csv (one row per episode), results/summary.csv and
results/summary.md (mean and std of the return per training seed, per variant,
and for the random policy).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Callable, Sequence

import gymnasium as gym
import numpy as np
import pandas as pd

from pendulum_sac.envs import VARIANTS, make_env

# Held-out episodes: one episode per reset seed. Training never resets with these.
EVAL_SEEDS: tuple[int, ...] = tuple(range(1000, 1020))
TARGET = -250.0  # TASK.md: every full seed's mean evaluation return must be above this
RUNS_DIR = Path("runs")
RESULTS_DIR = Path("results")

OBSERVATION = {
    "random": "-",
    "full": "[cos θ, sin θ, θ̇]",
    "no_vel": "[cos θ, sin θ]",
    "fix": "[cos θ₋₁, sin θ₋₁, cos θ, sin θ]",
}


def run_episode(env: gym.Env, act: Callable[[np.ndarray], np.ndarray], seed: int) -> float:
    """Play one episode from env.reset(seed=seed) and return its undiscounted return."""
    obs, _ = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, _ = env.step(act(obs))
        total += float(reward)
        done = terminated or truncated
    return total


def evaluate_model(model, variant: str, seeds: Sequence[int] = EVAL_SEEDS) -> list[float]:
    """Deterministic-action returns of `model` on `variant`, one episode per seed."""
    env = make_env(variant)
    act = lambda obs: model.predict(obs, deterministic=True)[0]  # noqa: E731
    return [run_episode(env, act, s) for s in seeds]


def evaluate_random(seeds: Sequence[int] = EVAL_SEEDS) -> list[float]:
    """Uniform random actions on the same episodes; action_space.seed(s) makes it reproducible."""
    env = make_env("full")
    returns = []
    for s in seeds:
        env.action_space.seed(s)
        returns.append(run_episode(env, lambda _obs: env.action_space.sample(), s))
    return returns


def find_runs(runs_dir: str | Path, variant: str) -> list[tuple[int, Path]]:
    """[(seed, run directory)] for every runs/<variant>/seed<n>/ that has a model.zip."""
    found = []
    for d in (Path(runs_dir) / variant).glob("seed*"):
        m = re.fullmatch(r"seed(\d+)", d.name)
        if m and (d / "model.zip").exists():
            found.append((int(m.group(1)), d))
    return sorted(found)


def evaluate_all(runs_dir: str | Path = RUNS_DIR) -> pd.DataFrame:
    """One row per episode: agent, train_seed (empty for random), eval_seed, return."""
    from stable_baselines3 import SAC

    rows = []
    for variant in VARIANTS:
        for seed, d in find_runs(runs_dir, variant):
            model = SAC.load(d / "model.zip", device="cpu")
            for s, r in zip(EVAL_SEEDS, evaluate_model(model, variant)):
                rows.append((variant, seed, s, r))
    for s, r in zip(EVAL_SEEDS, evaluate_random()):
        rows.append(("random", None, s, r))
    df = pd.DataFrame(rows, columns=["agent", "train_seed", "eval_seed", "return"])
    df["train_seed"] = df["train_seed"].astype("Int64")  # written as an empty cell for random
    return df


def summarize(ev: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample std (n-1) of the return: random, each (variant, seed), and each
    variant over all its seeds pooled."""

    def row(agent, seed_label, returns):
        r = np.asarray(returns, dtype=float)
        return {
            "agent": agent,
            "observation": OBSERVATION[agent],
            "train_seed": seed_label,
            "episodes": len(r),
            "mean_return": r.mean(),
            "std_return": r.std(ddof=1),
        }

    rows = [row("random", "", ev.loc[ev.agent == "random", "return"])]
    for variant in VARIANTS:
        sub = ev[ev.agent == variant]
        if sub.empty:
            continue
        for seed, g in sub.groupby("train_seed"):
            rows.append(row(variant, str(int(seed)), g["return"]))
        rows.append(row(variant, "all", sub["return"]))
    return pd.DataFrame(rows)


def to_markdown(summary: pd.DataFrame) -> str:
    first, last = min(EVAL_SEEDS), max(EVAL_SEEDS)
    lines = [
        f"Evaluation return per agent: deterministic actions, one episode per reset seed "
        f"{first}-{last} ({len(EVAL_SEEDS)} held-out episodes). Std is the sample standard "
        f"deviation (n−1) over the {len(EVAL_SEEDS)} episodes; the \"all\" rows pool every "
        f"training seed of a variant, so their std is over all of those episodes (see Episodes). "
        f"Target: mean > {TARGET:.0f}.",
        "",
        "| Agent | Observation | Train seed | Episodes | Mean return | Std | Mean > target |",
        "|---|---|---|---:|---:|---:|:---:|",
    ]
    for r in summary.itertuples(index=False):
        bold = "**" if r.train_seed == "all" else ""
        meets = "–" if r.agent == "random" else ("yes" if r.mean_return > TARGET else "no")
        lines.append(
            f"| {bold}{r.agent}{bold} | {r.observation} | {bold}{r.train_seed or '–'}{bold} | {r.episodes} "
            f"| {bold}{r.mean_return:.1f}{bold} | {r.std_return:.1f} | {meets} |"
        )
    return "\n".join(lines) + "\n"


def main(runs_dir: str | Path = RUNS_DIR, results_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ev = evaluate_all(runs_dir)
    ev.to_csv(results_dir / "eval_returns.csv", index=False)
    summary = summarize(ev)
    summary.to_csv(results_dir / "summary.csv", index=False)
    (results_dir / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = p.parse_args()
    print(to_markdown(main(a.runs_dir, a.results_dir)))
