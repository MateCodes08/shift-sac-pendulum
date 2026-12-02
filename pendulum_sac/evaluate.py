"""Evaluate trained agents and a random policy on the held-out reset seeds."""

from __future__ import annotations

from typing import Callable, Sequence

import gymnasium as gym
import numpy as np

from pendulum_sac.envs import make_env

# Held-out episodes: one episode per reset seed. Training never resets with these.
EVAL_SEEDS: tuple[int, ...] = tuple(range(1000, 1020))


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
