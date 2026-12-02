"""Evaluation runs exactly the held-out episodes, and the random baseline is reproducible."""

import gymnasium as gym
import numpy as np
import pytest

import pendulum_sac.evaluate as evaluate
from pendulum_sac.envs import make_env

HELD_OUT = list(range(1000, 1020))


class SeedRecorder(gym.Wrapper):
    """Records the seed of every reset and the length of every episode."""

    def __init__(self, env):
        super().__init__(env)
        self.reset_seeds, self.lengths = [], []

    def reset(self, **kwargs):
        self.reset_seeds.append(kwargs.get("seed"))
        self.lengths.append(0)
        return self.env.reset(**kwargs)

    def step(self, action):
        self.lengths[-1] += 1
        return self.env.step(action)


@pytest.fixture
def recorders(monkeypatch):
    """Make evaluate.py build recorder-wrapped envs; returns the list of recorders."""
    made = []

    def recording_make_env(variant):
        env = SeedRecorder(make_env(variant))
        made.append(env)
        return env

    monkeypatch.setattr(evaluate, "make_env", recording_make_env)
    return made


class ZeroTorqueModel:
    """Stands in for an SB3 model; records how predict() was called."""

    def __init__(self):
        self.deterministic_flags = []

    def predict(self, obs, deterministic=False):
        self.deterministic_flags.append(deterministic)
        return np.zeros(1, dtype=np.float32), None


def test_eval_seeds_are_1000_to_1019():
    assert list(evaluate.EVAL_SEEDS) == HELD_OUT


@pytest.mark.parametrize("variant", ["full", "no_vel", "fix"])
def test_model_evaluation_plays_each_held_out_seed_once_deterministically(variant, recorders):
    model = ZeroTorqueModel()
    returns = evaluate.evaluate_model(model, variant)
    (env,) = recorders
    assert env.reset_seeds == HELD_OUT
    assert env.lengths == [200] * 20
    assert len(returns) == 20
    assert model.deterministic_flags and all(model.deterministic_flags)


def test_random_policy_plays_each_held_out_seed_once(recorders):
    evaluate.evaluate_random()
    (env,) = recorders
    assert env.reset_seeds == HELD_OUT
    assert env.lengths == [200] * 20


def test_random_baseline_is_reproducible():
    a = evaluate.evaluate_random()
    b = evaluate.evaluate_random()
    assert a == b
    assert len(set(a)) == 20  # each episode differs: the seed changes per episode
    assert -1600 < np.mean(a) < -900  # TASK.md: random policy gets about -1,200


def test_random_baseline_matches_independent_reimplementation():
    """Same recipe as verify_part1.py: action_space.seed(s), reset(seed=s), sample()."""
    env = make_env("full")
    mine = []
    for s in HELD_OUT:
        env.action_space.seed(s)
        obs, _ = env.reset(seed=s)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(env.action_space.sample())
            total += float(r)
            done = term or trunc
        mine.append(total)
    np.testing.assert_allclose(evaluate.evaluate_random(), mine)
