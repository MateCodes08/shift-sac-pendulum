from types import SimpleNamespace

import gymnasium as gym
import pytest

import pendulum_sac.train as train_mod
from pendulum_sac.envs import make_env

TINY_STEPS = 400  # two 200-step episodes: enough to exercise the whole pipeline


class ResetRecorder(gym.Wrapper):
    def __init__(self, env, log):
        super().__init__(env)
        self.log = log

    def reset(self, **kwargs):
        self.log.append(kwargs.get("seed"))
        return self.env.reset(**kwargs)


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory):
    """One very short 'fix' training run (seed 0), with every reset seed SB3 used recorded."""
    runs = tmp_path_factory.mktemp("runs")
    resets: list = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_mod, "make_env", lambda v: ResetRecorder(make_env(v), resets))
        train_mod.train("fix", 0, steps=TINY_STEPS, runs_dir=runs)
    return SimpleNamespace(runs=runs, variant="fix", seed=0, steps=TINY_STEPS, resets=resets)
