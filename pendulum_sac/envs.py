"""Pendulum-v1 in three observation variants.

full    [cos θ, sin θ, θ̇]                     plain gym.make("Pendulum-v1")
no_vel  [cos θ, sin θ]                        DropVelocity
fix     [cos θ₋₁, sin θ₋₁, cos θ, sin θ]      DropVelocity + StackFrames(k=2)

Only the observation changes; dynamics, reward and the 200-step time limit are
Gymnasium's own. Why two frames are enough for `fix`: Pendulum-v1's step() does
    newthdot = clip(thdot + (...) * dt, -8, 8)
    newth    = th + newthdot * dt          (dt = 0.05)
so θ̇ₜ = (θₜ − θₜ₋₁) / dt exactly. |θ̇·dt| ≤ 8 · 0.05 = 0.4 < π, so the angle
difference recovered from (cos, sin) pairs is never ambiguous. The agent never
sees θ̇, but it can work it out from the two frames.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ENV_ID = "Pendulum-v1"
VARIANTS = ("full", "no_vel", "fix")
N_FRAMES = 2


class DropVelocity(gym.ObservationWrapper):
    """[cos θ, sin θ, θ̇] -> [cos θ, sin θ]."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        box = env.observation_space
        self.observation_space = spaces.Box(low=box.low[:2], high=box.high[:2], dtype=np.float32)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return np.asarray(observation[:2], dtype=np.float32)


class StackFrames(gym.Wrapper):
    """Concatenate the last k observations into one flat vector, oldest first.

    On reset the stack is filled with k copies of the first observation.
    (Gymnasium's FrameStackObservation returns a 2-D (k, obs_dim) array;
    a flat vector is what an MLP policy wants and is easier to check.)
    """

    def __init__(self, env: gym.Env, k: int = N_FRAMES):
        super().__init__(env)
        box = env.observation_space
        assert isinstance(box, spaces.Box) and len(box.shape) == 1, box
        self.k = k
        self.frames: deque[np.ndarray] = deque(maxlen=k)
        self.observation_space = spaces.Box(
            low=np.tile(box.low, k), high=np.tile(box.high, k), dtype=np.float32
        )

    def _stacked(self) -> np.ndarray:
        return np.concatenate(self.frames).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.k):
            self.frames.append(np.asarray(obs, dtype=np.float32))
        return self._stacked(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(np.asarray(obs, dtype=np.float32))
        return self._stacked(), reward, terminated, truncated, info


def make_env(variant: str) -> gym.Env:
    """Pendulum-v1 with the observation of `variant` ("full" | "no_vel" | "fix")."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    env = gym.make(ENV_ID)
    if variant in ("no_vel", "fix"):
        env = DropVelocity(env)
    if variant == "fix":
        env = StackFrames(env, k=N_FRAMES)
    return env
