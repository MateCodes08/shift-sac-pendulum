"""The three observation variants: what each one observes, and that nothing else changes."""

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from pendulum_sac.envs import VARIANTS, make_env

DT = 0.05  # Pendulum-v1 time step


def rollout(env, seed, n=200, policy="random", rng_seed=0):
    """Up to n steps (one full episode by default). Returns observations, the true
    θ and θ̇ from the unwrapped state, and rewards."""
    rng = np.random.default_rng(rng_seed)
    obs, _ = env.reset(seed=seed)
    O, TH, THD, R = [obs], [env.unwrapped.state[0]], [env.unwrapped.state[1]], []
    for _ in range(n):
        if policy == "pump":  # bang-bang energy pumping: spins up to the 8 rad/s clip
            u = 2.0 if env.unwrapped.state[1] >= 0 else -2.0
        else:
            u = rng.uniform(-2, 2)
        obs, r, term, trunc, _ = env.step(np.array([u], dtype=np.float32))
        O.append(obs)
        TH.append(env.unwrapped.state[0])
        THD.append(env.unwrapped.state[1])
        R.append(r)
        if term or trunc:
            break
    return (np.array(O, dtype=np.float64), np.array(TH), np.array(THD), np.array(R))


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        make_env("velocity_please")


# Pendulum's own action space is [-2, 2]; SB3's SAC rescales it internally.
@pytest.mark.filterwarnings("ignore:We recommend you to use a symmetric and normalized Box")
@pytest.mark.parametrize("variant", VARIANTS)
def test_passes_sb3_env_checker(variant):
    check_env(make_env(variant), warn=True)


def test_full_is_plain_pendulum():
    env = make_env("full")
    assert env.spec.id == "Pendulum-v1"
    assert env.spec.max_episode_steps == 200
    O, TH, THD, _ = rollout(env, seed=5)
    np.testing.assert_allclose(O, np.stack([np.cos(TH), np.sin(TH), THD], 1), atol=1e-6)


def test_no_vel_is_exactly_cos_sin():
    env = make_env("no_vel")
    assert env.observation_space.shape == (2,)
    np.testing.assert_array_equal(env.observation_space.low, [-1, -1])
    np.testing.assert_array_equal(env.observation_space.high, [1, 1])
    O, TH, _, _ = rollout(env, seed=5)
    assert O.shape[1] == 2
    np.testing.assert_allclose(O, np.stack([np.cos(TH), np.sin(TH)], 1), atol=1e-6)


def test_fix_is_previous_and_current_cos_sin():
    env = make_env("fix")
    assert env.observation_space.shape == (4,)
    O, TH, _, _ = rollout(env, seed=5)
    # reset: both slots hold the first frame
    np.testing.assert_allclose(O[0], [np.cos(TH[0]), np.sin(TH[0])] * 2, atol=1e-6)
    # every later step: [cos θ₋₁, sin θ₋₁, cos θ, sin θ], oldest first
    expected = np.stack([np.cos(TH[:-1]), np.sin(TH[:-1]), np.cos(TH[1:]), np.sin(TH[1:])], 1)
    np.testing.assert_allclose(O[1:], expected, atol=1e-6)


def test_fix_reset_clears_previous_episode():
    env = make_env("fix")
    rollout(env, seed=1, n=50)
    obs, _ = env.reset(seed=2)
    th = env.unwrapped.state[0]
    np.testing.assert_allclose(obs, [np.cos(th), np.sin(th)] * 2, atol=1e-6)


@pytest.mark.parametrize("policy", ["random", "pump"])
def test_fix_does_not_contain_velocity(policy):
    O, _, THD, _ = rollout(make_env("fix"), seed=5, policy=policy)
    for d in range(O.shape[1]):
        assert not np.allclose(O[:, d], THD, atol=1e-3), f"dim {d} is theta_dot"
        assert abs(np.corrcoef(O[:, d], THD)[0, 1]) < 0.95, f"dim {d} tracks theta_dot"


@pytest.mark.parametrize("policy", ["random", "pump"])
def test_velocity_recoverable_from_two_fix_frames(policy):
    O, _, THD, _ = rollout(make_env("fix"), seed=5, policy=policy)
    prev = np.arctan2(O[:, 1], O[:, 0])
    curr = np.arctan2(O[:, 3], O[:, 2])
    dtheta = (curr - prev + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi)
    recovered = dtheta / DT
    # From the first step on: θ̇ₜ = (θₜ − θₜ₋₁) / dt. The reset frame has no
    # previous frame (both slots are equal), so it is skipped.
    np.testing.assert_allclose(recovered[1:], THD[1:], atol=1e-4)
    if policy == "pump":
        assert np.isclose(np.abs(THD).max(), 8.0), "pump policy should reach the speed clip"


@pytest.mark.parametrize("variant", ["no_vel", "fix"])
def test_wrappers_change_only_observations(variant):
    """Same seed and actions -> identical rewards and identical true states."""
    _, TH0, THD0, R0 = rollout(make_env("full"), seed=9, rng_seed=1)
    _, TH, THD, R = rollout(make_env(variant), seed=9, rng_seed=1)
    assert len(R) == len(R0) == 200
    np.testing.assert_array_equal(R, R0)
    np.testing.assert_array_equal(TH, TH0)
    np.testing.assert_array_equal(THD, THD0)
