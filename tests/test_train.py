"""Training: SB3-default SAC for every variant, seeds and output files as the checker expects."""

import pandas as pd
import pytest
from stable_baselines3 import SAC

import pendulum_sac.train as train_mod
from pendulum_sac.envs import VARIANTS, make_env
from pendulum_sac.evaluate import EVAL_SEEDS

# The same attributes verify_part1.py compares.
HP_ATTRS = ["learning_rate", "buffer_size", "learning_starts", "batch_size", "tau", "gamma",
            "gradient_steps", "target_update_interval", "use_sde", "sde_sample_freq",
            "ent_coef", "target_entropy", "action_noise", "optimize_memory_usage"]


def hyperparameters(model) -> dict:
    sig = {a: repr(getattr(model, a)) for a in HP_ATTRS}
    sig["train_freq"] = repr((model.train_freq.frequency, str(model.train_freq.unit)))
    sig["policy_kwargs"] = repr(model.policy_kwargs)
    # Layer shapes, minus each network's input layer (its width is the observation size).
    sig["layer_shapes"] = repr([(k, tuple(t.shape)) for k, t in model.policy.state_dict().items()
                                if not k.endswith(".0.weight")])
    return sig


def test_seeds_and_budget():
    assert train_mod.TRAIN_SEEDS == (0, 1, 2)
    assert train_mod.TOTAL_STEPS == 50_000
    assert not set(train_mod.TRAIN_SEEDS) & set(EVAL_SEEDS)


@pytest.mark.parametrize("variant", VARIANTS)
def test_model_uses_sb3_default_hyperparameters(variant):
    ours = train_mod.make_model(make_env(variant), seed=0)
    reference = SAC("MlpPolicy", make_env(variant), device="cpu")
    assert hyperparameters(ours) == hyperparameters(reference)
    assert str(ours.device) == "cpu"


def test_hyperparameters_identical_across_variants():
    sigs = [hyperparameters(train_mod.make_model(make_env(v), seed=0)) for v in VARIANTS]
    assert sigs[0] == sigs[1] == sigs[2]


def test_training_writes_model_and_monitor_where_expected(tiny_run):
    d = tiny_run.runs / tiny_run.variant / f"seed{tiny_run.seed}"
    assert (d / "model.zip").exists()
    assert (d / "monitor.csv").exists()
    assert not (d / "monitor.monitor.csv").exists()
    mon = pd.read_csv(d / "monitor.csv", skiprows=1)
    assert list(mon["l"]) == [200] * (tiny_run.steps // 200)
    model = SAC.load(d / "model.zip", device="cpu")
    assert model.num_timesteps == tiny_run.steps
    assert model.seed == tiny_run.seed
    assert model.observation_space.shape == make_env(tiny_run.variant).observation_space.shape


def test_training_never_resets_with_eval_seeds(tiny_run):
    # SB3 seeds the first reset with the training seed; later resets continue that RNG.
    assert tiny_run.resets[0] == tiny_run.seed
    assert all(s is None for s in tiny_run.resets[1:])
    assert not set(tiny_run.resets) & set(EVAL_SEEDS)
