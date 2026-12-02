"""evaluate.main and plot.main on a tiny trained run: files, columns, and numbers that re-check."""

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import SAC

from pendulum_sac import evaluate, plot
from pendulum_sac.envs import make_env


@pytest.fixture(scope="module")
def results(tiny_run, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    evaluate.main(tiny_run.runs, out)
    plot.main(tiny_run.runs, out)
    return out


def test_eval_returns_csv_layout(results, tiny_run):
    ev = pd.read_csv(results / "eval_returns.csv")
    assert list(ev.columns) == ["agent", "train_seed", "eval_seed", "return"]
    agent = ev[ev.agent == tiny_run.variant]
    assert list(agent.train_seed) == [tiny_run.seed] * 20
    assert list(agent.eval_seed) == list(evaluate.EVAL_SEEDS)
    rnd = ev[ev.agent == "random"]
    assert list(rnd.eval_seed) == list(evaluate.EVAL_SEEDS)
    assert rnd.train_seed.isna().all()  # empty cell for the random policy


def test_eval_returns_match_an_independent_rerun(results, tiny_run):
    ev = pd.read_csv(results / "eval_returns.csv")
    csv = ev[ev.agent == tiny_run.variant].sort_values("eval_seed")["return"].to_numpy()
    model = SAC.load(tiny_run.runs / tiny_run.variant / f"seed{tiny_run.seed}" / "model.zip", device="cpu")
    env = make_env(tiny_run.variant)
    mine = []
    for s in evaluate.EVAL_SEEDS:
        obs, _ = env.reset(seed=s)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(model.predict(obs, deterministic=True)[0])
            total += float(r)
            done = term or trunc
        mine.append(total)
    np.testing.assert_allclose(mine, csv, atol=1e-2)


def test_summary_matches_raw_returns(results, tiny_run):
    ev = pd.read_csv(results / "eval_returns.csv")
    s = pd.read_csv(results / "summary.csv", keep_default_na=False)
    for agent, seed in [("random", ""), (tiny_run.variant, str(tiny_run.seed)), (tiny_run.variant, "all")]:
        row = s[(s.agent == agent) & (s.train_seed.astype(str) == seed)]
        assert len(row) == 1, (agent, seed)
        raw = ev.loc[ev.agent == agent, "return"]
        if seed not in ("", "all"):
            raw = ev.loc[(ev.agent == agent) & (ev.train_seed == int(seed)), "return"]
        assert row.mean_return.item() == pytest.approx(raw.mean())
        assert row.std_return.item() == pytest.approx(raw.std(ddof=1))
        assert row.episodes.item() == len(raw)


def test_summary_markdown_table_and_std_note(results):
    md = (results / "summary.md").read_text(encoding="utf-8")
    assert md.count("|") >= 10
    assert "sample standard deviation (n−1) over the 20 episodes" in md


def test_plot_is_one_real_png(results):
    pngs = list(results.glob("*.png"))
    assert [p.name for p in pngs] == ["learning_curves.png"]
    h, w = mpimg.imread(pngs[0]).shape[:2]
    assert w >= 600 and h >= 300
