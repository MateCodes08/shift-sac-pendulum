"""The one plot: training episode return against training steps.

    uv run python -m pendulum_sac.plot

Reads runs/<variant>/seed<n>/monitor.csv (every training episode, logged by SB3's
Monitor) and results/eval_returns.csv (for the random-policy line), and writes
results/learning_curves.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pendulum_sac.envs import VARIANTS  # noqa: E402
from pendulum_sac.evaluate import RESULTS_DIR, RUNS_DIR, TARGET, find_runs  # noqa: E402

SMOOTH_EPISODES = 10  # trailing moving average over this many training episodes

# Categorical slots 1-3 of the reference palette (validated colour-blind safe as a set).
COLOR = {"full": "#257de0", "no_vel": "#f47230", "fix": "#00b894"}
LABEL = {
    "full": "full: [cos θ, sin θ, θ̇]",
    "no_vel": "no_vel: [cos θ, sin θ]",
    "fix": "fix: [cos θ, sin θ] of last 2 steps",
}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def load_monitor(path: str | Path) -> pd.DataFrame:
    """SB3 monitor log: r (return), l (length), t (time); first line is a #{json} comment."""
    df = pd.read_csv(path, skiprows=1)
    df["steps"] = df["l"].cumsum()  # training steps at the end of each episode
    return df


def seed_curves(runs_dir: str | Path, variant: str) -> list[tuple[np.ndarray, np.ndarray]]:
    curves = []
    for _seed, d in find_runs(runs_dir, variant):
        df = load_monitor(d / "monitor.csv")
        smoothed = df["r"].rolling(SMOOTH_EPISODES, min_periods=1).mean()
        curves.append((df["steps"].to_numpy(), smoothed.to_numpy()))
    return curves


def spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Nudge label heights apart so no two are closer than min_gap."""
    order = np.argsort(ys)
    placed = np.array(ys, dtype=float)
    for i in range(1, len(order)):
        lo, hi = order[i - 1], order[i]
        placed[hi] = max(placed[hi], placed[lo] + min_gap)
    return placed.tolist()


def main(runs_dir: str | Path = RUNS_DIR, results_dir: str | Path = RESULTS_DIR) -> Path:
    results_dir = Path(results_dir)
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
    ends, n_seeds = [], {}

    for variant in VARIANTS:
        curves = seed_curves(runs_dir, variant)
        if not curves:
            continue
        n_seeds[variant] = len(curves)
        # Common x grid (every episode is 200 steps, so the grids coincide; interp is a safeguard).
        lo = max(s[0] for s, _ in curves)
        hi = min(s[-1] for s, _ in curves)
        grid = curves[0][0][(curves[0][0] >= lo) & (curves[0][0] <= hi)]
        Y = np.vstack([np.interp(grid, s, r) for s, r in curves])
        mean = Y.mean(axis=0)
        ax.fill_between(grid, Y.min(axis=0), Y.max(axis=0), color=COLOR[variant], alpha=0.16, lw=0)
        ax.plot(grid, mean, color=COLOR[variant], lw=1.6, label=f"{LABEL[variant]} (n={len(curves)})")
        ends.append((variant, grid[-1], mean[-1]))

    # Reference lines. Curves start near the random level on the left, so that label goes right.
    backing = dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
    ev_path = results_dir / "eval_returns.csv"
    if ev_path.exists():
        ev = pd.read_csv(ev_path)
        rnd = ev.loc[ev.agent == "random", "return"].mean()
        ax.axhline(rnd, color=INK_2, lw=1.2, ls=(0, (6, 3)))
        ax.annotate(f"random policy, eval mean {rnd:.0f}", (1, rnd), xycoords=("axes fraction", "data"),
                    xytext=(-6, 5), textcoords="offset points", ha="right", color=INK_2, fontsize=9,
                    bbox=backing)
    ax.axhline(TARGET, color=INK_2, lw=1.2, ls=(0, (1.5, 2.5)))
    ax.annotate(f"target {TARGET:.0f}", (0, TARGET), xycoords=("axes fraction", "data"),
                xytext=(6, 5), textcoords="offset points", color=INK_2, fontsize=9, bbox=backing)

    # Direct labels at the right end of each mean line (text in ink, a colored tick for identity).
    if ends:
        y0, y1 = ax.get_ylim()
        ys = spread_labels([e[2] for e in ends], min_gap=0.045 * (y1 - y0))
        for (variant, x_end, _), y in zip(ends, ys):
            ax.annotate(variant, (x_end, y), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=9.5, color=INK, annotation_clip=False)
            ax.plot([x_end], [y], marker="s", ms=5, color=COLOR[variant], clip_on=False)

    smooth_note = f"{SMOOTH_EPISODES}-episode moving average"
    seeds_note = "mean of seeds, band = min to max across seeds"
    ax.set_title("SAC on Pendulum-v1: training episode return", loc="left", color=INK, fontsize=13, pad=22)
    ax.text(0, 1.015, f"Stochastic training policy, {smooth_note}; {seeds_note}.",
            transform=ax.transAxes, color=INK_2, fontsize=9.5)
    ax.set_xlabel("Training steps", color=INK)
    ax.set_ylabel("Episode return", color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2)
    if n_seeds:
        leg = ax.legend(loc="lower right", frameon=True, fontsize=9)
        leg.get_frame().set_edgecolor(GRID)
        for t in leg.get_texts():
            t.set_color(INK)
    fig.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "learning_curves.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = p.parse_args()
    print(main(a.runs_dir, a.results_dir))
