"""Fill the generated sections of README.md from results/ and the project config.

    uv run python -m pendulum_sac.report

Only the text between <!-- generated:NAME --> and <!-- /generated:NAME --> is
replaced, so hand-written parts of the README are never touched. Every number in
those sections comes from a file (results/*, pyproject.toml) or a constant in the
code, never from a person typing it.
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from pathlib import Path

import pandas as pd

from pendulum_sac.envs import N_FRAMES, VARIANTS
from pendulum_sac.evaluate import EVAL_SEEDS, RESULTS_DIR, TARGET
from pendulum_sac.train import TOTAL_STEPS, TRAIN_SEEDS

README = Path("README.md")
PYPROJECT = Path("pyproject.toml")


def block_setup(pyproject: Path = PYPROJECT) -> str:
    proj = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    py = proj["project"]["requires-python"].lstrip("=").replace(".*", "")
    pins = [d.split(";")[0].replace("==", " ") for d in proj["project"]["dependencies"]]
    dev = [d.replace("==", " ") for d in proj.get("dependency-groups", {}).get("dev", [])]
    return (f"Pinned in `pyproject.toml` / `uv.lock`: Python {py}, " + ", ".join(pins)
            + (f"; dev: {', '.join(dev)}" if dev else "") + ".")


def block_config() -> str:
    n_runs = len(VARIANTS) * len(TRAIN_SEEDS)
    return "\n".join([
        f"- Training: `SAC(\"MlpPolicy\", env, seed=seed, device=\"cpu\")` with every SB3 default, "
        f"{TOTAL_STEPS:,} steps per run, training seeds {', '.join(map(str, TRAIN_SEEDS))} "
        f"({len(VARIANTS)} variants × {len(TRAIN_SEEDS)} seeds = {n_runs} runs).",
        f"- Evaluation: deterministic actions, one episode per reset seed {min(EVAL_SEEDS)}–{max(EVAL_SEEDS)} "
        f"({len(EVAL_SEEDS)} episodes per agent, never used in training); the random policy plays the "
        f"same episodes with `action_space.seed(s)`.",
        f"- `fix` stacks the last {N_FRAMES} frames of `[cos θ, sin θ]`.",
        f"- Target: every seed's mean evaluation return above {TARGET:.0f}.",
    ])


def block_results(results_dir: Path) -> str:
    md = (results_dir / "summary.md").read_text(encoding="utf-8").strip()
    s = pd.read_csv(results_dir / "summary.csv", keep_default_na=False)
    per_seed = s[(s.agent != "random") & (s.train_seed.astype(str) != "all")]
    counts = []
    for v in VARIANTS:
        sub = per_seed[per_seed.agent == v]
        if len(sub):
            counts.append(f"`{v}` {int((sub.mean_return > TARGET).sum())} of {len(sub)}")
    return md + "\n\nSeeds with a mean evaluation return above the target: " + ", ".join(counts) + "."


def block_timings(results_dir: Path) -> str:
    m = json.loads((results_dir / "machine.json").read_text(encoding="utf-8"))
    t = pd.read_csv(results_dir / "timings.csv")
    lines = [
        f"Measured by `run_all.py` on this machine: {m['cpu']} ({m['logical_cpus']} logical CPUs), "
        f"{m['os']}, Python {m['python']}; `--jobs {m['jobs']}`, "
        f"{m['torch_threads_per_run']} torch thread per training run, {m['steps_per_run']:,} steps per run.",
        "",
        "| Step | Seconds | Minutes |",
        "|---|---:|---:|",
    ]
    for r in t.itertuples(index=False):
        secs = f"{r.seconds:.1f}" if r.seconds < 10 else f"{r.seconds:.0f}"
        lines.append(f"| {r.step} | {secs} s | {r.seconds / 60:.1f} min |")
    return "\n".join(lines)


def fill(text: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        # Matches empty blocks too (markers on consecutive lines).
        pattern = re.compile(rf"(<!-- generated:{name} -->).*?(<!-- /generated:{name} -->)", re.S)
        if not pattern.search(text):
            raise KeyError(f"README has no <!-- generated:{name} --> ... <!-- /generated:{name} --> block")
        text = pattern.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(2)}", text)
    return text


def main(readme: Path = README, results_dir: Path = RESULTS_DIR) -> None:
    blocks = {
        "setup": block_setup(),
        "config": block_config(),
        "results": block_results(Path(results_dir)),
        "timings": block_timings(Path(results_dir)),
    }
    readme.write_text(fill(readme.read_text(encoding="utf-8"), blocks), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--readme", default=str(README))
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = p.parse_args()
    main(Path(a.readme), Path(a.results_dir))
    print(f"updated generated sections of {a.readme}")
