# SAC on Pendulum-v1, with and without angular velocity

Team SHIFT intake task, Part 1 ([TASK.md](TASK.md)): train Stable-Baselines3 SAC on
Gymnasium's `Pendulum-v1`, then take the angular velocity θ̇ out of the observation,
and get the agent to do well again without giving θ̇ back.

Numbers in this README are never typed by hand: the sections between
`<!-- generated:... -->` markers are written by `pendulum_sac/report.py` from `results/`,
`pyproject.toml` and the constants in the code.

## Setup and run

Needs [uv](https://docs.astral.sh/uv/). From the repository root:

```
uv sync
uv run python run_all.py
```

`uv sync` installs the exact versions in `uv.lock` (and downloads the right Python if
needed). `run_all.py` trains every (variant, seed) run in parallel (`--jobs N`; default:
one per CPU, at most one per run), then evaluates, plots and writes `results/`.

<!-- generated:setup -->
Pinned in `pyproject.toml` / `uv.lock`: Python 3.12, gymnasium 1.4.0, stable-baselines3 2.9.2, torch 2.15.0, numpy 2.5.5, pandas 3.1.1, matplotlib 3.11.2; dev: pytest 9.2.0.
<!-- /generated:setup -->

| Command | What it does |
|---|---|
| `uv run pytest` | Unit tests. On Windows with Smart App Control on, use `uv run python -m pytest` (it blocks the `pytest.exe` launcher). |
| `uv run python verify_part1.py` | Acceptance check: re-evaluates every saved model itself instead of trusting the CSVs. |
| `uv run python -m pendulum_sac.report` | Refreshes the generated sections of this README from `results/`. |
| `uv run python -m pendulum_sac.train --variant fix --seed 0` | Trains a single run into `runs/fix/seed0/`. |

## What was run

| Variant | Observation | How |
|---|---|---|
| `full` | `[cos θ, sin θ, θ̇]` | plain `gym.make("Pendulum-v1")` |
| `no_vel` | `[cos θ, sin θ]` | `DropVelocity` observation wrapper |
| `fix` | `[cos θ₋₁, sin θ₋₁, cos θ, sin θ]` | `DropVelocity` + `StackFrames`: the last frames as one flat vector, oldest first, filled with copies of the first frame on reset |

<!-- generated:config -->
- Training: `SAC("MlpPolicy", env, seed=seed, device="cpu")` with every SB3 default, 50,000 steps per run, training seeds 0, 1, 2 (3 variants × 3 seeds = 9 runs).
- Evaluation: deterministic actions, one episode per reset seed 1000–1019 (20 episodes per agent, never used in training); the random policy plays the same episodes with `action_space.seed(s)`.
- `fix` stacks the last 2 frames of `[cos θ, sin θ]`.
- Target: every seed's mean evaluation return above -250.
<!-- /generated:config -->

Only the observation differs between variants. SAC and all of its hyperparameters stay at
the SB3 defaults for every run, and the dynamics, reward and time limit are Gymnasium's
own: the tests replay the same seed and actions through every variant and check that
rewards and true states match step for step. `fix` never contains θ̇, but the angle
change between its two frames determines it exactly (see the docstring in
`pendulum_sac/envs.py`; `tests/test_envs.py` checks it, including at the speed clip).

## Results

<!-- generated:results -->
Evaluation return per agent: deterministic actions, one episode per reset seed 1000-1019 (20 held-out episodes). Std is the sample standard deviation (n−1) over the 20 episodes; the "all" rows pool every training seed of a variant, so their std is over all of those episodes (see Episodes). Target: mean > -250.

| Agent | Observation | Train seed | Episodes | Mean return | Std | Mean > target |
|---|---|---|---:|---:|---:|:---:|
| random | - | – | 20 | -1209.9 | 315.7 | – |
| full | [cos θ, sin θ, θ̇] | 0 | 20 | -155.4 | 79.2 | yes |
| full | [cos θ, sin θ, θ̇] | 1 | 20 | -155.3 | 80.0 | yes |
| full | [cos θ, sin θ, θ̇] | 2 | 20 | -149.4 | 81.4 | yes |
| **full** | [cos θ, sin θ, θ̇] | **all** | 60 | **-153.4** | 78.9 | yes |
| no_vel | [cos θ, sin θ] | 0 | 20 | -1348.4 | 190.7 | no |
| no_vel | [cos θ, sin θ] | 1 | 20 | -1190.1 | 227.2 | no |
| no_vel | [cos θ, sin θ] | 2 | 20 | -1185.5 | 348.0 | no |
| **no_vel** | [cos θ, sin θ] | **all** | 60 | **-1241.3** | 270.5 | no |
| fix | [cos θ₋₁, sin θ₋₁, cos θ, sin θ] | 0 | 20 | -148.2 | 82.1 | yes |
| fix | [cos θ₋₁, sin θ₋₁, cos θ, sin θ] | 1 | 20 | -147.8 | 81.2 | yes |
| fix | [cos θ₋₁, sin θ₋₁, cos θ, sin θ] | 2 | 20 | -149.7 | 83.1 | yes |
| **fix** | [cos θ₋₁, sin θ₋₁, cos θ, sin θ] | **all** | 60 | **-148.6** | 80.7 | yes |

Seeds with a mean evaluation return above the target: `full` 3 of 3, `no_vel` 0 of 3, `fix` 3 of 3.
<!-- /generated:results -->

![Training episode return against training steps](results/learning_curves.png)

The plot shows the training episodes (stochastic policy, from the SB3 Monitor logs in
`runs/`); the table shows deterministic evaluation on the held-out episodes. Per-episode
returns are in `results/eval_returns.csv`.

## What happened in step 4, and why

Without θ̇, the observation [cos θ, sin θ] no longer describes the whole state: at the same angle the pendulum can swing left or right, fast or slow, and each needs different torque. The agent can't tell these apart, so it never learns the swing-up: −1241, as bad as random (−1210).

The fix stacks the last two frames. Pendulum moves θ by θ̇·dt each step, so the angle change between frames gives θ̇ exactly. The agent recovers to −149 (full: −153) but learns more slowly (about 16k instead of 5k steps), because it must work out velocity itself.

(Also in [EXPLANATION.md](EXPLANATION.md).)

## How long each step takes

<!-- generated:timings -->
Measured by `run_all.py` on this machine: Intel(R) Core(TM) Ultra 7 255H (16 logical CPUs), Windows-11-10.0.26200-SP0, Python 3.12.10; `--jobs 9`, 1 torch thread per training run, 50,000 steps per run.

| Step | Seconds | Minutes |
|---|---:|---:|
| train full seed 0 | 766 s | 12.8 min |
| train full seed 1 | 765 s | 12.8 min |
| train full seed 2 | 766 s | 12.8 min |
| train no_vel seed 0 | 786 s | 13.1 min |
| train no_vel seed 1 | 784 s | 13.1 min |
| train no_vel seed 2 | 784 s | 13.1 min |
| train fix seed 0 | 782 s | 13.0 min |
| train fix seed 1 | 779 s | 13.0 min |
| train fix seed 2 | 780 s | 13.0 min |
| train all 9 runs (wall clock, --jobs 9) | 790 s | 13.2 min |
| evaluate (all agents + random, 20 episodes each) | 9.1 s | 0.2 min |
| plot | 0.2 s | 0.0 min |
| total | 799 s | 13.3 min |
<!-- /generated:timings -->

## Repository layout

| Path | Contents |
|---|---|
| `pendulum_sac/envs.py` | `make_env(variant)` and the two observation wrappers |
| `pendulum_sac/train.py` | trains one (variant, seed) run |
| `pendulum_sac/evaluate.py` | held-out evaluation and the random baseline → `results/eval_returns.csv`, `summary.csv`, `summary.md` |
| `pendulum_sac/plot.py` | `results/learning_curves.png` |
| `pendulum_sac/report.py` | fills the generated sections of this README |
| `run_all.py` | the whole pipeline, plus `results/timings.csv` and `results/machine.json` |
| `tests/` | pytest: wrappers, evaluation seeds, random-baseline reproducibility, SAC defaults, output files |
| `runs/<variant>/seed<n>/` | trained `model.zip` and the `monitor.csv` training log (committed, so the results can be re-checked without retraining) |
| `results/` | tables, the plot, timings |
| `CLAUDE.md`, `AGENT_LOG.md` | coding-agent instructions and agent log (Part 2) |

## Notes

- `torch` comes from PyTorch's CPU-only wheel index (`pyproject.toml`): nothing here uses a
  GPU, and on Linux the default wheel would pull in several GB of CUDA libraries.
- `pandas` is pinned one patch release behind the latest, because Windows Smart App Control
  on the development machine blocked the newest release's DLLs.
- Each training process uses one torch thread and a fixed seed.

## Time spent

Hours spent: 5 hours

## What I would do with one more day

Run 10 seeds instead of 3 and report confidence intervals, because 3 seeds can hide a bad one. I'd also add a GitHub Actions workflow that runs the tests and a 2,000-step smoke run on every commit, so a broken change gets caught before anyone trains for 15 minutes.
