# Build plan: Part 1 (SAC on Pendulum)

This is the spec for Part 1 of `TASK.md`. Part 2 (the written answers) is NOT for
the agent: the human writes those.

When everything is built, `uv run python verify_part1.py` must print no FAIL.
The checker relies on the file layout below, so stick to it exactly.

## Fixed decisions

| Item | Value |
|---|---|
| Python | 3.12 (`requires-python = "==3.12.*"`, plus a `.python-version` file) |
| Env manager | `uv`, with `pyproject.toml` + committed `uv.lock` |
| Pins | exact `==` pins: `gymnasium` 1.x, `stable-baselines3` 2.x, `torch`, `numpy`, `pandas`, `matplotlib`; `pytest` as a dev dependency |
| Algorithm | `stable_baselines3.SAC("MlpPolicy", env, seed=seed, device="cpu")`, **all hyperparameters default**, identical across every variant |
| Training seeds | 0, 1, 2 |
| Training budget | exactly 50,000 steps per run (`model.learn(50_000)`) |
| Eval | deterministic actions, `env.reset(seed=s)` for s = 1000..1019, one episode each; random policy on the same 20 seeds with `env.action_space.seed(s)` |
| Threads | `torch.set_num_threads(1)` in each training process (runs in parallel, reproducible) |

## Variants (names are part of the contract)

| Name | Observation | Task step |
|---|---|---|
| `full` | `[cos θ, sin θ, θ̇]`: plain `gym.make("Pendulum-v1")` | 2-3 |
| `no_vel` | `[cos θ, sin θ]`: a `gym.ObservationWrapper` that drops θ̇ | 4a |
| `fix` | `no_vel` plus a frame stack of the last **2** observations, oldest first, filled with copies of the first observation on reset → `[cos θ₋₁, sin θ₋₁, cos θ, sin θ]` | 4b |

Why 2 frames is enough: Pendulum updates `θ_new = θ + θ̇_new · dt` (dt = 0.05),
so θ̇ is exactly the angle change between two frames divided by dt. The agent
never sees θ̇, but it can work it out. Check this in Gymnasium's `pendulum.py`
source rather than trusting it.

## Required layout (the checker reads these paths)

```
pyproject.toml  uv.lock  .python-version  README.md  CLAUDE.md  AGENT_LOG.md
verify_part1.py                      # given; do not edit
pendulum_sac/__init__.py
pendulum_sac/envs.py                 # make_env(variant: str) -> gym.Env  for "full" | "no_vel" | "fix"
pendulum_sac/train.py                # trains one (variant, seed)
pendulum_sac/evaluate.py             # writes results/eval_returns.csv + summary.csv + summary.md
pendulum_sac/plot.py                 # writes results/learning_curves.png
run_all.py                           # trains all 9 runs (parallel, --jobs N), then evaluates, plots, writes timings
tests/                               # pytest: wrappers, eval seeds, reproducibility of the random baseline
runs/<variant>/seed<n>/model.zip     # trained agent
runs/<variant>/seed<n>/monitor.csv   # SB3 Monitor log of every training episode
results/eval_returns.csv             # columns: agent,train_seed,eval_seed,return   (agent: full|no_vel|fix|random; train_seed empty for random)
results/summary.csv  results/summary.md   # mean and std of return per seed, the random policy, and the no_vel and fix variants
results/learning_curves.png          # ONE plot: training episode return vs training steps, all 3 variants, mean of seeds with a band, random baseline and -250 target lines
results/timings.csv                  # columns: step,seconds
```

## Known pitfalls

- SB3 `Monitor(env, "runs/full/seed0/monitor")` writes `monitor.monitor.csv`. Pass the
  directory (`Monitor(env, "runs/full/seed0")`) so the file is `runs/full/seed0/monitor.csv`.
- `monitor.csv` starts with a `#` JSON comment line: read it with `pd.read_csv(path, skiprows=1)`.
- Gymnasium 1.x has a built-in `FrameStackObservation` that returns a 2-D `(k, obs_dim)` array.
  A small custom wrapper that returns a flat 1-D array is simpler and easier to explain.
- SB3 `SAC.load` needs `device="cpu"` to load on a machine without a GPU.

## README must contain

- Setup and run: `uv sync` then `uv run python run_all.py` (two commands), plus `uv run pytest`.
- How long each step takes on this machine (from `results/timings.csv`) and the machine's CPU.
- The results table (paste `results/summary.md`) and the plot.
- Placeholders the HUMAN fills in: hours spent, what they would do with one more day.
- A link to `EXPLANATION.md` (the ≤100-word Part 1 explanation, written by the human).

## Definition of done

1. `uv run pytest` passes.
2. `uv run python run_all.py` finished on this machine, and the results are committed.
3. `uv run python verify_part1.py` shows no FAIL. Items marked YOU are for the human.
4. Every `full` seed has a mean eval return > −250, and `fix` recovers to > −250 per seed.
   If a seed misses, report it honestly. Do NOT tune hyperparameters, and do NOT
   cherry-pick seeds to make it pass.

## Rules

- Never invent numbers: every number in README and results comes from a real run.
- Don't change SAC, its hyperparameters, or the environment's dynamics or reward.
  For step 4, only the observation changes.
- Small commits with clear messages, one per stage.
