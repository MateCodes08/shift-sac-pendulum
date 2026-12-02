Read TASK.md, BUILD_PLAN.md and CLAUDE.md in this folder. Build Part 1 of TASK.md exactly as BUILD_PLAN.md specifies. Part 2 is not for you.

Work in this order and stop at each "SHOW ME":

1. Check the setup: is `uv` installed, and is git set up? If uv is missing, tell me the install command for my OS and wait. Run `git init` if this isn't a repo yet, and commit the starter files as they are.
2. SHOW ME a short plan: the files you'll create, and how you'll test each part. Wait for my OK.
3. Set up `pyproject.toml` (Python 3.12, exact pins as in BUILD_PLAN.md), run `uv sync`, and commit `uv.lock`.
4. Write `pendulum_sac/envs.py` with the wrappers, plus `tests/`. Run `uv run pytest`. The tests must prove that: `no_vel` is exactly [cos θ, sin θ]; `fix` contains no θ̇ but θ̇ can be recovered from its two frames; rewards are identical to plain Pendulum; evaluation uses seeds 1000-1019; the random baseline is reproducible. Commit.
5. Write `train.py`, `evaluate.py`, `plot.py` and `run_all.py`. Before the long run, do a smoke test: train one `fix` agent for 2,000 steps in a temporary folder and run the evaluation and plotting code on it. Then delete the temporary folder. Commit.
6. SHOW ME the command for the full run and how long you expect it to take on my machine (about 15-20 min per run per CPU core). Wait for my OK, then run `uv run python run_all.py --jobs <number of cores, max 9>`.
7. Write `README.md` from the real files in `results/`. Never type a number by hand. Leave clear `TODO (Mate)` placeholders for hours spent, what I'd do with one more day, and a link to `EXPLANATION.md`. Commit.
8. Run `uv run python verify_part1.py`. For every FAIL, fix the code, not the checker, then re-run until there is no FAIL. If a seed truly misses the −250 target, do NOT tune hyperparameters or swap seeds: stop and tell me.
9. SHOW ME the final checker output, the results table, and a list of anything you were unsure about or had to correct along the way.

Rules: don't edit `verify_part1.py`, `TASK.md`, `AGENT_LOG.md` or `EXPLANATION.md`. Don't change SAC or its hyperparameters. Don't push to any remote. If anything in TASK.md and BUILD_PLAN.md seems to conflict, ask me instead of guessing.
