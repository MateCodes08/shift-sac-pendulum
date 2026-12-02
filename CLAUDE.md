# CLAUDE.md

Team SHIFT intake task, Part 1: SAC (Stable-Baselines3) on Gymnasium `Pendulum-v1`,
plus a version without angular velocity and a fix for it. Task: `TASK.md`. Spec: `BUILD_PLAN.md`.

## Commands
- Setup: `uv sync` (Python 3.12, exact pins in `uv.lock`)
- Tests (fast): `uv run pytest`
- Everything: `uv run python run_all.py --jobs N` (9 training runs × 50k steps, then eval and plot)
- Acceptance check: `uv run python verify_part1.py`

## Rules
- SAC hyperparameters stay at SB3 defaults and are identical across variants. Change observations only.
- Evaluate only on reset seeds 1000-1019; never train on them.
- Never type a number into README or results by hand: it must come from `results/`.
- `verify_part1.py` is the acceptance test. Don't edit or weaken it to make it pass; fix the code instead.
- Part 2 answers, `EXPLANATION.md` and `AGENT_LOG.md` are written by the human. Don't write them.
- Run the tests before every commit. Commit in small steps; never push without asking.
- Never commit secrets, tokens or `.env` files.
