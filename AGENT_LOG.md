# Agent log

Tools: Claude chat (planning, writing the checker) and Claude Code (building and running Part 1).

## 1. Build Part 1 straight away in chat (the agent was wrong)
- **Asked:** Claude in chat to build all of Part 1 in its own sandbox, "with no mistakes".
- **Got back:** Code that looked complete, with passing unit tests. But it logged training episodes with `Monitor(env, ".../monitor")`, which SB3 saves as `monitor.monitor.csv`, while the plotting code read `monitor.csv`. The plot step would have crashed after the full training run.
- **Kept / changed:** Noticed only because the acceptance checker from entry 2 failed with "monitor.csv missing". The unit tests hadn't covered the training-to-plot hand-off. I added this to the build plan's known pitfalls and switched to Claude Code working in my own repo.

## 2. Write the spec and an independent checker before any code
- **Asked:** For a build plan with a fixed file layout, plus `verify_part1.py`: a script that checks every Part 1 requirement and re-runs each saved agent itself, instead of trusting the CSVs.
- **Got back:** Both. I had the checker tested on deliberately broken repos: one with a changed learning rate, one that leaked θ̇ back into the "fix" observation, and one where the CSV didn't match a real run. It caught all three. It also had a bug of its own: it counted an empty agent-log template as filled in.
- **Kept / changed:** Kept the checker after fixing that bug. Told Claude Code never to edit it, so the agent building the code couldn't also grade itself.

## 3. Git identity before the first commit
- **Asked:** Claude Code to set up the repo and commit the starter files.
- **Got back:** It stopped, because git had no name or email. It pointed out that the email would be visible in every commit of a public repo, and offered options.
- **Kept / changed:** Used my GitHub noreply address, so my personal email stays out of the history.

## 4. Approving the plan
- **Asked:** For a plan before any code (a "SHOW ME" step in my prompt).
- **Got back:** A plan that flagged three choices for me to veto: CPU-only PyTorch (about 200 MB instead of about 3 GB of CUDA on Linux), committing the 9 trained models so reviewers can re-evaluate without retraining, and extra pooled rows in the table using sample std.
- **Kept / changed:** Approved all three, and asked it to state in the table that std is the sample std (n−1), so the numbers can't be misread.

## 5. Checking the result myself
- **Asked:** Claude Code to run the full pipeline and the checker. Then I asked Claude chat to run the checker again on a copy of the repo, on Linux.
- **Got back:** All targets met on my laptop. Along the way, Windows Smart App Control blocked pandas 3.1.2 and `pytest.exe`, so the agent pinned pandas 3.1.1 and documented `python -m pytest`. The Linux re-run matched every number, except two no-velocity agents at −1190.0 vs −1190.1.
- **Kept / changed:** Accepted the pandas pin, since the comment in `pyproject.toml` explains it. The −1190.0 vs −1190.1 gap is floating-point drift between platforms: a policy that never balances the pendulum amplifies tiny differences. Everything else matched exactly, so it isn't a bug.
