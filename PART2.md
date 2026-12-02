# Part 2: coding agents

Each answer at most 150 words.

## 1. Context
*You join our project and want an agent to add a feature to our Gymnasium environment. What would you give it before the first prompt? What would you leave out? Why can too much context hurt?*
The goal and the "done" test. What the feature is for, and how you'll know it works. For example: "add a hydrogen tank level to the observation; done when the tests pass and the episode return on the reference scenario is unchanged".  I would leave out the whole codebase, old experiment logs, meeting notes, unrelated modules, long Slack threads. Context can hurt because of outdated or conflicting information. An old design doc says one thing and the code says another, and the agent may follow the wrong one.



## 2. Asking well
*Rewrite this prompt so an agent can do it well: "make the SAC agent better". What makes a task the right size for one request?*

**Rewritten prompt:** "Make the SAC agent on `Pendulum-v1` more consistent. Reduce the spread of evaluation returns across the 3 training seeds and the number of episodes below −250, using deterministic actions on reset seeds 1000–1019. The baseline is in `results/summary.csv`. Change only the observation wrapper: SAC, its hyperparameters, the reward and the evaluation seeds stay fixed. Budget: 50k steps per run, 3 seeds. First propose up to 3 ideas and wait for my OK. Then test one idea per commit and report a before/after table. Stop and ask if an idea needs more compute."

**Right size:** one request should be one change I can check with one test or one table. Testing ideas one at a time means that if the spread gets worse, I know which change caused it. A request that changes several things at once can't be reviewed or trusted.

## 3. Checking the output
*How do you know code an agent wrote is correct? Name concrete checks for an environment or a training script, beyond "I read it".*

I run the code and check the outputs against values I expect:

**For an environment:**

- Compare outputs with values I know: for example, `[cos θ, sin θ]` must match the true angle in the env's internal state.
- Replay the same seed and actions through the original and the modified env: rewards must be identical, so the wrapper changed only the observation.
- Check a baseline: a random policy should score about −1,200 on Pendulum.

**For a training script:**

- Do a short smoke run first, check the learning curve goes up, and that the same seed gives the same result.
- Re-evaluate the saved models separately and compare with the reported numbers.

Finally, I test the tests: I break the code on purpose and check they fail. In Part 1, an independent checker caught a bug the agent's own unit tests had missed.


## 4. Invented numbers
*An agent writes a battery model and fills in an efficiency and a capacity by itself. What is the risk? How do you stop numbers like these from ending up in your results?*

**Risk:** the numbers look reasonable. Something like 95% efficiency and 500 kWh doesn't stand out, so nobody questions it. But nobody can say where it came from: was it measured, taken from a datasheet, or invented? Every result built on that model, from SAC's policy to the MPC comparison and the cost savings, then rests on a value nobody can check or defend.

**Prevention:** don't let the model have defaults. Every physical parameter must come from one config file, with its source noted next to it (datasheet, measurement, or a team decision). If a value is missing, the code stops with an error instead of falling back to a guess. So an agent can't quietly fill in a number. I used the same idea in Part 1: my `CLAUDE.md` says no number is typed by hand, and everything comes from `results/`.

## 5. Permissions and risks
*Our repository is public. What would you let an agent do on its own: read files, run tests, run shell commands, commit, push? What would you not let it do? Name two things that must never end up in a prompt or a commit.*
**On its own:** read files, run the tests, run safe commands from an allowlist (`pytest`, `uv sync`, `git status`, `git diff`, smoke runs), and commit locally on a feature branch. It's all easy to undo, and nothing leaves my laptop.

**Only after asking me:** any other shell command, especially deleting files, installing new packages, or anything that uses the network.

**Never on its own: push.** The repo is public, so a push publishes immediately and can't really be taken back. I push only after reviewing the diff myself. My Part 1 `CLAUDE.md` said exactly that.

**Never in a prompt or a commit:** (1) secrets such as API keys, tokens or `.env` files: once pushed they are public for good and must be revoked; (2) the hospital's private data, such as patient or real grid data: a prompt sends it to an outside service, and a commit publishes it.


## 6. Working as a team
*Three people, each with their own agent, work in one repository. How do you keep the work from colliding, and keep it reviewable?*

**Avoiding collisions:** every task gets its own branch, so each person and their agent works in isolation, never directly on `main`. Agents edit fast and across many files. If two agents work on the same branch, they overwrite each other's changes, and nobody can tell which agent changed what.

**Keeping it reviewable:** every result must be reproducible. Any number in a pull request, like an evaluation return or a cost saving, comes with the exact command, seeds and commit that produced it, so a teammate can re-run it instead of trusting it. A branch is only merged into `main` after a teammate (not the agent that wrote it) has reviewed it and re-checked the numbers. I did this in Part 1: the trained models are committed and `verify_part1.py` re-runs them itself, so anyone can check my table without retraining.