# AI & Control: task for new members

**Hand in:** a link to a Git repository (GitHub, GitLab or similar) or a zip, sent to José.

## Who we are

Team SHIFT is building an AI controller for a hospital microgrid in the Netherlands. The hospital has:
- solar panels and a battery;
- an electrolyser, which turns spare electricity into hydrogen;
- a hydrogen tank;
- a fuel cell, which turns the hydrogen back into electricity when the grid fails.

The AI & Control cluster trains a reinforcement-learning agent (SAC) to run this system. We compare it with a model-predictive controller (MPC), which re-solves an optimisation over the forecasts at every step. This task is a small version of that work.

## Part 1: train SAC on Pendulum

1. Set up a Python environment with pinned versions: Python 3.12, Gymnasium 1.x, Stable-Baselines3 2.x. Someone else must be able to reproduce your results from your README with one or two commands.
2. Train SAC from Stable-Baselines3 on Gymnasium's `Pendulum-v1`, with 3 different seeds and at most 50,000 steps each. Default hyperparameters are fine. If you change one, say why.
3. Evaluate each trained agent with deterministic actions on 20 episodes it never trained on: reset seeds 1000 to 1019. Run a random policy on the same 20 episodes.
4. Take the angular velocity away.
   - The observation is `[cos θ, sin θ, θ̇]`. Write an observation wrapper that removes θ̇, then train and evaluate as above.
   - Then get the agent to do well again **without giving it the velocity back**. Change only what the agent observes, not SAC or its hyperparameters.
5. Report:
   - a table with the mean and standard deviation of the episode return for each seed, the random policy, and the two versions from step 4;
   - one plot of episode return against training steps;
   - at most 100 words on what happened in step 4, and why.

**Target:** every seed's mean evaluation return in step 3 is above −250. The random policy gets about −1,200.

## Part 2: coding agents

We write most of our code with coding agents. We use Claude Code; Cursor, Copilot, Codex or anything similar is fine for this task. Used well, an agent lets a small team do a lot. Used badly, it produces confident, wrong code. This part is about how you use one.

**Do this while you work on Part 1:**
1. **Set up a coding agent for your repository.** Include the project instructions file your tool reads: `CLAUDE.md`, `AGENTS.md`, `.cursor/rules` or `.github/copilot-instructions.md`. Keep it short, and write it for the next person or agent who opens your repository.
2. **Keep an agent log of at most 5 entries.** For each one: what you asked, what came back, and what you kept or changed. Include at least one time the agent was wrong or unhelpful, and how you noticed.

**Then answer these questions,** each in at most 150 words. There is no single right answer; we want your reasoning.

1. **Context.**
   - You join our project and want an agent to add a feature to our Gymnasium environment. What would you give it before the first prompt?
   - What would you leave out?
   - Why can too much context hurt?
2. **Asking well.**
   - Rewrite this prompt so an agent can do it well: *"make the SAC agent better"*.
   - What makes a task the right size for one request?
3. **Checking the output.** How do you know code an agent wrote is correct? Name concrete checks for an environment or a training script, beyond "I read it".
4. **Invented numbers.** An agent writes a battery model and fills in an efficiency and a capacity by itself.
   - What is the risk?
   - How do you stop numbers like these from ending up in your results?
5. **Permissions and risks.**
   - Our repository is public. What would you let an agent do on its own: read files, run tests, run shell commands, commit, push?
   - What would you not let it do?
   - Name two things that must never end up in a prompt or a commit.
6. **Working as a team.** Three people, each with their own agent, work in one repository. How do you keep the work from colliding, and keep it reviewable?

## What to hand in

- A README covering:
  - how to set up and run everything;
  - how long each step takes on your machine;
  - roughly how many hours you spent;
  - what you would do with one more day.
- Your code.
- Your coding agent's instructions file and your agent log.
- The results tables (CSV or Markdown) and the plots (PNG).
- Your explanation from Part 1 and your answers to Part 2, in Markdown or PDF.

## Questions

Email Pepe at ai@teamshiftenergy.com.
