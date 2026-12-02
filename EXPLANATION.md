# Part 1, step 4: what happened and why

Without θ̇, the observation [cos θ, sin θ] no longer describes the whole state: at the same angle the pendulum can swing left or right, fast or slow, and each needs different torque. The agent can't tell these apart, so it never learns the swing-up: −1241, as bad as random (−1210).

The fix stacks the last two frames. Pendulum moves θ by θ̇·dt each step, so the angle change between frames gives θ̇ exactly. The agent recovers to −149 (full: −153) but learns more slowly (about 16k instead of 5k steps), because it must work out velocity itself.
