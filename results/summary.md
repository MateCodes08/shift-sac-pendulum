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
