# knownq

Gymnasium environments whose optimal action-value function Q* is known in closed form, so that
the value error, the overestimation and the regret of an agent can be measured exactly.

Code of the INF8250AE project report ([`report/main.pdf`](report/main.pdf)), Polytechnique
Montréal, Fall 2026. Ilyes Jamoussi, Paul Besse, Félix Paille Dowell.

## Install

```bash
uv sync
```

## Use

```python
import gymnasium as gym, numpy as np, knownq

env = gym.make("knownq/Square-v0", n_actions=4, noise=0.05, gap_ratio=0.5)
obs, _ = env.reset(seed=0)
model = env.unwrapped                     # exposes q_star, v_star, gaps, optimal_action
obs, reward, terminated, truncated, info = env.step(int(np.argmax(model.q_star(obs))))
assert info["gap"] == 0.0                 # action gap of the action just taken
```

Section 4 of the report describes the environments, the wrapper for deterministic simulators
and user-supplied targets.

## Reproduce

```bash
make test          # test suite
make experiments   # the 1200 runs, about 18.5 CPU-hours; finished runs are skipped
make report        # figures, tables and report/main.pdf from results/
```

`results/` holds one record per run, so `make report` does not rerun the experiments. Each file
in `configs/` is one experiment.

## Layout

```
src/knownq/    package: targets, environments, wrapper, diagnostics
experiments/   agents, runs, figures and tables of the report
configs/       one file per experiment
results/       one record per run
tests/         tests
report/        LaTeX sources and compiled report
```

## License

[MIT](LICENSE)
