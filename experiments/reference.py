"""Reference quantities that involve no learning.

For every environment setting of the experiment files: the regret of the uniformly
random policy and of the myopic policy ``argmax_a r_P(x, a)``, and on the grid and the
square the mean absolute value and the variance of the reward.  Also what happens to the optimum of the grid when noise is added with
the reward held fixed (the conventional noise knob of Figure 1d).

Usage:  python -m experiments.reference      (writes results/reference.json)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from experiments.run import EVAL_GRID_SIDE, EVAL_SEED, MOUNTAIN_CAR_EVAL_EPISODES
from experiments.sweep import expand
from knownq import (GridKnownQEnv, SquareKnownQEnv, make_mountain_car, regret_from_rollouts,
                    square_grid, square_regret, value_iteration)
from knownq.metrics import horizon_for

ROOT = Path(__file__).resolve().parent.parent

# The energy landscape on MountainCar: quoted in the report, not trained on.
EXTRA_SETTINGS = [{"id": "mountain_car", "target": "energy", "gap_ratio": 0.5, "gamma": 0.99}]


def reward_statistics(reward: np.ndarray) -> dict:
    return {"reward_abs_mean": float(np.mean(np.abs(reward))), "reward_var": float(np.var(reward))}


def grid_reference(cfg: dict) -> dict:
    env = GridKnownQEnv(**cfg)
    uniform = np.full((env.n_states, env.n_actions), 1.0 / env.n_actions)
    return {"regret_random": env.regret(uniform), "regret_myopic": env.regret(env.myopic_policy),
            **reward_statistics(env.reward)}


def square_reference(cfg: dict, repeats: int = 20) -> dict:
    env = SquareKnownQEnv(**cfg)
    grid = square_grid(EVAL_GRID_SIDE)
    random_regret, myopic_regret = [], []
    for repeat in range(repeats):
        rng = np.random.default_rng(repeat)
        random_regret.append(square_regret(
            env, lambda x: rng.integers(env.n_actions, size=len(x)), grid,
            seed=EVAL_SEED + repeat).mean())
        myopic_regret.append(square_regret(env, env.myopic_action, grid,
                                           seed=EVAL_SEED + repeat).mean())
    return {"regret_random": float(np.mean(random_regret)),
            "regret_myopic": float(np.mean(myopic_regret)),
            **reward_statistics(env.reward_function(grid))}


def mountain_car_reference(cfg: dict, repeats: int = 5) -> dict:
    gamma = cfg.get("gamma", 0.99)
    horizon = horizon_for(gamma, 1e-3)
    make = lambda: make_mountain_car(max_episode_steps=horizon + 1, **cfg)
    random_regret = []
    for repeat in range(repeats):
        rng = np.random.default_rng(repeat)
        random_regret.append(regret_from_rollouts(
            make, lambda obs, _: int(rng.integers(3)), MOUNTAIN_CAR_EVAL_EPISODES, gamma,
            horizon=horizon, seed=EVAL_SEED).mean())
    myopic = regret_from_rollouts(make, lambda obs, env: int(np.argmax(env.action_rewards())),
                                  MOUNTAIN_CAR_EVAL_EPISODES, gamma, horizon=horizon, seed=EVAL_SEED)
    return {"regret_random": float(np.mean(random_regret)), "regret_myopic": float(myopic.mean())}


def conventional_knob(slips=(0.0, 0.1, 0.2, 0.3)) -> list:
    """Change of the optimum of the grid when the reward computed without slip is kept."""
    reference = GridKnownQEnv(slip=0.0)
    rows = []
    for slip in slips:
        q = value_iteration(GridKnownQEnv(slip=slip).P, reference.reward, reference.gamma)
        values = q.max(axis=1)
        still_optimal = (reference.gaps == 0)[np.arange(len(q)), q.argmax(axis=1)]
        rows.append({
            "slip": slip,
            "v_change_relative": float(np.mean(np.abs(values - reference.v_star))
                                       / np.mean(np.abs(reference.v_star))),
            "policy_change": float(np.mean(~still_optimal)),
        })
    return rows


def setting_key(env_cfg: dict) -> str:
    return json.dumps(env_cfg, sort_keys=True)


def main() -> None:
    settings = {}
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        for _, _, cfg in expand(yaml.safe_load(path.read_text())):
            settings.setdefault(setting_key(cfg["env"]), cfg["env"])
    for env_cfg in EXTRA_SETTINGS:
        settings.setdefault(setting_key(env_cfg), env_cfg)
    compute = {"grid": grid_reference, "square": square_reference,
               "mountain_car": mountain_car_reference}
    reference = {}
    for key, env_cfg in settings.items():
        cfg = {k: v for k, v in env_cfg.items() if k != "id"}
        reference[key] = compute[env_cfg["id"]](cfg)
        print(f"{key}: random {reference[key]['regret_random']:.4f}, "
              f"myopic {reference[key]['regret_myopic']:.4f}", flush=True)
    output = {"settings": reference, "conventional_knob": conventional_knob()}
    (ROOT / "results" / "reference.json").write_text(json.dumps(output, indent=1))


if __name__ == "__main__":
    main()
