"""Train one agent on one environment and record diagnostics against the known Q*."""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np

import knownq
from knownq import make_mountain_car, q_error_metrics, regret_from_rollouts, square_grid, square_regret
from knownq.metrics import horizon_for
from knownq.wrappers import MOUNTAIN_CAR_HIGH, MOUNTAIN_CAR_LOW

EVAL_SEED = 12_345          # transition noise of the evaluation rollouts (common random numbers)
EVAL_GRID_SIDE = 21         # the evaluation grid G has 21 x 21 states
MOUNTAIN_CAR_EVAL_EPISODES = 20


def make_env(env_cfg: dict) -> gym.Env:
    """Build the training environment described by ``env_cfg``."""
    cfg = dict(env_cfg)
    kind = cfg.pop("id")
    if kind == "grid":
        return gym.make("knownq/Grid-v0", **cfg)        # episodes of 100 steps
    if kind == "square":
        return gym.make("knownq/Square-v0", **cfg)      # episodes of 100 steps
    if kind == "mountain_car":
        return make_mountain_car(**cfg)                 # time limit of 200 steps
    raise ValueError(f"unknown environment {kind!r}")


class Recorder:
    """Accumulates one time series per diagnostic."""

    def __init__(self):
        self.steps, self.series = [], {}

    def add(self, step: int, values: dict) -> None:
        self.steps.append(int(step))
        for name, value in values.items():
            self.series.setdefault(name, []).append(float(value))


def run_tabular(cfg: dict) -> dict:
    """Tabular Q-learning on the grid; all diagnostics are exact."""
    from experiments.agents.qlearning import QLearning

    seed, train = cfg["seed"], cfg["train"]
    env = make_env(cfg["env"])
    model = env.unwrapped
    agent_cfg = {k: v for k, v in cfg["agent"].items() if k != "kind"}
    agent = QLearning(model.n_states, model.n_actions, model.gamma, seed=seed, **agent_cfg)
    recorder = Recorder()

    def evaluate(step):
        values = q_error_metrics(agent.q, model.q_star)
        values["regret"] = model.regret(agent.greedy_policy())
        recorder.add(step, values)

    evaluate(0)
    state, _ = env.reset(seed=seed)
    for step in range(1, train["steps"] + 1):
        action = agent.act(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        agent.update(state, action, reward, next_state, terminated)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
        if step % train["eval_every"] == 0:
            evaluate(step)
    return {"steps": recorder.steps, "metrics": recorder.series}


def run_dqn(cfg: dict) -> dict:
    """DQN or Double DQN on the square or on the wrapped MountainCar."""
    import torch

    from experiments.agents.dqn import DQN

    torch.set_num_threads(1)
    seed, train, env_cfg = cfg["seed"], cfg["train"], cfg["env"]
    env = make_env(env_cfg)
    agent_cfg = {k: v for k, v in cfg["agent"].items() if k != "kind"}
    recorder = Recorder()

    if env_cfg["id"] == "square":
        model = env.unwrapped
        gamma, low, high = model.gamma, np.zeros(2), np.ones(2)
        grid = square_grid(EVAL_GRID_SIDE)
        q_star_grid = model.q_star(grid)
        agent = DQN(low, high, model.n_actions, gamma, seed=seed, **agent_cfg)

        def evaluate(step):
            values = q_error_metrics(agent.q_values(grid), q_star_grid)
            values["regret"] = square_regret(model, agent.greedy, grid, seed=EVAL_SEED).mean()
            recorder.add(step, values)

    elif env_cfg["id"] == "mountain_car":
        gamma = env.gamma
        eval_cfg = {k: v for k, v in env_cfg.items() if k != "id"}
        horizon = horizon_for(gamma, 1e-3)
        agent = DQN(MOUNTAIN_CAR_LOW, MOUNTAIN_CAR_HIGH, 3, gamma, seed=seed, **agent_cfg)

        def evaluate(step):
            regret = regret_from_rollouts(
                lambda: make_mountain_car(max_episode_steps=horizon + 1, **eval_cfg),
                lambda obs, _: int(agent.greedy(obs[None])[0]),
                MOUNTAIN_CAR_EVAL_EPISODES, gamma, horizon=horizon, seed=EVAL_SEED).mean()
            recorder.add(step, {"regret": regret})

    else:
        raise ValueError("DQN experiments support the 'square' and 'mountain_car' environments")

    evaluate(0)
    obs, _ = env.reset(seed=seed)
    for step in range(1, train["steps"] + 1):
        action = agent.act(obs, step)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        agent.observe(obs, action, reward, next_obs, terminated, step)
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()
        if step % train["eval_every"] == 0:
            evaluate(step)
    return {"steps": recorder.steps, "metrics": recorder.series}


def run_one(cfg: dict) -> dict:
    """Run the experiment described by ``cfg`` and return its record.

    ``cfg`` has the keys ``env``, ``agent``, ``train`` and ``seed``.  The seed
    determines the environment randomness, the initialisation of the agent,
    its exploration and its replay sampling.
    """
    start = time.perf_counter()
    result = run_tabular(cfg) if cfg["agent"]["kind"] == "qlearning" else run_dqn(cfg)
    result["config"] = cfg
    result["wall_time"] = time.perf_counter() - start
    result["versions"] = {"knownq": knownq.__version__, "numpy": np.__version__,
                          "gymnasium": gym.__version__}
    if cfg["agent"]["kind"] != "qlearning":
        import torch
        result["versions"]["torch"] = torch.__version__
    return result
