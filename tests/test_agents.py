"""Tests of the learning agents and of the experiment runner."""

import numpy as np
import pytest

from experiments.agents.qlearning import QLearning
from experiments.run import run_one
from knownq import GridKnownQEnv


def train(agent, env, steps, seed=0):
    state, _ = env.reset(seed=seed)
    for _ in range(steps):
        action = agent.act(state)
        next_state, reward, terminated, _, _ = env.step(action)
        agent.update(state, action, reward, next_state, terminated)
        state = next_state
    return agent


def test_q_learning_recovers_q_star_without_noise():
    env = GridKnownQEnv(slip=0.0)
    agent = QLearning(env.n_states, env.n_actions, env.gamma, step_size=1.0, epsilon=1.0)
    train(agent, env, 100_000)
    assert np.max(np.abs(agent.q - env.q_star)) < 1e-3
    assert env.regret(agent.greedy_policy()) == 0.0


def test_runs_are_reproducible_and_variants_differ():
    cfg = {
        "env": {"id": "square", "noise": 0.05},
        "agent": {"kind": "dqn", "double": False, "hidden": [16, 16], "batch_size": 16,
                  "buffer_size": 500, "learning_starts": 50, "target_update_every": 50,
                  "eps_decay_steps": 200},
        "train": {"steps": 300, "eval_every": 150},
        "seed": 4,
    }
    first, second = run_one(cfg), run_one(cfg)
    assert first["metrics"] == second["metrics"]
    double = run_one(dict(cfg, agent=dict(cfg["agent"], double=True)))
    assert double["metrics"]["mse"] != first["metrics"]["mse"]
    assert all(np.isfinite(v).all() for v in first["metrics"].values())


def test_tabular_runner_records_exact_diagnostics():
    cfg = {"env": {"id": "grid", "slip": 0.1},
           "agent": {"kind": "qlearning", "step_size": 0.1, "epsilon": 1.0},
           "train": {"steps": 2_000, "eval_every": 1_000}, "seed": 0}
    record = run_one(cfg)
    assert record["steps"] == [0, 1_000, 2_000]
    assert {"mse", "bias", "adv_mse", "regret"} <= set(record["metrics"])
    assert record["metrics"]["regret"][0] > record["metrics"]["regret"][-1] >= 0.0
