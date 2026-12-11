"""Train all the seeds of one setting of the square in a single process.

``run_square_batch`` runs the same computation as ``experiments.run.run_dqn``
for each seed: the same initial weights, the same random draws in the same
order (environment, exploration, replay sampling), the same updates and the
same evaluation.  The seeds stay independent; they are only stacked along a
leading axis so that one batched matrix product serves them all, which is
several times faster than one process per seed.  Agreement with the
single-seed implementation is checked in ``tests/test_batched.py``.
"""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
import torch
from gymnasium.utils import seeding
from torch import nn

import knownq
from experiments.run import EVAL_GRID_SIDE, EVAL_SEED
from knownq import SquareKnownQEnv, q_error_metrics, square_grid
from knownq.metrics import horizon_for

EPISODE_STEPS = 100


def _initial_parameters(seed: int, hidden, n_actions: int):
    """Weights of the single-seed agent for this seed (same construction order)."""
    torch.manual_seed(seed)
    sizes = [2, *hidden, n_actions]
    layers = [nn.Linear(n_in, n_out) for n_in, n_out in zip(sizes[:-1], sizes[1:])]
    return [(layer.weight.detach().T.clone(), layer.bias.detach().clone()) for layer in layers]


def _forward(weights, biases, obs: torch.Tensor) -> torch.Tensor:
    """Batched networks: ``obs`` has shape (seeds, batch, 2), in [0, 1]^2."""
    hidden = (obs - 0.5) / 0.5
    last = len(weights) - 1
    for k, (weight, bias) in enumerate(zip(weights, biases)):
        hidden = torch.baddbmm(bias, hidden, weight)
        if k < last:
            hidden = torch.relu(hidden)
    return hidden


def run_square_batch(cfg: dict, seeds: list) -> list:
    """Run DQN or Double DQN on the square for several seeds at once.

    ``cfg`` has the keys ``env``, ``agent`` and ``train`` (see ``run_one``).
    Returns one record per seed, in the format of ``run_one``.
    """
    start = time.perf_counter()
    torch.set_num_threads(1)
    env_cfg = {k: v for k, v in cfg["env"].items() if k != "id"}
    agent = {"double": False, "hidden": (128, 128), "lr": 2.5e-4, "batch_size": 64,
             "buffer_size": 100_000, "learning_starts": 1_000, "train_every": 1,
             "target_update_every": 100, "eps_start": 1.0, "eps_end": 0.05,
             "eps_decay_steps": 10_000}
    agent.update({k: v for k, v in cfg["agent"].items() if k != "kind"})
    train = cfg["train"]
    model = SquareKnownQEnv(**env_cfg)
    n_seeds, n_actions, gamma = len(seeds), model.n_actions, model.gamma
    rows = np.arange(n_seeds)

    # ---- agents: stacked parameters, one optimiser, one buffer and two generators per seed
    initial = [_initial_parameters(seed, agent["hidden"], n_actions) for seed in seeds]
    weights = [torch.stack([p[k][0] for p in initial]).requires_grad_() for k in range(len(initial[0]))]
    biases = [torch.stack([p[k][1] for p in initial]).unsqueeze(1).requires_grad_()
              for k in range(len(initial[0]))]
    target_weights = [w.detach().clone() for w in weights]
    target_biases = [b.detach().clone() for b in biases]
    optimizer = torch.optim.Adam(weights + biases, lr=agent["lr"])
    agent_rngs = [np.random.default_rng([seed, 1]) for seed in seeds]
    env_rngs = [seeding.np_random(seed)[0] for seed in seeds]
    capacity, batch_size = agent["buffer_size"], agent["batch_size"]
    buffer_obs = np.zeros((n_seeds, capacity, 2), dtype=np.float32)
    buffer_next = np.zeros((n_seeds, capacity, 2), dtype=np.float32)
    buffer_action = np.zeros((n_seeds, capacity), dtype=np.int64)
    buffer_reward = np.zeros((n_seeds, capacity), dtype=np.float32)
    size = cursor = 0

    # ---- evaluation: the same grid and the same transition noise as the single-seed runs
    grid = square_grid(EVAL_GRID_SIDE)
    n_grid = len(grid)
    q_star_grid = model.q_star(grid)
    grid_tensor = torch.from_numpy(np.broadcast_to(grid.astype(np.float32), (n_seeds, n_grid, 2)).copy())
    horizon = horizon_for(gamma)
    eval_rng = np.random.default_rng(EVAL_SEED)
    eval_noise = [np.tile(eval_rng.integers(model.n_noise, size=n_grid), n_seeds)
                  for _ in range(horizon)]
    steps_record = []
    series = [dict() for _ in seeds]

    @torch.no_grad()
    def q_values(obs: np.ndarray) -> np.ndarray:
        """``obs`` (seeds, batch, 2) -> estimates (seeds, batch, actions)."""
        return _forward(weights, biases, torch.from_numpy(obs.astype(np.float32))).numpy().astype(np.float64)

    def evaluate(step: int) -> None:
        with torch.no_grad():
            estimates = _forward(weights, biases, grid_tensor).numpy().astype(np.float64)
        x = np.tile(grid, (n_seeds, 1))
        regret, discount = np.zeros(n_seeds * n_grid), 1.0
        for t in range(horizon):
            action = np.argmax(q_values(x.reshape(n_seeds, n_grid, 2)), axis=2).ravel()
            x, _, gap = model.transition(x, action, eval_noise[t])
            regret += discount * gap
            discount *= gamma
        regret = regret.reshape(n_seeds, n_grid).mean(axis=1)
        steps_record.append(int(step))
        for i in range(n_seeds):
            values = q_error_metrics(estimates[i], q_star_grid)
            values["regret"] = regret[i]
            for name, value in values.items():
                series[i].setdefault(name, []).append(float(value))

    evaluate(0)
    obs = np.stack([rng.random(2) for rng in env_rngs])
    for step in range(1, train["steps"] + 1):
        # act (epsilon-greedy)
        fraction = min(step / max(agent["eps_decay_steps"], 1), 1.0)
        epsilon = agent["eps_start"] + fraction * (agent["eps_end"] - agent["eps_start"])
        action = np.argmax(q_values(obs[:, None, :])[:, 0, :], axis=1)
        for i, rng in enumerate(agent_rngs):
            if rng.random() < epsilon:
                action[i] = rng.integers(n_actions)
        # environment
        noise = np.array([rng.integers(model.n_noise) for rng in env_rngs])
        next_obs, reward, _ = model.transition(obs, action, noise)
        # store
        buffer_obs[:, cursor], buffer_next[:, cursor] = obs, next_obs
        buffer_action[:, cursor], buffer_reward[:, cursor] = action, reward
        cursor = (cursor + 1) % capacity
        size = min(size + 1, capacity)
        # learn
        if step >= agent["learning_starts"] and step % agent["train_every"] == 0:
            index = np.stack([rng.integers(size, size=batch_size) for rng in agent_rngs])
            batch_obs = torch.from_numpy(buffer_obs[rows[:, None], index])
            batch_next = torch.from_numpy(buffer_next[rows[:, None], index])
            batch_action = torch.from_numpy(buffer_action[rows[:, None], index])
            batch_reward = torch.from_numpy(buffer_reward[rows[:, None], index])
            with torch.no_grad():
                next_target = _forward(target_weights, target_biases, batch_next)
                if agent["double"]:
                    best = _forward(weights, biases, batch_next).argmax(dim=2, keepdim=True)
                    next_value = next_target.gather(2, best).squeeze(2)
                else:
                    next_value = next_target.max(dim=2).values
                target = batch_reward + gamma * next_value
            prediction = _forward(weights, biases, batch_obs).gather(
                2, batch_action.unsqueeze(2)).squeeze(2)
            loss = nn.functional.smooth_l1_loss(prediction, target, reduction="none").mean(dim=1).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if step % agent["target_update_every"] == 0:
            with torch.no_grad():
                for target_tensor, tensor in zip(target_weights + target_biases, weights + biases):
                    target_tensor.copy_(tensor)
        # time limit: every seed is truncated at the same step and restarts from a uniform state
        obs = next_obs
        if step % EPISODE_STEPS == 0:
            obs = np.stack([rng.random(2) for rng in env_rngs])
        if step % train["eval_every"] == 0:
            evaluate(step)

    wall_time = (time.perf_counter() - start) / n_seeds
    versions = {"knownq": knownq.__version__, "numpy": np.__version__,
                "gymnasium": gym.__version__, "torch": torch.__version__}
    return [{"steps": steps_record, "metrics": series[i], "config": dict(cfg, seed=seed),
             "wall_time": wall_time, "versions": versions} for i, seed in enumerate(seeds)]
