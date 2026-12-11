"""DQN and Double DQN."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


class ReplayBuffer:
    """Uniform replay of transitions (x, a, r, x', terminated)."""

    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self._cursor = 0

    def add(self, obs, action, reward, next_obs, terminated) -> None:
        i = self._cursor
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminated[i] = float(terminated)
        self._cursor = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        index = rng.integers(self.size, size=batch_size)
        return (torch.from_numpy(self.obs[index]), torch.from_numpy(self.actions[index]),
                torch.from_numpy(self.rewards[index]), torch.from_numpy(self.next_obs[index]),
                torch.from_numpy(self.terminated[index]))


class DQN:
    """Deep Q-network agent (Mnih et al., 2015), optionally with Double DQN targets.

    The two variants differ only in the bootstrap value of the next state:
    DQN uses ``max_a Q_target(x', a)``; Double DQN evaluates, with the target
    network, the action that is greedy for the online network.  A truncated
    episode is not a terminal transition: the buffer stores ``terminated``
    only, so the target bootstraps through time limits.

    Observations are mapped affinely from ``[obs_low, obs_high]`` to
    ``[-1, 1]`` before entering the network.
    """

    def __init__(self, obs_low, obs_high, n_actions: int, gamma: float, *, double: bool = False,
                 hidden=(128, 128), lr: float = 2.5e-4, batch_size: int = 64,
                 buffer_size: int = 100_000, learning_starts: int = 1_000, train_every: int = 1,
                 target_update_every: int = 100, eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay_steps: int = 10_000, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng([seed, 1])
        obs_low = np.asarray(obs_low, dtype=np.float32)
        obs_high = np.asarray(obs_high, dtype=np.float32)
        self._centre = torch.from_numpy((obs_high + obs_low) / 2)
        self._half_range = torch.from_numpy((obs_high - obs_low) / 2)
        layers, width = [], len(obs_low)
        for units in hidden:
            layers += [nn.Linear(width, units), nn.ReLU()]
            width = units
        layers.append(nn.Linear(width, n_actions))
        self.net = nn.Sequential(*layers)
        self.target_net = copy.deepcopy(self.net)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, len(obs_low))
        self.n_actions = n_actions
        self.gamma = gamma
        self.double = double
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.train_every = train_every
        self.target_update_every = target_update_every
        self.eps_start, self.eps_end, self.eps_decay_steps = eps_start, eps_end, eps_decay_steps

    def _forward(self, network: nn.Module, obs: torch.Tensor) -> torch.Tensor:
        return network((obs - self._centre) / self._half_range)

    def epsilon(self, step: int) -> float:
        fraction = min(step / max(self.eps_decay_steps, 1), 1.0)
        return self.eps_start + fraction * (self.eps_end - self.eps_start)

    @torch.no_grad()
    def q_values(self, obs) -> np.ndarray:
        """Online estimates for a batch of observations, shape (N, n_actions)."""
        obs = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        return self._forward(self.net, obs).numpy().astype(np.float64)

    def greedy(self, obs) -> np.ndarray:
        return np.argmax(self.q_values(obs), axis=1)

    def act(self, obs, step: int) -> int:
        if self.rng.random() < self.epsilon(step):
            return int(self.rng.integers(self.n_actions))
        return int(self.greedy(np.asarray(obs)[None])[0])

    def observe(self, obs, action, reward, next_obs, terminated, step: int) -> None:
        """Store a transition, then update the networks if it is time to."""
        self.buffer.add(obs, action, reward, next_obs, terminated)
        if step >= self.learning_starts and step % self.train_every == 0:
            self._train_step()
        if step % self.target_update_every == 0:
            self.target_net.load_state_dict(self.net.state_dict())

    def _train_step(self) -> None:
        obs, actions, rewards, next_obs, terminated = self.buffer.sample(self.batch_size, self.rng)
        with torch.no_grad():
            next_target = self._forward(self.target_net, next_obs)
            if self.double:
                best = self._forward(self.net, next_obs).argmax(dim=1, keepdim=True)
                next_value = next_target.gather(1, best).squeeze(1)
            else:
                next_value = next_target.max(dim=1).values
            target = rewards + self.gamma * (1.0 - terminated) * next_value
        prediction = self._forward(self.net, obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(prediction, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
