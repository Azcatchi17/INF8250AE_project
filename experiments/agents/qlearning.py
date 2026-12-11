"""Tabular Q-learning."""

import numpy as np


class QLearning:
    """Q-learning with a constant step size and an epsilon-greedy behaviour policy.

    ``epsilon = 1`` gives the uniformly random behaviour policy used in the report.
    """

    def __init__(self, n_states: int, n_actions: int, gamma: float, step_size: float = 0.1,
                 epsilon: float = 1.0, seed: int = 0):
        self.q = np.zeros((n_states, n_actions))
        self.n_actions = n_actions
        self.gamma = gamma
        self.step_size = step_size
        self.epsilon = epsilon
        self.rng = np.random.default_rng([seed, 1])

    def act(self, state: int) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q[state]))

    def update(self, state: int, action: int, reward: float, next_state: int,
               terminated: bool) -> None:
        bootstrap = 0.0 if terminated else self.gamma * np.max(self.q[next_state])
        self.q[state, action] += self.step_size * (reward + bootstrap - self.q[state, action])

    def greedy_policy(self) -> np.ndarray:
        return np.argmax(self.q, axis=1)
