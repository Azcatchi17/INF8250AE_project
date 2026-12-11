"""Finite MDPs with a prescribed optimal action-value function."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .targets import Target, ascent_target, direction_vectors, make_field

__all__ = [
    "GridKnownQEnv",
    "TabularKnownQEnv",
    "grid_transition_kernel",
    "value_iteration",
]


def value_iteration(P: np.ndarray, r: np.ndarray, gamma: float, tol: float = 1e-13,
                    max_iter: int = 100_000) -> np.ndarray:
    """Optimal action-value function of the finite MDP ``(P, r, gamma)``."""
    q = np.zeros_like(r)
    for _ in range(max_iter):
        q_next = r + gamma * P @ q.max(axis=1)
        if np.max(np.abs(q_next - q)) < tol:
            return q_next
        q = q_next
    return q


def grid_transition_kernel(height: int, width: int, slip: float) -> np.ndarray:
    """Transition kernel of a grid world with slipping moves.

    Cells are indexed ``row * width + col``.  The four actions move one cell
    east, north, west and south (north increases the row).  With probability
    ``slip`` the chosen action is replaced by an action drawn uniformly from
    the four.  A move that would leave the grid leaves the state unchanged.
    """
    if not 0.0 <= slip <= 1.0:
        raise ValueError("slip must lie in [0, 1]")
    moves = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # (d_row, d_col) for E, N, W, S
    n_states, n_actions = height * width, len(moves)
    deterministic = np.zeros((n_states, n_actions), dtype=int)
    for row in range(height):
        for col in range(width):
            for a, (d_row, d_col) in enumerate(moves):
                new_row = min(max(row + d_row, 0), height - 1)
                new_col = min(max(col + d_col, 0), width - 1)
                deterministic[row * width + col, a] = new_row * width + new_col
    P = np.zeros((n_states, n_actions, n_states))
    states = np.arange(n_states)
    for a in range(n_actions):
        for executed in range(n_actions):
            prob = slip / n_actions + (1.0 - slip) * (executed == a)
            np.add.at(P[:, a, :], (states, deterministic[:, executed]), prob)
    return P


class TabularKnownQEnv(gym.Env):
    """Finite MDP whose optimal action-value function is ``q_star``.

    The expected reward is ``r_P(x, a) = Q*(x, a) - gamma * sum_x' P(x'|x, a) V*(x')``.
    The task is continuing: ``step`` never terminates.  The first state is uniform.

    Parameters
    ----------
    P : array of shape (S, A, S)
        Transition kernel.
    q_star : array of shape (S, A)
        Prescribed optimal action-value function.
    gamma : float
        Discount factor in [0, 1).
    """

    metadata = {"render_modes": []}

    def __init__(self, P, q_star, gamma: float):
        P = np.asarray(P, dtype=float)
        q_star = np.asarray(q_star, dtype=float)
        if P.ndim != 3 or P.shape[0] != P.shape[2] or q_star.shape != P.shape[:2]:
            raise ValueError("P must have shape (S, A, S) and q_star shape (S, A)")
        if not np.allclose(P.sum(axis=2), 1.0) or P.min() < 0:
            raise ValueError("each P[x, a] must be a probability vector")
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must lie in [0, 1)")
        self.P = P
        self.gamma = float(gamma)
        self.n_states, self.n_actions = q_star.shape
        self.q_star = q_star
        self.v_star = q_star.max(axis=1)
        self.gaps = self.v_star[:, None] - q_star
        self.expected_next_value = P @ self.v_star
        self.reward = q_star - self.gamma * self.expected_next_value
        self.initial_distribution = np.full(self.n_states, 1.0 / self.n_states)
        self._cdf = np.cumsum(P, axis=2)
        self._initial_cdf = np.cumsum(self.initial_distribution)
        self.observation_space = spaces.Discrete(self.n_states)
        self.action_space = spaces.Discrete(self.n_actions)
        self._state = 0

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and "state" in options:
            self._state = int(options["state"])
        else:
            draw = self.np_random.random()
            self._state = min(int(np.searchsorted(self._initial_cdf, draw, side="right")),
                              self.n_states - 1)
        return self._state, {}

    def step(self, action):
        x, a = self._state, int(action)
        draw = self.np_random.random()
        x_next = min(int(np.searchsorted(self._cdf[x, a], draw, side="right")), self.n_states - 1)
        reward = self.reward[x, a]
        self._state = x_next
        return x_next, float(reward), False, False, {"gap": float(self.gaps[x, a])}

    # ------------------------------------------------------------------ exact quantities
    @property
    def optimal_policy(self) -> np.ndarray:
        """An optimal deterministic policy, shape (S,)."""
        return np.argmax(self.q_star, axis=1)

    @property
    def myopic_policy(self) -> np.ndarray:
        """The policy that maximises the expected immediate reward."""
        return np.argmax(self.reward, axis=1)

    def _as_stochastic(self, policy) -> np.ndarray:
        policy = np.asarray(policy)
        if policy.ndim == 1:
            matrix = np.zeros((self.n_states, self.n_actions))
            matrix[np.arange(self.n_states), policy.astype(int)] = 1.0
            return matrix
        return policy.astype(float)

    def regret_per_state(self, policy) -> np.ndarray:
        """Exact ``V*(x) - V^pi(x)`` for every state.

        ``policy`` is an array of actions, shape (S,), or a matrix of action
        probabilities, shape (S, A).  By the performance difference lemma the
        regret solves ``(I - gamma P^pi) regret = gap^pi``, where
        ``gap^pi(x) = sum_a pi(a|x) (V*(x) - Q*(x, a))``.
        """
        pi = self._as_stochastic(policy)
        P_pi = np.einsum("xa,xay->xy", pi, self.P)
        gap_pi = np.sum(pi * self.gaps, axis=1)
        return np.linalg.solve(np.eye(self.n_states) - self.gamma * P_pi, gap_pi)

    def regret(self, policy) -> float:
        """Exact regret of ``policy`` from the uniform initial distribution."""
        return float(self.initial_distribution @ self.regret_per_state(policy))

    def policy_value(self, policy) -> np.ndarray:
        """Exact ``V^pi`` computed from the reward, shape (S,)."""
        pi = self._as_stochastic(policy)
        P_pi = np.einsum("xa,xay->xy", pi, self.P)
        r_pi = np.sum(pi * self.reward, axis=1)
        return np.linalg.solve(np.eye(self.n_states) - self.gamma * P_pi, r_pi)


class GridKnownQEnv(TabularKnownQEnv):
    """Grid world with slipping moves and a prescribed Q*.

    Cell centres are placed on a regular lattice of spacing ``1 / width`` inside
    ``[0, 1] x [0, height / width]`` and the target is evaluated there.

    Parameters
    ----------
    height, width : int
        Grid size (default 5 x 10, i.e. 50 states).
    slip : float
        Probability that the chosen move is replaced by a uniformly random one.
    target : {"unimodal", "multimodal"} or Target
        Value landscape, or a fully specified target with four actions.
    gap_ratio : float
        Gap scale in units of ``gamma * cell_size``.  Ignored if ``target`` is
        a :class:`Target`.
    gamma :
        See :class:`TabularKnownQEnv`.
    """

    def __init__(self, height: int = 5, width: int = 10, slip: float = 0.1,
                 target="unimodal", gap_ratio: float = 0.5, gamma: float = 0.95):
        self.height, self.width, self.slip = int(height), int(width), float(slip)
        self.cell_size = 1.0 / self.width
        rows, cols = np.divmod(np.arange(self.height * self.width), self.width)
        self.positions = np.stack([(cols + 0.5), (rows + 0.5)], axis=1) * self.cell_size
        if isinstance(target, Target):
            self.target = target
        else:
            extent = (1.0, self.height / self.width)
            field = make_field(target).rescaled(extent)
            self.target = ascent_target(field, direction_vectors(4),
                                        gap_scale=gap_ratio * gamma * self.cell_size)
        self.gap_ratio = float(gap_ratio)
        P = grid_transition_kernel(self.height, self.width, self.slip)
        super().__init__(P, self.target.q_star(self.positions), gamma)
