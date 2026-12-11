"""Continuous-state, discrete-action MDP on the unit square with a prescribed Q*."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .targets import Target, ascent_target, direction_vectors, make_field

__all__ = ["SquareKnownQEnv"]


class SquareKnownQEnv(gym.Env):
    """Navigation on ``[0, 1]^2`` with finite-support transition noise.

    State ``x`` lies in the unit square.  Action ``a`` selects a unit vector
    ``u_a``; the next state is

        x' = clip(x + step_size * u_a + noise * xi,  0, 1),

    where ``xi`` is drawn uniformly from the eight compass directions.  Because
    the noise takes finitely many values, the expectation in the reward

        r_P(x, a) = Q*(x, a) - gamma * E[V*(X') | x, a]

    is a finite sum and is computed exactly.  The task is continuing: ``step``
    never terminates.  Register a time limit to obtain episodes.

    Parameters
    ----------
    n_actions : int
        Number of distinct move directions (angles ``2*pi*k/n_actions``).
    copies : int
        Number of copies of each direction.  The action set has
        ``n_actions * copies`` elements; copies of a direction are duplicates.
    target : {"unimodal", "multimodal"}, GaussianMixture-like or Target
        A value landscape with ``value`` and ``grad`` methods, or a target.
    gap_ratio : float
        Gap scale in units of ``gamma * step_size``.  To first order in
        ``step_size`` the reward does not depend on the action when
        ``gap_ratio = 1``; below 1 the immediate reward favours the worst
        action.  Ignored if ``target`` is a :class:`Target`.
    noise : float
        Length of the noise displacement (0 gives deterministic dynamics).
    step_size : float
        Length of a move.
    gamma : float
        Discount factor in [0, 1).
    """

    metadata = {"render_modes": []}

    def __init__(self, n_actions: int = 4, copies: int = 1, target="unimodal",
                 gap_ratio: float = 0.5, noise: float = 0.05, step_size: float = 0.05,
                 gamma: float = 0.95):
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must lie in [0, 1)")
        if noise < 0 or step_size <= 0:
            raise ValueError("noise must be non-negative and step_size positive")
        self.gamma = float(gamma)
        self.step_size = float(step_size)
        self.noise = float(noise)
        self.gap_ratio = float(gap_ratio)
        self.action_vectors = direction_vectors(n_actions, copies)
        if isinstance(target, Target):
            self.target = target
        else:
            field = make_field(target) if isinstance(target, str) else target
            self.target = ascent_target(field, self.action_vectors,
                                        gap_scale=gap_ratio * self.gamma * self.step_size)
        if self.target.n_actions != len(self.action_vectors):
            raise ValueError("target and environment disagree on the number of actions")
        if self.noise > 0:
            self.noise_vectors = self.noise * direction_vectors(8)
        else:
            self.noise_vectors = np.zeros((1, 2))
        self.n_noise = len(self.noise_vectors)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float64)
        self.action_space = spaces.Discrete(len(self.action_vectors))
        self._state = np.full(2, 0.5)

    # ------------------------------------------------------------------ known optimum
    @property
    def n_actions(self) -> int:
        return len(self.action_vectors)

    def q_star(self, x) -> np.ndarray:
        """Optimal action values at ``x``, shape ``x.shape[:-1] + (n_actions,)``."""
        return self.target.q_star(x)

    def v_star(self, x) -> np.ndarray:
        return self.target.v_star(x)

    def gaps(self, x) -> np.ndarray:
        return self.target.gaps(x)

    def optimal_action(self, x) -> np.ndarray:
        return self.target.optimal_action(x)

    # ------------------------------------------------------------------ model (batched)
    def successors(self, x, action=None) -> np.ndarray:
        """All possible next states.

        Returns an array of shape ``x.shape[:-1] + (n_actions, n_noise, 2)``, or
        ``x.shape[:-1] + (n_noise, 2)`` if ``action`` is given (an array of
        actions broadcastable to ``x.shape[:-1]``).
        """
        x = np.asarray(x, dtype=float)
        if action is None:
            moved = x[..., None, None, :] + self.step_size * self.action_vectors[:, None, :]
        else:
            moved = (x + self.step_size * self.action_vectors[np.asarray(action)])[..., None, :]
        return np.clip(moved + self.noise_vectors, 0.0, 1.0)

    def expected_next_value(self, x) -> np.ndarray:
        """``E[V*(X') | x, a]`` for every action, shape ``x.shape[:-1] + (n_actions,)``."""
        return self.target.v_star(self.successors(x)).mean(axis=-1)

    def reward_function(self, x) -> np.ndarray:
        """Expected reward ``r_P(x, .)``, shape ``x.shape[:-1] + (n_actions,)``."""
        return self.target.q_star(x) - self.gamma * self.expected_next_value(x)

    def myopic_action(self, x) -> np.ndarray:
        """Action maximising the expected immediate reward."""
        return np.argmax(self.reward_function(x), axis=-1)

    def transition(self, x, action, noise_index):
        """Transitions of a batch of states for given noise values.

        ``x`` has shape (N, 2); ``action`` and ``noise_index`` have shape (N,),
        the latter indexing ``noise_vectors``.  Returns the next states, the
        rewards and the action gaps of the chosen actions.
        """
        x = np.asarray(x, dtype=float)
        action = np.asarray(action, dtype=int)
        noise_index = np.asarray(noise_index, dtype=int)
        rows = np.arange(len(x))
        candidates = self.successors(x, action)                      # (N, n_noise, 2)
        values = self.target.v_star(candidates)                      # (N, n_noise)
        gap = self.target.gaps(x)[rows, action]
        expected = values.mean(axis=1)
        reward = (self.target.v_star(x) - gap) - self.gamma * expected
        return candidates[rows, noise_index], reward, gap

    def sample_step(self, x, action, rng: np.random.Generator):
        """Sample transitions for a batch of states (see :meth:`transition`)."""
        return self.transition(x, action, rng.integers(self.n_noise, size=len(x)))

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and "state" in options:
            self._state = np.clip(np.asarray(options["state"], dtype=float), 0.0, 1.0)
        else:
            self._state = self.np_random.random(2)
        return self._state.copy(), {}

    def step(self, action):
        index = int(self.np_random.integers(self.n_noise))
        next_state, reward, gap = self.transition(self._state[None], [int(action)], [index])
        self._state = next_state[0]
        return self._state.copy(), float(reward[0]), False, False, {"gap": float(gap[0])}
