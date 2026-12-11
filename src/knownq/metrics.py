"""Diagnostics that require the optimal action-value function."""

from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = [
    "q_error_metrics",
    "regret_from_rollouts",
    "square_grid",
    "square_regret",
]


def q_error_metrics(q_hat: np.ndarray, q_star: np.ndarray) -> dict:
    """Compare an estimate with the optimal action-value function on a set of states.

    Both arrays have shape (N, A): one row per state, one column per action.
    Returns the mean squared error ``mse`` (L_Q), the mean signed error ``bias``
    (B_Q, positive means overestimation) and ``adv_mse`` (E_A), the mean square of
    the error once its mean over the actions of each state is removed.
    """
    error = np.asarray(q_hat, dtype=float) - np.asarray(q_star, dtype=float)
    centred = error - error.mean(axis=1, keepdims=True)
    return {"mse": float(np.mean(error**2)), "bias": float(np.mean(error)),
            "adv_mse": float(np.mean(centred**2))}


def square_grid(points_per_side: int = 21) -> np.ndarray:
    """Uniform grid on the unit square, shape (points_per_side**2, 2)."""
    axis = np.linspace(0.0, 1.0, points_per_side)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def horizon_for(gamma: float, tolerance: float = 1e-4) -> int:
    """Smallest T such that ``gamma**T <= tolerance``."""
    return int(np.ceil(np.log(tolerance) / np.log(gamma)))


def square_regret(env, policy: Callable[[np.ndarray], np.ndarray], starts: np.ndarray,
                  horizon: int | None = None, seed: int = 0) -> np.ndarray:
    """Monte Carlo estimate of ``V*(x) - V^pi(x)`` on a :class:`SquareKnownQEnv`.

    By the performance difference lemma the regret is the expected discounted
    sum of the action gaps met along a trajectory of ``pi``.  The gaps are
    known exactly, so no reward enters the estimate.  One trajectory is
    simulated from each start state and truncated after ``horizon`` steps.

    Parameters
    ----------
    env : SquareKnownQEnv
    policy : callable
        Maps a batch of states, shape (N, 2), to a batch of actions, shape (N,).
    starts : array of shape (N, 2)
    horizon : int, optional
        Defaults to the smallest T with ``gamma**T <= 1e-4``.
    seed : int
        Seed of the transition noise.  Reusing it gives common random numbers.

    Returns
    -------
    Array of shape (N,), one estimate per start state.
    """
    rng = np.random.default_rng(seed)
    horizon = horizon_for(env.gamma) if horizon is None else horizon
    x = np.array(starts, dtype=float)
    total = np.zeros(len(x))
    discount = 1.0
    for _ in range(horizon):
        action = np.asarray(policy(x), dtype=int)
        x, _, gap = env.sample_step(x, action, rng)
        total += discount * gap
        discount *= env.gamma
    return total


def regret_from_rollouts(make_env: Callable[[], object], policy: Callable, n_episodes: int,
                         gamma: float, horizon: int | None = None, seed: int = 0) -> np.ndarray:
    """Regret of a policy on any environment that reports ``info["gap"]``.

    One episode is run from each of ``n_episodes`` initial states, drawn by
    the environment from seeds ``seed, seed + 1, ...``.  Episodes stop at
    termination or after ``horizon`` steps.  ``policy`` receives the
    observation and the environment and returns an action.

    Returns
    -------
    Array of shape (n_episodes,) with the discounted sum of action gaps.
    """
    horizon = horizon_for(gamma) if horizon is None else horizon
    totals = np.zeros(n_episodes)
    env = make_env()
    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        discount = 1.0
        for _ in range(horizon):
            obs, _, terminated, _, info = env.step(policy(obs, env))
            totals[episode] += discount * info["gap"]
            discount *= gamma
            if terminated:
                break
    env.close()
    return totals
