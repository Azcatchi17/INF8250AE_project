"""Prescribed optimal action-value functions.

A target fixes the optimal action-value function of an environment before its
reward exists.  All targets in this module have the form

    Q*(x, a) = V*(x) - c * g(x, a),      g(x, a) >= 0,   min_a g(x, a) = 0,

so that V*(x) = max_a Q*(x, a) holds exactly, an optimal action is any
minimiser of g(x, .), and c * g(x, a) is the action gap of action a at x.
Changing the gap scale c therefore changes the gaps but neither V* nor the
optimal policy.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

__all__ = [
    "GaussianMixture",
    "Target",
    "ascent_target",
    "direction_vectors",
    "make_field",
]


def direction_vectors(n: int, copies: int = 1) -> np.ndarray:
    """Unit vectors at angles ``2*pi*k/n`` for ``k = 0, ..., n-1``.

    With ``copies > 1`` the whole set is repeated, which yields duplicated
    actions: action ``i`` and action ``i + n`` then have identical effects.
    """
    if n < 1 or copies < 1:
        raise ValueError("n and copies must be positive")
    angles = 2.0 * np.pi * np.arange(n) / n
    vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    vectors[np.abs(vectors) < 1e-12] = 0.0
    return np.tile(vectors, (copies, 1))


class GaussianMixture:
    """Smooth scalar field ``V(x) = sum_k h_k exp(-0.5 * ||(x - m_k) / s_k||^2)``.

    Parameters
    ----------
    centers : array of shape (K, d)
    widths : array of shape (K,) or (K, d)
        Standard deviation of each bump, per dimension if two-dimensional.
    heights : array of shape (K,)
    """

    def __init__(self, centers, widths, heights):
        self.centers = np.atleast_2d(np.asarray(centers, dtype=float))
        n_bumps, dim = self.centers.shape
        widths = np.asarray(widths, dtype=float)
        if widths.ndim == 1:
            widths = np.repeat(widths[:, None], dim, axis=1)
        self.widths = widths
        self.heights = np.asarray(heights, dtype=float).reshape(n_bumps)
        if self.widths.shape != (n_bumps, dim):
            raise ValueError("widths must have shape (K,) or (K, d)")

    def _terms(self, x):
        z = (np.asarray(x, dtype=float)[..., None, :] - self.centers) / self.widths
        return z, self.heights * np.exp(-0.5 * np.sum(z * z, axis=-1))

    def value(self, x) -> np.ndarray:
        """Field values, shape ``x.shape[:-1]``."""
        return self._terms(x)[1].sum(axis=-1)

    def grad(self, x) -> np.ndarray:
        """Gradient of the field, same shape as ``x``."""
        z, bumps = self._terms(x)
        return -np.sum(bumps[..., None] * z / self.widths, axis=-2)

    def rescaled(self, extent: Sequence[float]) -> "GaussianMixture":
        """The same field stretched from the unit square to ``[0, e_1] x [0, e_2]``."""
        extent = np.asarray(extent, dtype=float)
        return GaussianMixture(self.centers * extent, self.widths * extent, self.heights)


def make_field(kind: str) -> GaussianMixture:
    """Built-in value landscapes on the unit square, with maximum close to 1.

    ``"unimodal"`` is a single wide bump.  ``"multimodal"`` is a mixture of
    three narrower bumps of different heights, which has three local maxima.
    """
    if kind == "unimodal":
        return GaussianMixture(centers=[[0.7, 0.7]], widths=[0.35], heights=[1.0])
    if kind == "multimodal":
        return GaussianMixture(
            centers=[[0.75, 0.30], [0.25, 0.35], [0.45, 0.80]],
            widths=[0.20, 0.18, 0.18],
            heights=[1.0, 0.6, 0.8],
        )
    raise ValueError(f"unknown field {kind!r}; expected 'unimodal' or 'multimodal'")


class Target:
    """Optimal action-value function ``Q* = V* - c * g`` with a linear advantage.

    Each action ``a`` has an embedding ``u_a`` and each state a preference
    vector ``mu(x)``.  The unit gap is

        g(x, a) = max_b <u_b, mu(x)> - <u_a, mu(x)>,

    so the optimal action is the one whose embedding is best aligned with the
    preference vector.  Ties are broken in favour of the lowest action index.

    Parameters
    ----------
    value_fn : callable, ``(..., d) -> (...)``
        The optimal state-value function V*.
    pref_fn : callable, ``(..., d) -> (..., k)``
        The preference field mu.
    action_vectors : array of shape (n_actions, k)
        The action embeddings u_a.
    gap_scale : float
        The gap scale c >= 0.
    """

    def __init__(
        self,
        value_fn: Callable[[np.ndarray], np.ndarray],
        pref_fn: Callable[[np.ndarray], np.ndarray],
        action_vectors,
        gap_scale: float,
    ):
        if gap_scale < 0:
            raise ValueError("gap_scale must be non-negative")
        self.value_fn = value_fn
        self.pref_fn = pref_fn
        self.action_vectors = np.atleast_2d(np.asarray(action_vectors, dtype=float))
        self.gap_scale = float(gap_scale)

    @property
    def n_actions(self) -> int:
        return self.action_vectors.shape[0]

    def v_star(self, x) -> np.ndarray:
        """Optimal state values, shape ``x.shape[:-1]``."""
        return np.asarray(self.value_fn(np.asarray(x, dtype=float)), dtype=float)

    def unit_gaps(self, x) -> np.ndarray:
        """Unit gaps g(x, .), shape ``x.shape[:-1] + (n_actions,)``."""
        scores = np.asarray(self.pref_fn(np.asarray(x, dtype=float))) @ self.action_vectors.T
        return scores.max(axis=-1, keepdims=True) - scores

    def gaps(self, x) -> np.ndarray:
        """Action gaps ``V*(x) - Q*(x, .)``."""
        return self.gap_scale * self.unit_gaps(x)

    def q_star(self, x) -> np.ndarray:
        """Optimal action values, shape ``x.shape[:-1] + (n_actions,)``."""
        return self.v_star(x)[..., None] - self.gaps(x)

    def optimal_action(self, x) -> np.ndarray:
        """An optimal action at each state (lowest index among the optimal ones)."""
        return np.argmin(self.unit_gaps(x), axis=-1)

    def with_gap_scale(self, gap_scale: float) -> "Target":
        """The same target with another gap scale (same V*, same optimal policy)."""
        return Target(self.value_fn, self.pref_fn, self.action_vectors, gap_scale)


def ascent_target(field, action_vectors, gap_scale: float, components=None) -> Target:
    """Target whose optimal policy ascends a smooth value landscape.

    ``V* = field.value`` and the preference field is its gradient, so the
    optimal action is the one best aligned with the direction of steepest
    ascent of V*.  ``components`` restricts the gradient to some coordinates,
    which is useful when actions only influence part of the state.
    """
    if components is None:
        pref_fn = field.grad
    else:
        index = np.asarray(components, dtype=int)

        def pref_fn(x):
            return field.grad(x)[..., index]

    return Target(field.value, pref_fn, action_vectors, gap_scale)
