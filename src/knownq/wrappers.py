"""Give an existing deterministic simulator a prescribed optimal action-value function."""

from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .targets import Target, ascent_target, make_field

__all__ = ["KnownQWrapper", "MountainCarEnergy", "make_mountain_car"]


class KnownQWrapper(gym.Wrapper):
    """Replace the reward of a deterministic simulator so that ``target`` is its Q*.

    On a transition ``(x, a, x')`` the wrapper emits

        r(x, a) = Q*(x, a) - gamma * max_a' Q*(x', a'),

    with the convention ``Q*(x', .) = 0`` when ``x'`` is terminal.  If the
    wrapped dynamics are deterministic, the target then satisfies the Bellman
    optimality equation of the wrapped environment, so it is its optimal
    action-value function.  The dynamics, the termination rule and the initial
    state distribution of the simulator are left untouched.

    Parameters
    ----------
    env : gymnasium.Env
        A simulator with deterministic transitions and a ``Discrete`` action
        space.  The observation must determine the state.
    target : Target
        The prescribed optimal action-value function on non-terminal states.
    gamma : float
        Discount factor in [0, 1).
    obs_transform : callable, optional
        Map from observations to the coordinates in which ``target`` is defined.
    """

    def __init__(self, env: gym.Env, target: Target, gamma: float, obs_transform=None):
        super().__init__(env)
        if not isinstance(env.action_space, spaces.Discrete):
            raise TypeError("KnownQWrapper requires a Discrete action space")
        if env.action_space.n != target.n_actions:
            raise ValueError("target and environment disagree on the number of actions")
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must lie in [0, 1)")
        self.target = target
        self.gamma = float(gamma)
        self._transform = obs_transform if obs_transform is not None else (
            lambda obs: np.asarray(obs, dtype=float))
        self._q = np.zeros(target.n_actions)

    # ------------------------------------------------------------------ known optimum
    def q_star(self, obs) -> np.ndarray:
        """Optimal action values at non-terminal observations."""
        return self.target.q_star(self._transform(obs))

    def v_star(self, obs) -> np.ndarray:
        return self.target.v_star(self._transform(obs))

    def gaps(self, obs) -> np.ndarray:
        return self.target.gaps(self._transform(obs))

    def optimal_action(self, obs) -> np.ndarray:
        return self.target.optimal_action(self._transform(obs))

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._q = self.q_star(obs)
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        q_next = self.q_star(obs)
        v_next = 0.0 if terminated else float(q_next.max())
        reward = float(self._q[action]) - self.gamma * v_next
        info = dict(info)
        info["gap"] = float(self._q.max() - self._q[action])
        self._q = q_next
        return obs, reward, terminated, truncated, info

    def action_rewards(self) -> np.ndarray:
        """Reward of every action at the current state.

        Each action is simulated on a copy of the wrapped simulator, which is
        left unchanged.  This gives access to the myopic policy.
        """
        rewards = np.empty(self.target.n_actions)
        for action in range(self.target.n_actions):
            simulator = copy.deepcopy(self.env)
            obs, _, terminated, _, _ = simulator.step(action)
            v_next = 0.0 if terminated else float(self.q_star(obs).max())
            rewards[action] = self._q[action] - self.gamma * v_next
        return rewards


MOUNTAIN_CAR_LOW = np.array([-1.2, -0.07])
MOUNTAIN_CAR_HIGH = np.array([0.6, 0.07])
MOUNTAIN_CAR_FORCE = 0.001
MOUNTAIN_CAR_GRAVITY = 0.0025


def mountain_car_normalise(obs) -> np.ndarray:
    """Map MountainCar observations (position, velocity) to the unit square."""
    return (np.asarray(obs, dtype=float) - MOUNTAIN_CAR_LOW) / (MOUNTAIN_CAR_HIGH - MOUNTAIN_CAR_LOW)


class MountainCarEnergy:
    """Mechanical energy of the car, rescaled to [0, 1], as a function of the normalised state.

    The simulator updates the velocity by ``force * (a - 1) - gravity * cos(3 * position)``,
    so without a push the quantity ``E = velocity**2 / 2 + (gravity / 3) * sin(3 * position)``
    is conserved up to discretisation.  With ``rest=False`` the field is the rescaled energy:
    its derivative with respect to the velocity has the sign of the velocity, so ascending it
    means pushing in the direction of motion (energy pumping).  With ``rest=True`` the field
    is one minus the rescaled energy: ascending it means pushing against the motion, which
    brings the car to rest at the bottom of the valley.
    """

    def __init__(self, rest: bool = False):
        self.rest = rest
        self._span = MOUNTAIN_CAR_HIGH - MOUNTAIN_CAR_LOW
        self._e_min = -MOUNTAIN_CAR_GRAVITY / 3.0
        self._e_range = MOUNTAIN_CAR_HIGH[1] ** 2 / 2.0 + 2.0 * MOUNTAIN_CAR_GRAVITY / 3.0

    def _state(self, z):
        state = MOUNTAIN_CAR_LOW + np.asarray(z, dtype=float) * self._span
        return state[..., 0], state[..., 1]

    def value(self, z) -> np.ndarray:
        position, velocity = self._state(z)
        energy = velocity**2 / 2.0 + MOUNTAIN_CAR_GRAVITY / 3.0 * np.sin(3.0 * position)
        rescaled = (energy - self._e_min) / self._e_range
        return 1.0 - rescaled if self.rest else rescaled

    def grad(self, z) -> np.ndarray:
        position, velocity = self._state(z)
        d_position = MOUNTAIN_CAR_GRAVITY * np.cos(3.0 * position) * self._span[0]
        d_velocity = velocity * self._span[1]
        gradient = np.stack([d_position, d_velocity], axis=-1) / self._e_range
        return -gradient if self.rest else gradient


def make_mountain_car(target="rest", gap_ratio: float = 0.5, gamma: float = 0.99,
                      max_episode_steps: int = 200) -> KnownQWrapper:
    """``MountainCar-v0`` with a prescribed optimal action-value function.

    The target is defined on the state rescaled to the unit square.  The three
    actions (push left, no push, push right) are embedded as -1, 0, +1 and the
    preference field is the derivative of V* with respect to the velocity, the
    only coordinate that an action changes directly.

    Parameters
    ----------
    target : {"rest", "energy", "unimodal", "multimodal"}, field or Target
        ``"rest"`` (default) sets V* to one minus the rescaled mechanical energy
        of the car: the optimal policy pushes against the motion and brings the
        car to rest.  ``"energy"`` sets V* to the rescaled energy: the optimal
        policy pushes in the direction of motion and reaches the goal.  See
        :class:`MountainCarEnergy`.  A field is any object with ``value`` and
        ``grad`` methods on the unit square.
    gap_ratio : float
        Gap scale in units of ``gamma * delta``, where ``delta`` is the change
        of normalised velocity produced by one push.  Ignored if ``target`` is
        a :class:`Target`.
    gamma : float
        Discount factor.
    max_episode_steps : int
        Time limit of the wrapped simulator (truncation, not termination).
    """
    env = gym.make("MountainCar-v0", max_episode_steps=max_episode_steps)
    if not isinstance(target, Target):
        if target in ("rest", "energy"):
            field = MountainCarEnergy(rest=(target == "rest"))
        else:
            field = make_field(target) if isinstance(target, str) else target
        delta = MOUNTAIN_CAR_FORCE / (MOUNTAIN_CAR_HIGH[1] - MOUNTAIN_CAR_LOW[1])
        target = ascent_target(field, [[-1.0], [0.0], [1.0]],
                               gap_scale=gap_ratio * gamma * delta, components=[1])
    return KnownQWrapper(env, target, gamma, obs_transform=mountain_car_normalise)
