"""Gymnasium environments with a known optimal action-value function.

Given transition dynamics ``P``, a discount factor ``gamma`` and any bounded
function ``Q``, the reward ``r_P = Q - gamma * P max_a Q`` makes ``Q`` the
optimal action-value function of the MDP ``(P, r_P, gamma)``.  The
environments of this package are built this way, so value error,
overestimation and regret of a learning agent can be measured exactly.
"""

from gymnasium.envs.registration import register, registry

from .metrics import q_error_metrics, regret_from_rollouts, square_grid, square_regret
from .square import SquareKnownQEnv
from .tabular import (
    GridKnownQEnv,
    TabularKnownQEnv,
    grid_transition_kernel,
    value_iteration,
)
from .targets import GaussianMixture, Target, ascent_target, direction_vectors, make_field
from .wrappers import KnownQWrapper, MountainCarEnergy, make_mountain_car

__version__ = "0.1.0"

__all__ = [
    "GaussianMixture",
    "GridKnownQEnv",
    "KnownQWrapper",
    "MountainCarEnergy",
    "SquareKnownQEnv",
    "TabularKnownQEnv",
    "Target",
    "ascent_target",
    "direction_vectors",
    "grid_transition_kernel",
    "make_field",
    "make_mountain_car",
    "q_error_metrics",
    "regret_from_rollouts",
    "square_grid",
    "square_regret",
    "value_iteration",
]

_ENVIRONMENTS = {
    "knownq/Grid-v0": dict(entry_point="knownq.tabular:GridKnownQEnv", max_episode_steps=100),
    "knownq/Square-v0": dict(entry_point="knownq.square:SquareKnownQEnv", max_episode_steps=100),
    "knownq/MountainCar-v0": dict(entry_point="knownq.wrappers:make_mountain_car"),
}

for _env_id, _spec in _ENVIRONMENTS.items():
    if _env_id not in registry:
        register(id=_env_id, **_spec)
