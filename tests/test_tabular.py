import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import knownq
from knownq import GridKnownQEnv, TabularKnownQEnv, grid_transition_kernel, value_iteration


def test_grid_kernel_is_stochastic_and_deterministic_without_slip():
    for slip in [0.0, 0.1, 0.3]:
        P = grid_transition_kernel(5, 10, slip)
        assert P.shape == (50, 4, 50)
        assert np.allclose(P.sum(axis=2), 1.0)
    assert set(np.unique(grid_transition_kernel(5, 10, 0.0))) == {0.0, 1.0}


@pytest.mark.parametrize("target", ["unimodal", "multimodal"])
@pytest.mark.parametrize("slip", [0.0, 0.1, 0.3])
def test_value_iteration_recovers_the_prescribed_q(target, slip):
    env = GridKnownQEnv(slip=slip, target=target)
    q = value_iteration(env.P, env.reward, env.gamma)
    assert np.max(np.abs(q - env.q_star)) < 1e-10


def test_optimum_is_invariant_to_noise():
    reference = GridKnownQEnv(slip=0.0)
    for slip in [0.1, 0.2, 0.3]:
        env = GridKnownQEnv(slip=slip)
        assert np.array_equal(env.q_star, reference.q_star)
        assert not np.allclose(env.reward, reference.reward)


def test_gap_ratio_keeps_values_and_policy():
    reference = GridKnownQEnv(gap_ratio=0.5)
    for ratio in [0.125, 1.0, 2.0]:
        env = GridKnownQEnv(gap_ratio=ratio)
        assert np.array_equal(env.v_star, reference.v_star)
        assert np.array_equal(env.optimal_policy, reference.optimal_policy)
        assert np.allclose(env.gaps, reference.gaps * ratio / 0.5)


def test_regret_equals_value_difference():
    env = GridKnownQEnv(slip=0.2, target="multimodal")
    rng = np.random.default_rng(0)
    for _ in range(5):
        policy = rng.integers(env.n_actions, size=env.n_states)
        assert np.allclose(env.regret_per_state(policy), env.v_star - env.policy_value(policy),
                           atol=1e-10)
    stochastic = rng.dirichlet(np.ones(env.n_actions), size=env.n_states)
    assert np.allclose(env.regret_per_state(stochastic), env.v_star - env.policy_value(stochastic),
                       atol=1e-10)
    assert np.allclose(env.regret_per_state(env.optimal_policy), 0.0, atol=1e-12)
    assert env.regret(policy) > 0


def test_arbitrary_kernel_and_target():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(7), size=(7, 3))
    q_star = rng.normal(size=(7, 3))
    env = TabularKnownQEnv(P, q_star, gamma=0.9)
    assert np.max(np.abs(value_iteration(env.P, env.reward, 0.9) - q_star)) < 1e-10


def test_sampled_transitions_follow_the_kernel():
    env = GridKnownQEnv(slip=0.3)
    env.reset(seed=0)
    counts = np.zeros(env.n_states)
    for _ in range(20_000):
        env.reset(options={"state": 23})
        counts[env.step(1)[0]] += 1
    assert np.max(np.abs(counts / counts.sum() - env.P[23, 1])) < 0.02


def test_gymnasium_api_and_seeding():
    check_env(GridKnownQEnv(), skip_render_check=True)
    assert knownq.__version__
    trajectories = []
    for _ in range(2):
        env = gym.make("knownq/Grid-v0", slip=0.2)
        obs, _ = env.reset(seed=3)
        trajectory = [obs]
        for t in range(150):
            obs, reward, terminated, truncated, info = env.step(t % 4)
            trajectory += [obs, reward]
            assert not terminated and info["gap"] >= 0
            if truncated:
                assert t == 99
                break
        trajectories.append(trajectory)
    assert trajectories[0] == trajectories[1]
