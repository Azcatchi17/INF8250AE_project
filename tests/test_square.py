import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from knownq import SquareKnownQEnv, direction_vectors, square_grid, square_regret


def manual_bellman_backup(env, x):
    """(T* Q*)(x, .) computed by explicit enumeration of the noise values."""
    backup = np.zeros((len(x), env.n_actions))
    for a, u in enumerate(env.action_vectors):
        for xi in env.noise_vectors:
            x_next = np.clip(x + env.step_size * u + xi, 0.0, 1.0)
            backup[:, a] += env.q_star(x_next).max(axis=1) / env.n_noise
    return env.reward_function(x) + env.gamma * backup


@pytest.mark.parametrize("target", ["unimodal", "multimodal"])
@pytest.mark.parametrize("n_actions,copies", [(2, 1), (4, 1), (8, 1), (4, 2)])
@pytest.mark.parametrize("noise", [0.0, 0.05, 0.1])
def test_prescribed_q_is_a_fixed_point_of_the_bellman_optimality_operator(
        target, n_actions, copies, noise):
    env = SquareKnownQEnv(n_actions=n_actions, copies=copies, target=target, noise=noise)
    x = np.random.default_rng(0).random((300, 2))
    assert np.max(np.abs(manual_bellman_backup(env, x) - env.q_star(x))) < 1e-12


def test_optimum_is_invariant_to_noise():
    x = square_grid(11)
    reference = SquareKnownQEnv(noise=0.0)
    for noise in [0.025, 0.1]:
        env = SquareKnownQEnv(noise=noise)
        assert np.array_equal(env.q_star(x), reference.q_star(x))
        assert not np.allclose(env.reward_function(x), reference.reward_function(x))


def test_return_of_the_optimal_policy_matches_q_star():
    env = SquareKnownQEnv(noise=0.05, target="multimodal")
    rng = np.random.default_rng(0)
    start, first_action, n = np.array([0.3, 0.6]), 2, 4000
    x = np.tile(start, (n, 1))
    action = np.full(n, first_action)
    returns, discount = np.zeros(n), 1.0
    for _ in range(300):
        x, reward, _ = env.sample_step(x, action, rng)
        returns += discount * reward
        discount *= env.gamma
        action = env.optimal_action(x)
    standard_error = returns.std(ddof=1) / np.sqrt(n)
    assert abs(returns.mean() - env.q_star(start)[first_action]) < 5 * standard_error + 1e-6


def test_deterministic_return_is_exact():
    env = SquareKnownQEnv(noise=0.0)
    rng = np.random.default_rng(0)
    x = rng.random((20, 2))
    action = rng.integers(env.n_actions, size=20)
    expected = env.q_star(x)[np.arange(20), action]
    returns, discount = np.zeros(20), 1.0
    for _ in range(600):
        x, reward, _ = env.sample_step(x, action, rng)
        returns += discount * reward
        discount *= env.gamma
        action = env.optimal_action(x)
    assert np.max(np.abs(returns - expected)) < 1e-9


def test_regret_estimator():
    env = SquareKnownQEnv(noise=0.05)
    starts = square_grid(9)
    assert np.all(square_regret(env, env.optimal_action, starts) == 0)
    rng = np.random.default_rng(0)
    uniform = square_regret(env, lambda x: rng.integers(env.n_actions, size=len(x)), starts)
    myopic = square_regret(env, env.myopic_action, starts)
    assert uniform.mean() > 0 and myopic.mean() > 0


def test_regret_estimator_agrees_with_return_difference():
    env = SquareKnownQEnv(noise=0.0, target="multimodal")
    starts = square_grid(7)
    policy = lambda x: np.full(len(x), 1)  # always move north
    regret = square_regret(env, policy, starts, horizon=600)
    rng = np.random.default_rng(0)
    x, returns, discount = starts.copy(), np.zeros(len(starts)), 1.0
    for _ in range(600):
        x, reward, _ = env.sample_step(x, policy(x), rng)
        returns += discount * reward
        discount *= env.gamma
    assert np.max(np.abs(regret - (env.v_star(starts) - returns))) < 1e-9


def test_duplicated_actions_do_not_change_the_dynamics():
    single, double = SquareKnownQEnv(n_actions=4), SquareKnownQEnv(n_actions=4, copies=2)
    x = np.random.default_rng(0).random((50, 2))
    assert double.n_actions == 8
    assert np.array_equal(double.action_vectors, np.tile(direction_vectors(4), (2, 1)))
    assert np.array_equal(double.reward_function(x)[:, :4], single.reward_function(x))
    assert np.array_equal(double.reward_function(x)[:, 4:], single.reward_function(x))


def test_gymnasium_api_and_seeding():
    check_env(SquareKnownQEnv(), skip_render_check=True)
    trajectories = []
    for _ in range(2):
        env = gym.make("knownq/Square-v0", n_actions=8, noise=0.1)
        obs, _ = env.reset(seed=5)
        trajectory = [obs]
        for t in range(150):
            obs, reward, terminated, truncated, info = env.step(t % 8)
            trajectory += [obs, reward]
            assert not terminated and info["gap"] >= 0
            if truncated:
                assert t == 99
                break
        trajectories.append(np.concatenate([np.atleast_1d(v) for v in trajectory]))
    assert np.array_equal(trajectories[0], trajectories[1])


def test_step_matches_the_model():
    env = SquareKnownQEnv(noise=0.05)
    obs, _ = env.reset(seed=1)
    for t in range(50):
        action = t % 4
        expected_reward = env.reward_function(obs)[action]
        candidates = env.successors(obs, action)
        obs, reward, *_ = env.step(action)
        assert abs(reward - expected_reward) < 1e-12
        assert np.min(np.abs(candidates - obs).sum(axis=1)) == 0
