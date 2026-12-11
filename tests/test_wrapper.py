import gymnasium as gym
import numpy as np
import pytest

from knownq import MountainCarEnergy, make_mountain_car, regret_from_rollouts


def run(env, policy, first_action, seed, horizon):
    """Discounted reward and discounted gaps (after the first step) along one trajectory."""
    obs, _ = env.reset(seed=seed)
    q0 = env.q_star(obs)[first_action]
    action, ret, later_gaps, discount = first_action, 0.0, 0.0, 1.0
    for t in range(horizon):
        obs, reward, terminated, truncated, info = env.step(action)
        ret += discount * reward
        if t > 0:
            later_gaps += discount * info["gap"]
        discount *= env.gamma
        if terminated:
            return q0, ret, later_gaps, 0.0, True
        action = policy(obs, env)
    return q0, ret, later_gaps, discount * env.v_star(obs), False


@pytest.mark.parametrize("rest", [False, True])
def test_energy_field_gradient_and_range(rest):
    field = MountainCarEnergy(rest=rest)
    z = np.random.default_rng(0).random((200, 2))
    step = 1e-6
    numeric = np.stack(
        [(field.value(z + step * e) - field.value(z - step * e)) / (2 * step) for e in np.eye(2)],
        axis=1,
    )
    assert np.allclose(field.grad(z), numeric, atol=1e-6)
    assert field.value(z).min() >= 0 and field.value(z).max() <= 1


def test_energy_target_prescribes_energy_pumping_and_reaches_the_goal():
    env = make_mountain_car(target="energy", max_episode_steps=1000)
    obs, _ = env.reset(seed=0)
    terminated, steps = False, 0
    while not terminated and steps < 1000:
        obs, _, terminated, _, info = env.step(int(env.optimal_action(obs)))
        steps += 1
        assert info["gap"] == 0
        if obs[1] != 0:
            assert int(env.optimal_action(obs)) == (2 if obs[1] > 0 else 0)
    assert terminated and steps < 200


def test_rest_target_prescribes_braking_and_myopic_policy_leaves_the_valley():
    env = make_mountain_car(target="rest", gap_ratio=0.5, max_episode_steps=1000)
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        obs, _, terminated, _, info = env.step(int(env.optimal_action(obs)))
        assert not terminated and info["gap"] == 0
        if obs[1] != 0:
            assert int(env.optimal_action(obs)) == (0 if obs[1] > 0 else 2)
    assert abs(obs[1]) < 2e-3
    obs, _ = env.reset(seed=0)
    terminated, steps = False, 0
    while not terminated and steps < 1000:
        obs, _, terminated, _, _ = env.step(int(np.argmax(env.action_rewards())))
        steps += 1
    assert terminated and steps < 200


@pytest.mark.parametrize("target", ["rest", "energy", "unimodal"])
def test_optimal_policy_return_equals_q_star(target):
    env = make_mountain_car(target=target, max_episode_steps=5000)
    for seed in range(3):
        for first_action in range(3):
            q0, ret, later_gaps, tail, _ = run(
                env, lambda obs, e: int(e.optimal_action(obs)), first_action, seed, 2500)
            assert later_gaps == 0
            assert abs(ret + tail - q0) < 1e-9


@pytest.mark.parametrize("target", ["rest", "energy"])
def test_telescoping_identity_through_termination(target):
    """For any policy,  return = Q*(x0, a0) - discounted later gaps - discounted tail value."""
    env = make_mountain_car(target=target, max_episode_steps=5000)
    energy_pumping = lambda obs, e: 2 if obs[1] >= 0 else 0
    terminated_once = False
    for seed in range(3):
        q0, ret, later_gaps, tail, terminated = run(env, energy_pumping, 1, seed, 2500)
        terminated_once |= terminated
        assert abs(ret - (q0 - later_gaps - tail)) < 1e-9
    assert terminated_once


def test_action_rewards_match_the_simulator():
    env = make_mountain_car()
    obs, _ = env.reset(seed=0)
    for t in range(30):
        predicted = env.action_rewards()
        action = t % 3
        obs, reward, *_ = env.step(action)
        assert abs(predicted[action] - reward) < 1e-12


def test_registered_environment_and_regret_helper():
    env = gym.make("knownq/MountainCar-v0", gap_ratio=2.0)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(0)
    assert "gap" in info
    optimal = regret_from_rollouts(lambda: make_mountain_car(max_episode_steps=2000),
                                   lambda obs, e: int(e.optimal_action(obs)), 3, 0.99)
    uniform = regret_from_rollouts(lambda: make_mountain_car(max_episode_steps=2000),
                                   lambda obs, e: int(e.action_space.sample()), 3, 0.99)
    assert np.all(optimal == 0) and np.all(uniform > 0)
