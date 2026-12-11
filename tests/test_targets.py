import numpy as np
import pytest

from knownq import ascent_target, direction_vectors, make_field


@pytest.fixture(params=["unimodal", "multimodal"])
def field(request):
    return make_field(request.param)


def random_points(n=500, seed=0):
    return np.random.default_rng(seed).random((n, 2))


def test_gradient_matches_finite_differences(field):
    x = random_points(50)
    step = 1e-6
    numeric = np.stack(
        [(field.value(x + step * e) - field.value(x - step * e)) / (2 * step) for e in np.eye(2)],
        axis=1,
    )
    assert np.allclose(field.grad(x), numeric, atol=1e-7)


@pytest.mark.parametrize("n_actions", [2, 4, 8])
def test_value_is_max_of_q_and_gaps_are_valid(field, n_actions):
    target = ascent_target(field, direction_vectors(n_actions), gap_scale=0.03)
    x = random_points()
    gaps = target.gaps(x)
    assert gaps.shape == (len(x), n_actions)
    assert np.all(gaps >= 0)
    assert np.all(gaps.min(axis=1) == 0)
    assert np.array_equal(target.q_star(x).max(axis=1), target.v_star(x))
    rows = np.arange(len(x))
    assert np.all(gaps[rows, target.optimal_action(x)] == 0)


def test_gap_scale_changes_gaps_only(field):
    x = random_points()
    small = ascent_target(field, direction_vectors(4), gap_scale=0.01)
    large = small.with_gap_scale(0.08)
    assert np.array_equal(small.v_star(x), large.v_star(x))
    assert np.array_equal(small.optimal_action(x), large.optimal_action(x))
    assert np.allclose(large.gaps(x), 8 * small.gaps(x))


def test_duplicated_actions_are_tied(field):
    target = ascent_target(field, direction_vectors(4, copies=2), gap_scale=0.03)
    q = target.q_star(random_points())
    assert q.shape[1] == 8
    assert np.array_equal(q[:, :4], q[:, 4:])


def test_rescaled_field_is_a_change_of_coordinates(field):
    extent = np.array([1.0, 0.5])
    x = random_points(100)
    assert np.allclose(field.rescaled(extent).value(x * extent), field.value(x))
