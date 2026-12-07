import numpy as np
import pytest

from network_models.convergence import l1_distance, simulate
from network_models.eigen_analysis import spectral_summary, stationary_distribution
from network_models.four_room_reference import four_room_expected_steps
from network_models.matrices import four_room


def test_paper_two_room_background_example():
    matrix = np.array([[0.8, 0.2], [0.3, 0.7]])
    result = simulate(matrix, [1, 0], max_steps=2)
    np.testing.assert_allclose(result.distributions, [[1, 0], [0.8, 0.2], [0.7, 0.3]])
    np.testing.assert_allclose(result.stationary, [0.6, 0.4])
    np.testing.assert_allclose(result.distances, [0.8, 0.4, 0.2])
    assert spectral_summary(matrix).slem == pytest.approx(0.5)
    for first_room, distance in [(0.6100, 0.0200), (0.6010, 0.0020), (0.6004, 0.0008)]:
        assert l1_distance([first_room, 1 - first_room], result.stationary) == pytest.approx(distance)


def test_known_first_two_updates():
    matrix = four_room(.1)
    np.testing.assert_allclose(matrix[0], [.45,.45,.05,.05], atol=1e-15)
    first = np.array([1.,0,0,0]) @ matrix
    second = first @ matrix
    np.testing.assert_allclose(first, [.45,.45,.05,.05], atol=1e-15)
    np.testing.assert_allclose(second, [.41,.41,.09,.09], atol=1e-15)
    result = simulate(matrix,[1,0,0,0],epsilon=1e-10,max_steps=2)
    np.testing.assert_allclose(result.distributions, [[1,0,0,0],first,second],atol=1e-15)
    assert result.status == "iteration_limit" and result.convergence_time is None


def test_stationary_reference():
    matrix = four_room(.1)
    pi = stationary_distribution(matrix)
    np.testing.assert_allclose(pi, [.25]*4, atol=1e-12)
    np.testing.assert_allclose(pi @ matrix, pi, atol=1e-12)


@pytest.mark.parametrize("c,magnitude,steps", [
    (0.40, 0.20, 5), (0.30, 0.40, 8), (0.20, 0.60, 14), (0.10, 0.80, 31),
    (0.05, 0.90, 66), (0.02, 0.96, 170), (0.01, 0.98, 342),
])
def test_paper_table_one(c, magnitude, steps):
    matrix = four_room(c)
    start = [1, 0, 0, 0]
    result = simulate(matrix, start)
    assert spectral_summary(matrix).slem == pytest.approx(magnitude)
    assert four_room_expected_steps(c, start, 0.001, 100000) == steps
    assert result.convergence_time == steps
    assert result.distances[-2] >= 0.001 > result.distances[-1]


def test_four_room_formula_uses_a_strict_cutoff():
    # At c=0.25, the distances after steps 1 and 2 are exactly 0.5 and 0.25.
    p0 = [1, 0, 0, 0]
    assert four_room_expected_steps(0.25, p0, epsilon=0.5, max_steps=1) is None
    assert four_room_expected_steps(0.25, p0, epsilon=0.5, max_steps=2) == 2
