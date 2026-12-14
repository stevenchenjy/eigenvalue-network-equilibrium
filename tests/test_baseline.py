import numpy as np
import pytest

from network_models.convergence import l1_distance, simulate
from network_models.eigen_analysis import spectral_summary, stationary_distribution
from network_models.matrices import four_room


def test_paper_two_room_background_example():
    # In the two-room example, each move halves the L1 distance.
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
    # Starting in Room 1 gives the first row of P after one move.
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


# Each row gives c, the eigenvalue magnitude and the expected time from Table 1.
@pytest.mark.parametrize("c,magnitude,steps", [
    (0.40, 0.20, 5), (0.30, 0.40, 8), (0.20, 0.60, 14), (0.10, 0.80, 31),
    (0.05, 0.90, 66), (0.02, 0.96, 170), (0.01, 0.98, 342),
])
def test_paper_table_one(c, magnitude, steps):
    matrix = four_room(c)
    start = [1, 0, 0, 0]
    result = simulate(matrix, start)
    assert spectral_summary(matrix).slem == pytest.approx(magnitude)
    assert result.convergence_time == steps
    # The previous step must still be at or above the cutoff.
    assert result.distances[-2] >= 0.001 > result.distances[-1]



@pytest.mark.parametrize("c", [0.40, 0.30, 0.20, 0.10, 0.05, 0.02, 0.01, 0.90])
def test_difference_pattern_and_l1_scaling_after_first_move(c):
    matrix = four_room(c)
    # At c = 0.10, the first move gives p(1) - pi = 0.20 times this pattern.
    pattern = np.array([1., 1., -1., -1.])
    eigenvalue = 1 - 2 * c
    # Check the eigenvector equation vP = (1 - 2c)v.
    np.testing.assert_allclose(pattern @ matrix, eigenvalue * pattern, atol=1e-14)
    result = simulate(matrix, [1, 0, 0, 0], max_steps=4)
    differences = result.distributions - np.full(4, 0.25)
    # The two rooms in each group first have equal probabilities at step 1.
    assert not np.allclose(differences[0], differences[0, 0] * pattern)
    np.testing.assert_allclose(differences[1:], differences[1:, :1] * pattern, atol=1e-14)
    np.testing.assert_allclose(differences[2:], eigenvalue * differences[1:-1], atol=1e-14)
    assert result.distances[0] == pytest.approx(1.5)
    assert result.distances[1] == pytest.approx(abs(eigenvalue))
    # L1 uses absolute differences, so the distance scales by |1 - 2c|.
    np.testing.assert_allclose(result.distances[2:], abs(eigenvalue) * result.distances[1:-1], atol=1e-14)
