import numpy as np
import pytest

from ohmlab.errors import SolverError
from ohmlab.linsolve import solve, suspect_unknown


def test_solve():
    x = solve(np.array([[2.0, 0.0], [0.0, 4.0]]), np.array([2.0, 2.0]))
    assert np.allclose(x, [1.0, 0.5])


def test_empty_row_is_named():
    matrix = np.array([[1.0, 0.0], [0.0, 0.0]])
    with pytest.raises(SolverError, match="check v\\(b\\)"):
        solve(matrix, np.zeros(2), ["v(a)", "v(b)"])


def test_singular_without_empty_row():
    matrix = np.array([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(SolverError, match="matrix is singular"):
        solve(matrix, np.array([1.0, 2.0]), ["v(a)", "v(b)"])
    assert suspect_unknown(matrix) in (0, 1)


def test_empty_column():
    matrix = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert suspect_unknown(matrix) == 1


def test_unknown_without_names():
    with pytest.raises(SolverError, match="check unknown 0"):
        solve(np.zeros((1, 1)), np.zeros(1))


def test_complex_system():
    x = solve(np.array([[1j]]), np.array([1.0 + 0j]))
    assert x[0] == pytest.approx(-1j)
