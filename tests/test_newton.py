import numpy as np
import pytest

from helpers import prepared
from ohmlab.errors import ConvergenceError
from ohmlab.mna import Context, MnaSystem
from ohmlab.newton import build_matrix, newton_solve, tolerance_vector, worst_unknown


def test_linear_circuit_takes_one_iteration():
    p = prepared("V1 a 0 10", "R1 a b 1k", "R2 b 0 1k", ".op")
    x = newton_solve(p.circuit, Context(p.options), p.circuit.first_guess())
    assert x[p.circuit.layout.node_index("b")] == pytest.approx(5.0)
    assert p.circuit.stats["newton iterations"] == 1


def test_diode_converges():
    p = prepared("I1 0 a 1m", "D1 a 0 dd", ".model dd d is=1e-14", ".op")
    x = newton_solve(p.circuit, Context(p.options), p.circuit.first_guess())
    assert x[0] == pytest.approx(0.0259 * np.log(1e-3 / 1e-14), rel=1e-2)
    assert p.circuit.stats["newton iterations"] > 3


def test_no_convergence_names_the_unknown():
    p = prepared("I1 0 a 1m", "D1 a 0 dd", ".model dd d is=1e-14", ".options maxiter=2", ".op")
    with pytest.raises(ConvergenceError, match="did not converge in 2 iterations, v\\(a\\) still changes"):
        newton_solve(p.circuit, Context(p.options), p.circuit.first_guess())


def test_build_matrix_adds_gmin_on_nodes_only():
    p = prepared("V1 a 0 1", "R1 a 0 1", ".op")
    system = MnaSystem(p.circuit.layout.size)
    build_matrix(p.circuit, system, Context(p.options, gmin_diag=0.5, x=np.zeros(2)))
    assert system.matrix[0, 0] == pytest.approx(1.5)
    assert system.matrix[1, 1] == 0


def test_tolerance_vector_and_worst_unknown():
    p = prepared("V1 a 0 1", "R1 a 0 1", ".op")
    tol = tolerance_vector(p.circuit.layout, p.options)
    assert list(tol) == [p.options.vntol, p.options.abstol]
    name, change = worst_unknown(p.circuit.layout, np.array([1e-7, 1e-9]), np.zeros(2), tol)
    assert name == "i(v1)" and change == pytest.approx(1e-9)
