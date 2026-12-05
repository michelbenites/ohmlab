import math

from ..linsolve import solve
from ..mna import MnaSystem
from ..results import Result
from .op import solve_operating_point


def ac_matrix(circuit, omega):
    system = MnaSystem(circuit.layout.size, dtype=complex)
    for element in circuit.elements:
        element.stamp_ac(system, omega)
    return system


def run_ac(circuit, analysis, options):
    # nonlinear parts keep the slope from the operating point
    solve_operating_point(circuit, options)
    frequencies = analysis.frequencies()
    names = circuit.layout.unknown_names
    solutions = []
    for freq in frequencies:
        system = ac_matrix(circuit, 2 * math.pi * freq)
        solutions.append(solve(system.matrix, system.rhs, names))
    return [Result("ac", circuit, frequencies, solutions)]
