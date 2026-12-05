import math

import numpy as np

from ..errors import NetlistError, SolverError
from ..results import TableResult
from .ac import ac_matrix
from .op import solve_operating_point
from .smallsignal import input_source, output_vector

# s values to move the problem when the matrix at s = 0 is singular
SHIFTS = (0.0, 1.0, -3.7, 1000.0)
SMALL = 1e-10


def pencil(circuit, line):
    for element in circuit.elements:
        if not element.lumped:
            raise NetlistError(f".pz can not use '{element.name}', a transmission line has a delay", line)
    # ac matrix is G + jw C, so two frequencies give G and C
    g = ac_matrix(circuit, 0.0).matrix
    c = (ac_matrix(circuit, 1.0).matrix - g).imag
    return g.real, c


def roots(g, c):
    # finite s where g + s c is singular
    for shift in SHIFTS:
        try:
            product = np.linalg.solve(g + shift * c, c)
        except np.linalg.LinAlgError:
            continue
        eigen = np.linalg.eigvals(product)
        if not eigen.size:
            return []
        limit = SMALL * max(float(np.max(np.abs(eigen))), 1e-300)
        found = [shift - 1.0 / lam for lam in eigen if abs(lam) > limit]
        scale = max((abs(s) for s in found), default=0.0)
        return sorted((clean(s, scale) for s in found), key=lambda s: (abs(s), s.imag))
    raise SolverError("pole-zero matrix is singular for every shift")


def clean(s, scale):
    # round off noise around zero
    real = 0.0 if abs(s.real) < SMALL * max(abs(s), scale) else s.real
    imag = 0.0 if abs(s.imag) < SMALL * max(abs(s), scale) else s.imag
    return complex(real, imag)


def zero_pencil(g, c, excite, output):
    # zeros: the input is a free unknown and the output is held at zero
    size = len(output)
    g_zero = np.zeros((size + 1, size + 1))
    g_zero[:size, :size] = g
    g_zero[:size, size] = -excite
    g_zero[size, :size] = output
    c_zero = np.zeros_like(g_zero)
    c_zero[:size, :size] = c
    return g_zero, c_zero


def run_pz(circuit, analysis, options):
    source = input_source(circuit, analysis.source, analysis.line)
    output = output_vector(circuit, analysis.output, analysis.line)
    solve_operating_point(circuit, options)
    g, c = pencil(circuit, analysis.line)
    excite = np.zeros(circuit.layout.size)
    source.excite(excite)
    rows = [["pole", s.real, s.imag, abs(s) / (2 * math.pi)] for s in roots(g, c)]
    rows += [["zero", s.real, s.imag, abs(s) / (2 * math.pi)] for s in roots(*zero_pencil(g, c, excite, output))]
    notes = ["real and imag are in rad/s, frequency is |s| / 2 pi in Hz"]
    label = f"{analysis.output} from {analysis.source}"
    return [TableResult("pz", ["type", "real", "imag", "frequency"], rows, notes, label)]
