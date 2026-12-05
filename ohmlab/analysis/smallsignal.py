import math

import numpy as np

from ..elements.base import node_value
from ..errors import NetlistError
from ..linsolve import solve
from ..probes import check_probe, parse_probe
from ..results import TableResult
from .ac import ac_matrix
from .op import solve_operating_point


def output_vector(circuit, text, line):
    probe = parse_probe(text, line)
    check_probe(probe, circuit, line)
    layout = circuit.layout
    vector = np.zeros(layout.size)
    for node, sign in zip(probe.args, (1.0, -1.0)):
        index = layout.node_index(node)
        if index >= 0:
            vector[index] += sign
    return vector


def input_source(circuit, name, line):
    source = circuit.by_name.get(name)
    if source is None or source.kind not in ("v", "i"):
        raise NetlistError(f"input source '{name}' is not defined", line)
    return source


def linear_matrix(circuit, options):
    # the ac matrix at zero frequency is the jacobian at the operating point
    x = solve_operating_point(circuit, options)
    return x, ac_matrix(circuit, 0.0).matrix.real.copy()


def run_tf(circuit, analysis, options):
    source = input_source(circuit, analysis.source, analysis.line)
    output = output_vector(circuit, analysis.output, analysis.line)
    _, matrix = linear_matrix(circuit, options)
    names = circuit.layout.unknown_names
    rhs = np.zeros(circuit.layout.size)
    source.excite(rhs)
    x = solve(matrix, rhs, names)
    gain = float(output @ x)
    if source.kind == "v":
        current = x[source.branch]
        input_r = -1.0 / current if current != 0 else math.inf
    else:
        input_r = node_value(x, source.index[1]) - node_value(x, source.index[0])
    # 1 A into the output node, the input source is zero now
    output_r = float(output @ solve(matrix, output, names))
    rows = [
        [f"{analysis.output}/{analysis.source}", gain],
        [f"input resistance at {analysis.source}", input_r],
        [f"output resistance at {analysis.output}", output_r],
    ]
    return [TableResult("tf", ["quantity", "value"], rows)]


def run_sens(circuit, analysis, options):
    output = output_vector(circuit, analysis.output, analysis.line)
    x, matrix = linear_matrix(circuit, options)
    adjoint = solve(matrix.T.copy(), output, circuit.layout.unknown_names)
    rows = []
    for element in circuit.elements:
        found = element.sensitivity(adjoint, x)
        if found is not None:
            value, slope = found
            rows.append([element.name, value, slope, slope * value / 100])
    notes = [f"{analysis.output} = {output @ x:.6g} V at the operating point"]
    headers = ["element", "value", "sensitivity", "volts per percent"]
    return [TableResult("sens", headers, rows, notes)]
