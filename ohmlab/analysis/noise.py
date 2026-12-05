import math

import numpy as np

from ..elements.base import node_value
from ..linsolve import solve
from ..results import TableResult
from ..units import format_eng
from .ac import ac_matrix
from .op import solve_operating_point
from .smallsignal import input_source, output_vector


def integrate(freqs, density):
    # total rms noise from the density in unit per sqrt(Hz)
    power = np.asarray(density) ** 2
    return math.sqrt(float(np.sum((freqs[1:] - freqs[:-1]) * (power[1:] + power[:-1]) / 2)))


def run_noise(circuit, analysis, options):
    source = input_source(circuit, analysis.source, analysis.line)
    output = output_vector(circuit, analysis.output, analysis.line).astype(complex)
    x = solve_operating_point(circuit, options)
    sources = [s for element in circuit.elements for s in element.noise_sources(x)]
    names = circuit.layout.unknown_names
    freqs = analysis.frequencies()
    rows = []
    parts = np.zeros((len(freqs), len(sources)))
    for row, freq in enumerate(freqs):
        matrix = ac_matrix(circuit, 2 * math.pi * freq).matrix
        # adjoint answer gives gain from a current at any node to the output
        adjoint = solve(matrix.T.copy(), output, names)
        parts[row] = [
            psd * abs(node_value(adjoint, b) - node_value(adjoint, a)) ** 2
            for _, a, b, psd in sources
        ]
        power = float(np.sum(parts[row]))
        rhs = np.zeros(circuit.layout.size, dtype=complex)
        source.excite(rhs)
        gain = abs(output @ solve(matrix, rhs, names))
        onoise = math.sqrt(power)
        rows.append([freq, onoise, onoise / gain if gain > 0 else math.inf])
    unit = "V" if source.kind == "v" else "A"
    notes = []
    if len(freqs) > 1:
        total_out = integrate(freqs, [r[1] for r in rows])
        total_in = integrate(freqs, [r[2] for r in rows])
        span = f"from {format_eng(freqs[0], 'Hz')} to {format_eng(freqs[-1], 'Hz')}"
        notes.append(f"total output noise {span}: {format_eng(total_out, 'V')} rms")
        notes.append(f"total input noise {span}: {format_eng(total_in, unit)} rms")
    headers = ["frequency", "onoise (V/rtHz)", f"inoise ({unit}/rtHz)"]
    return [TableResult("noise", headers, rows, notes), contributions(sources, freqs, parts)]


def contributions(sources, freqs, parts):
    # output noise of each source alone, biggest first
    if len(freqs) > 1:
        totals = [integrate(freqs, np.sqrt(parts[:, k])) for k in range(len(sources))]
        header = "output noise (V rms)"
    else:
        totals = [math.sqrt(p) for p in parts[0]]
        header = "output noise (V/rtHz)"
    grand = sum(t * t for t in totals)
    rows = [
        [label, total, 100.0 * total * total / grand if grand > 0 else 0.0]
        for (label, *_), total in zip(sources, totals)
    ]
    rows.sort(key=lambda r: -r[1])
    return TableResult("noise", ["source", header, "share (%)"], rows, label="contributions")
