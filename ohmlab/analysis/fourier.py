import math

import numpy as np

from ..errors import NetlistError
from ..probes import check_probe, parse_probe
from ..results import TableResult

SAMPLES = 2048


def wrap_degrees(angle):
    return (angle + 180.0) % 360.0 - 180.0


def harmonics_of(times, values, freq, count):
    # use the last full period of the signal
    period = 1.0 / freq
    end = times[-1]
    samples = end - period + period * np.arange(SAMPLES) / SAMPLES
    wave = np.interp(samples, times, values)
    found = [(float(np.mean(wave)), 0.0)]
    for n in range(1, count + 1):
        coeff = 2.0 / SAMPLES * np.sum(wave * np.exp(-2j * math.pi * n * freq * samples))
        # phase of a sine, like spice reports it
        found.append((abs(coeff), wrap_degrees(math.degrees(np.angle(coeff)) + 90.0)))
    return found


def fourier_table(result, probe_text, spec):
    times = result.sweep
    if times[-1] - times[0] < 1.0 / spec.freq * (1 - 1e-9):
        raise NetlistError(".four needs a .tran that is at least one period long", spec.line)
    found = harmonics_of(times, result.signal(probe_text), spec.freq, spec.harmonics)
    base_mag, base_phase = found[1]
    rows = []
    for n, (mag, phase) in enumerate(found):
        norm_mag = mag / base_mag if base_mag > 0 else 0.0
        norm_phase = wrap_degrees(phase - base_phase) if n else 0.0
        rows.append([n, n * spec.freq, mag, phase, norm_mag, norm_phase])
    distortion = math.sqrt(sum(m * m for m, _ in found[2:]))
    thd = 100.0 * distortion / base_mag if base_mag > 0 else math.inf
    notes = [f"dc component: {found[0][0]:.6g}", f"total harmonic distortion: {thd:.6g} %"]
    headers = ["harmonic", "frequency", "magnitude", "phase", "norm. magnitude", "norm. phase"]
    return TableResult("four", headers, rows, notes, label=probe_text)


def run_fourier(spec, results):
    tran = next((r for r in results if r.kind == "tran"), None)
    if tran is None:
        raise NetlistError(".four needs a .tran analysis before it", spec.line)
    tables = []
    for text in spec.probes:
        probe = parse_probe(text, spec.line)
        check_probe(probe, tran.circuit, spec.line)
        tables.append(fourier_table(tran, probe.text, spec))
    return tables
