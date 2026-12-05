import numpy as np

from .results import Result

PLOT_NAMES = {
    "op": "Operating Point",
    "dc": "DC transfer characteristic",
    "ac": "AC Analysis",
    "tran": "Transient Analysis",
}
# type of the first column, for dc it comes from first letter of the swept name
SWEEP_TYPES = {"time": "time", "frequency": "frequency", "temp": "temperature"}
DC_TYPES = {"v": "voltage", "i": "current", "r": "impedance"}


def sweep_type(name):
    return SWEEP_TYPES.get(name) or DC_TYPES[name[0]]


def unknown_type(name):
    return "voltage" if name.startswith("v(") else "current"


def raw_value(value, is_complex):
    if is_complex:
        # float() first: numpy 2 prints np.float64(1.0) for repr
        return f"{float(value.real)!r},{float(value.imag)!r}"
    return repr(float(np.real(value)))


def raw_plot(title, result, label):
    # spice ascii raw format, other waveform viewers can open it
    names = list(result.circuit.layout.unknown_names)
    # op has one point, it is written like a time 0
    sweep = result.sweep if result.kind != "op" else np.zeros(1)
    sweep_name = result.sweep_name or "time"
    is_complex = result.kind == "ac"
    plot = PLOT_NAMES[result.kind] + (f" ({label})" if label else "")
    lines = [
        f"Title: {title}",
        f"Plotname: {plot}",
        f"Flags: {'complex' if is_complex else 'real'}",
        f"No. Variables: {len(names) + 1}",
        f"No. Points: {len(sweep)}",
        "Variables:",
        f"\t0\t{sweep_name}\t{sweep_type(sweep_name)}",
    ]
    lines += [f"\t{k}\t{name}\t{unknown_type(name)}" for k, name in enumerate(names, start=1)]
    lines.append("Values:")
    for point, (x, row) in enumerate(zip(sweep, result.solutions)):
        lines.append(f" {point}\t{raw_value(x, is_complex)}")
        lines += [f"\t{raw_value(v, is_complex)}" for v in row]
    return lines


def raw_text(output):
    lines = []
    for run in output.runs:
        for result in run.results:
            if isinstance(result, Result):
                label = ", ".join(t for t in (run.label, result.label) if t)
                lines += raw_plot(output.title, result, label)
    return "\n".join(lines) + "\n"


def write_raw(path, output):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(raw_text(output))
