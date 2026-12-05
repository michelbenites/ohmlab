import csv
import json
import math
from pathlib import Path

import numpy as np

from .errors import OhmlabError
from .probes import parse_probe
from .results import TableResult
from .units import format_eng

TITLES = {
    "op": "DC operating point",
    "dc": "DC sweep",
    "ac": "AC analysis",
    "tran": "Transient analysis",
    "tf": "Transfer function",
    "sens": "DC sensitivity",
    "noise": "Noise analysis",
    "pz": "Pole-zero analysis",
    "four": "Fourier analysis",
    "step": "Step summary",
    "power": "Power report",
    "devices": "Device operating points",
}


def format_number(value, precision):
    if isinstance(value, str):
        return value
    return f"{value:.{precision}g}"


def pick_rows(count, max_rows):
    if not max_rows or count <= max_rows:
        return list(range(count))
    # spread the rows over the whole sweep, keep first and last
    return sorted(set(np.linspace(0, count - 1, max_rows).round().astype(int)))


def format_table(headers, rows, precision=6, max_rows=None):
    chosen = pick_rows(len(rows), max_rows)
    cells = [[format_number(v, precision) for v in rows[i]] for i in chosen]
    widths = [len(h) for h in headers]
    for row in cells:
        widths = [max(w, len(c)) for w, c in zip(widths, row)]
    lines = ["  ".join(h.rjust(w) for h, w in zip(headers, widths))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in cells]
    if len(chosen) < len(rows):
        lines.append(f"({len(chosen)} of {len(rows)} rows shown, use --max-rows 0 to see all)")
    return "\n".join(lines)


QUANTITY_UNITS = {"v": "V", "i": "A", "p": "W"}


def unit_of(name):
    probe = parse_probe(name)
    if probe.quantity == "e":
        return ""
    return {"p": "deg", "db": "dB", "g": "s"}.get(probe.part, QUANTITY_UNITS[probe.quantity])


def format_op(result, names, precision=6):
    width = max(len(n) for n in names)
    lines = []
    for name in names:
        value = result.value_at(name)
        unit = unit_of(name)
        text = f"{value:.{precision}g} {unit}".strip() if unit in ("deg", "dB", "") else format_eng(value, unit, precision)
        lines.append(f"{name.ljust(width)}  {text}")
    return "\n".join(lines)


def heading(result):
    title = TITLES[result.kind]
    if result.label:
        title = f"{title}: {result.label}"
    if result.kind == "op" or isinstance(result, TableResult):
        return title
    return f"{title} ({result.points} points)"


def format_result(result, names=None, precision=6, max_rows=None):
    if isinstance(result, TableResult):
        body = format_table(result.headers, result.rows, precision, max_rows)
        body = "\n".join([body] + result.notes)
    elif result.kind == "op":
        body = format_op(result, names or result.signals(), precision)
    else:
        headers, rows = result.table(names)
        body = format_table(headers, rows, precision, max_rows)
    return f"{heading(result)}\n\n{body}"


def format_measures(measures, precision=6):
    width = max(len(m.name) for m in measures)
    lines = ["Measurements", ""]
    for m in measures:
        text = format_number(m.value, precision) if m.value is not None else f"failed: {m.problem}"
        lines.append(f"{m.name.ljust(width)}  {text}")
    return "\n".join(lines)


def csv_paths(base, tags):
    base = Path(base)
    if len(tags) == 1:
        return [base]
    paths = []
    seen = {}
    for tag in tags:
        seen[tag] = seen.get(tag, 0) + 1
        name = tag if seen[tag] == 1 else f"{tag}{seen[tag]}"
        paths.append(base.with_name(f"{base.stem}_{name}{base.suffix or '.csv'}"))
    return paths


def write_csv(path, headers, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in rows:
            writer.writerow([v if isinstance(v, str) else repr(float(v)) for v in row])


def plain(value):
    # json has no inf or nan, numpy numbers must be python numbers
    if isinstance(value, str):
        return value
    value = float(value)
    return value if math.isfinite(value) else None


def output_data(output):
    runs = []
    for run in output.runs:
        results = []
        for result in run.results:
            headers, rows = result.table()
            results.append({
                "kind": result.kind,
                "label": result.label,
                "headers": headers,
                "rows": [[plain(v) for v in row] for row in rows],
            })
        measures = [{"name": m.name, "value": m.value, "problem": m.problem} for m in run.measures]
        runs.append({"label": run.label, "results": results, "measures": measures})
    return {"title": output.title, "warnings": output.warnings, "runs": runs}


def nodeset_text(output):
    # node voltages of the first .op, other runs can start newton from them
    result = next((r for r in output.results if r.kind == "op" and hasattr(r, "solutions")), None)
    if result is None:
        raise OhmlabError("--save-op needs an .op analysis in the netlist")
    pairs = [f"v({node})={result.value_at(f'v({node})'):.9g}" for node in result.circuit.external_nodes()]
    lines = [f"* operating point of: {output.title}"]
    lines += [".nodeset " + " ".join(pairs[k:k + 4]) for k in range(0, len(pairs), 4)]
    return "\n".join(lines) + "\n"


def write_nodeset(path, output):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(nodeset_text(output))


def write_json(path, output):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(output_data(output), handle, indent=1)
