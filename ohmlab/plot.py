import math

import numpy as np

from .errors import OhmlabError

MARKS = "*o+x#@%&"
WIDTH = 64
HEIGHT = 17
LABEL = 10


def scale_positions(values, low, high, size, log=False):
    if log:
        values, low, high = np.log10(values), math.log10(low), math.log10(high)
    if high == low:
        return np.full(len(values), size // 2)
    return np.round((np.asarray(values) - low) / (high - low) * (size - 1)).astype(int)


def ascii_plot(xs, series, x_name, width=WIDTH, height=HEIGHT, log_x=False):
    xs = np.asarray(xs, dtype=float)
    if log_x and np.any(xs <= 0):
        raise OhmlabError("log scale needs x values above zero")
    y_low = min(float(np.min(ys)) for ys in series.values())
    y_high = max(float(np.max(ys)) for ys in series.values())
    if y_high == y_low:
        y_low, y_high = y_low - 1, y_high + 1
    grid = [[" "] * width for _ in range(height)]
    cols = scale_positions(xs, xs.min(), xs.max(), width, log_x)
    for mark, ys in zip(MARKS, series.values()):
        rows = (height - 1) - scale_positions(ys, y_low, y_high, height)
        for row, col in zip(rows, cols):
            grid[row][col] = mark
    lines = []
    for row, cells in enumerate(grid):
        label = ""
        if row in (0, height // 2, height - 1):
            label = f"{y_high - (y_high - y_low) * row / (height - 1):.4g}"
        lines.append(f"{label.rjust(LABEL)} |{''.join(cells)}")
    lines.append(" " * LABEL + " +" + "-" * width)
    left, right = f"{xs.min():.4g}", f"{xs.max():.4g}"
    gap = max(1, width - len(left) - len(right))
    lines.append(" " * (LABEL + 2) + left + " " * gap + right)
    scale = " (log)" if log_x else ""
    lines.append(" " * (LABEL + 2) + f"x: {x_name}{scale}")
    legend = "  ".join(f"{mark} {name}" for mark, name in zip(MARKS, series))
    lines.append(" " * (LABEL + 2) + legend)
    return "\n".join(lines)


def plot_result(result, names):
    if result.kind not in ("dc", "ac", "tran"):
        raise OhmlabError(f"can not plot {result.kind} results, only dc, ac and tran")
    if len(names) > len(MARKS):
        raise OhmlabError(f"can plot at most {len(MARKS)} signals at one time")
    series = {name: result.signal(name) for name in names}
    return ascii_plot(result.sweep, series, result.sweep_name, log_x=result.kind == "ac")


def histogram(values, name, bins=10, width=40):
    # count of values in each bin, for monte carlo results
    values = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if len(values) == 0:
        return f"{name}: no values to show"
    low, high = float(values.min()), float(values.max())
    if high == low:
        return f"{name}: all {len(values)} values are {low:.6g}"
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    top = counts.max()
    lines = [f"Histogram of {name} ({len(values)} values)", ""]
    for count, left, right in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * int(round(count / top * width))
        lines.append(f"{left:>11.5g} .. {right:<11.5g} |{bar} {count}")
    return "\n".join(lines)
