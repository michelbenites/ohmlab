import math
from dataclasses import dataclass

import numpy as np

from .errors import NetlistError
from .expressions import ExpressionError, Scope, evaluate
from .probes import check_probe, parse_probe


@dataclass
class Measurement:
    name: str
    kind: str
    value: float = None
    problem: str = ""


def sorted_signal(result, probe):
    xs, ys = result.sweep, result.signal(probe)
    if len(xs) > 1 and xs[0] > xs[-1]:
        return xs[::-1], ys[::-1]
    return xs, ys


def window(xs, ys, start, stop):
    start = max(start, xs[0])
    stop = min(stop, xs[-1])
    if start > stop:
        return np.array([]), np.array([])
    inside = (xs > start) & (xs < stop)
    # add the edges with interpolation, so the window is exact
    xw = np.concatenate(([start], xs[inside], [stop]))
    yw = np.concatenate(([np.interp(start, xs, ys)], ys[inside], [np.interp(stop, xs, ys)]))
    if start == stop:
        return xw[:1], yw[:1]
    return xw, yw


def integral(xs, ys):
    return float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2))


def find_crossing(xs, ys, target, edge, count):
    seen = 0
    for i in range(len(xs) - 1):
        d0, d1 = ys[i] - target, ys[i + 1] - target
        # a signal that starts on the level counts when it moves away
        start = i == 0 and d0 == 0
        rising = d0 < 0 <= d1 or (start and d1 > 0)
        falling = d0 > 0 >= d1 or (start and d1 < 0)
        if (edge == "rise" and rising) or (edge == "fall" and falling) or (
            edge == "cross" and (rising or falling)
        ):
            seen += 1
            if seen == count:
                return xs[i] + (target - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    return None


def crossing(result, probe, level, edge, count, start=-math.inf, stop=math.inf):
    xs, ys = sorted_signal(result, probe)
    xs, ys = window(xs, ys, start, stop)
    point = find_crossing(xs, ys, level, edge, count) if len(xs) else None
    if point is None:
        raise ValueError(f"{probe} never reaches {level:g} ({edge} {count})")
    return float(point)


def slope_at(result, probe, at):
    xs, ys = sorted_signal(result, probe)
    if len(xs) < 2:
        raise ValueError("deriv needs at least two points")
    if not xs[0] <= at <= xs[-1]:
        raise ValueError(f"point {at:g} is outside the {result.kind} sweep")
    return float(np.interp(at, xs, np.gradient(ys, xs)))


def window_value(spec, xs, ys):
    if spec.function == "max":
        return float(np.max(ys))
    if spec.function == "min":
        return float(np.min(ys))
    if spec.function == "pp":
        return float(np.max(ys) - np.min(ys))
    if spec.function == "integ":
        return integral(xs, ys)
    span = xs[-1] - xs[0]
    if span <= 0:
        raise ValueError("window is too short for avg or rms")
    if spec.function == "avg":
        return integral(xs, ys) / span
    return math.sqrt(integral(xs, ys * ys) / span)


def compute(spec, result):
    if spec.function == "find":
        return result.value_at(spec.probe, spec.at)
    if spec.function == "deriv":
        return slope_at(result, spec.probe, spec.at)
    if spec.function == "when":
        return crossing(result, spec.probe, spec.target, spec.edge, spec.count, spec.start, spec.stop)
    if spec.function == "trig":
        start = crossing(result, spec.probe, spec.target, spec.edge, spec.count)
        end = crossing(result, spec.target_probe, spec.target_value, spec.target_edge, spec.target_count)
        return end - start
    xs, ys = sorted_signal(result, spec.probe)
    xs, ys = window(xs, ys, spec.start, spec.stop)
    if len(xs) == 0:
        raise ValueError("window has no points")
    return window_value(spec, xs, ys)


def check_measures(specs, circuit):
    for spec in specs:
        for probe in (spec.probe, spec.target_probe):
            if probe is not None:
                check_probe(parse_probe(probe, spec.line), circuit, spec.line)


def combine(spec, params, found):
    # param measures use the measures before them and the .param values
    names = dict(params)
    names.update({m.name: m.value for m in found if m.value is not None})
    try:
        return evaluate(spec.expression, Scope(names))
    except ExpressionError as exc:
        raise ValueError(str(exc)) from None


def run_measures(specs, results, params=None):
    found = []
    for spec in specs:
        result = next((r for r in results if r.kind == spec.kind), None)
        if result is None and spec.function != "param":
            raise NetlistError(f"measure '{spec.name}' needs a .{spec.kind} analysis", spec.line)
        try:
            if spec.function == "param":
                value = combine(spec, params or {}, found)
            else:
                value = compute(spec, result)
            found.append(Measurement(spec.name, spec.kind, value))
        except ValueError as exc:
            found.append(Measurement(spec.name, spec.kind, problem=str(exc)))
    return found
