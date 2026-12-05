import bisect
from collections import deque

import numpy as np

# part of predictor error that is real truncation error, for equal steps:
# error constant C of the method gives share C / (1 + C)
ERROR_SHARE = {"euler": 1.0 / 3.0, "trap": 1.0 / 13.0, "gear": 2.0 / 11.0}
ORDER = {"euler": 1, "trap": 2, "gear": 2}
MAX_GROW = 2.0
MIN_SHRINK = 0.25


def extrapolate(points, t):
    # lagrange polynomial through the saved points, used as predictor
    result = np.zeros_like(points[0][1])
    for i, (ti, xi) in enumerate(points):
        weight = 1.0
        for j, (tj, _) in enumerate(points):
            if j != i:
                weight *= (t - tj) / (ti - tj)
        result = result + weight * xi
    return result


class StepControl:
    def __init__(self, analysis, options, breakpoints, node_count, max_step):
        self.options = options
        self.node_count = node_count
        self.tstop = analysis.tstop
        self.max_step = max_step
        self.min_step = analysis.tstop * 1e-12
        self.first_step = min(analysis.tstep, max_step) / 10
        self.breakpoints = sorted(set(b for b in breakpoints if 0 < b < self.tstop)) + [self.tstop]
        self.history = deque(maxlen=3)

    def next_breakpoint(self, t):
        index = bisect.bisect_right(self.breakpoints, t + self.min_step)
        return self.breakpoints[min(index, len(self.breakpoints) - 1)]

    def clip(self, t, step):
        # returns the step and True when it ends on a breakpoint
        step = min(step, self.max_step)
        target = self.next_breakpoint(t)
        if t + step >= target - self.min_step:
            return target - t, True
        if t + 1.5 * step > target:
            return (target - t) / 2, False
        return step, False

    def remember(self, t, x):
        self.history.append((t, x[:self.node_count].copy()))

    def forget(self):
        self.history.clear()

    def error_ratio(self, t, x, method):
        need = ORDER[method] + 1
        if len(self.history) < need:
            return 0.0
        points = list(self.history)[-need:]
        predicted = extrapolate(points, t)
        actual = x[:self.node_count]
        opts = self.options
        tolerance = opts.trtol * (opts.reltol * np.maximum(np.abs(actual), np.abs(predicted)) + opts.vntol)
        error = ERROR_SHARE[method] * np.abs(actual - predicted)
        return float(np.max(error / tolerance, initial=0.0))

    def new_step(self, step, ratio, order):
        if ratio <= 0:
            return step * MAX_GROW
        factor = 0.9 * ratio ** (-1.0 / (order + 1))
        return step * min(MAX_GROW, max(MIN_SHRINK, factor))
