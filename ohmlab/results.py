import numpy as np

from .probes import check_probe, evaluate_probe, parse_probe

SWEEP_NAMES = {"dc": None, "ac": "frequency", "tran": "time"}


class Result:
    def __init__(self, kind, circuit, sweep, solutions, sweep_name=None, label=""):
        self.kind = kind
        self.circuit = circuit
        self.sweep = np.asarray(sweep, dtype=float)
        self.solutions = np.asarray(solutions)
        self.sweep_name = sweep_name or SWEEP_NAMES.get(kind)
        self.label = label
        self.selected = None
        self.cache = {}

    @property
    def points(self):
        return len(self.sweep)

    def signal(self, name):
        probe = parse_probe(name)
        if probe.text not in self.cache:
            check_probe(probe, self.circuit)
            self.cache[probe.text] = evaluate_probe(probe, self.circuit, self.solutions, self.sweep, self.kind)
        return self.cache[probe.text]

    def default_signals(self):
        nodes = self.circuit.external_nodes()
        if self.kind == "ac":
            return [f"vm({n})" for n in nodes] + [f"vp({n})" for n in nodes]
        sources = [e.name for e in self.circuit.elements if e.kind == "v"]
        return [f"v({n})" for n in nodes] + [f"i({s})" for s in sources]

    def signals(self):
        return self.selected or self.default_signals()

    def value_at(self, name, point=None):
        values = self.signal(name)
        if self.kind == "op":
            return float(values[0])
        xs = self.sweep
        if xs[0] > xs[-1]:
            xs, values = xs[::-1], values[::-1]
        span = abs(xs[-1] - xs[0])
        if not xs[0] - 1e-9 * span <= point <= xs[-1] + 1e-9 * span:
            raise ValueError(f"point {point:g} is outside the {self.kind} sweep")
        return float(np.interp(point, xs, values))

    def resampled(self, step):
        # same result on an even grid, like spice prints a .tran
        count = int(np.floor((self.sweep[-1] - self.sweep[0]) / step + 1e-9)) + 1
        grid = self.sweep[0] + step * np.arange(count)
        columns = [np.interp(grid, self.sweep, self.solutions[:, k]) for k in range(self.solutions.shape[1])]
        result = Result(self.kind, self.circuit, grid, np.column_stack(columns), self.sweep_name, self.label)
        result.selected = self.selected
        return result

    def table(self, names=None):
        names = names or self.signals()
        columns = [self.signal(n) for n in names]
        headers = list(names)
        if self.kind != "op":
            headers.insert(0, self.sweep_name)
            columns.insert(0, self.sweep)
        rows = [list(row) for row in zip(*columns)]
        return headers, rows


class TableResult:
    def __init__(self, kind, headers, rows, notes=None, label=""):
        self.kind = kind
        self.headers = headers
        self.rows = rows
        self.notes = notes or []
        self.label = label

    @property
    def points(self):
        return len(self.rows)

    def table(self, names=None):
        return self.headers, self.rows
