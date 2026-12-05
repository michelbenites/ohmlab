import math

from ..errors import suggest


def node_value(x, index):
    return x[index] if index >= 0 else 0.0


def read_tolerance(reader, params):
    tol = params.get("tol", 0.0)
    if not 0 <= tol < 1:
        raise reader.error("tol must be from 0 to below 1, like tol=0.05 for 5 %")
    return tol


def read_area(reader, label):
    area = reader.numeric_pairs(("area",)).get("area", 1.0)
    if area <= 0:
        raise reader.error(f"{label} area must be above zero")
    return area


def read_model(reader, models, kinds, label):
    name = reader.word(f"a {label} model name")
    model = models.get(name)
    if model is None or model.kind not in kinds:
        hint = suggest(name, [n for n, m in models.items() if m.kind in kinds])
        raise reader.error(f"{label} model '{name}' is not defined{hint}")
    return model


class Element:
    kind = ""
    node_count = 2
    branch_count = 0
    internal_count = 0
    nonlinear = False
    reactive = False
    # false for parts with a delay: they are not a ratio of polynomials in s
    lumped = True
    # number of element names after the nodes, like the sense source of f and h
    ref_count = 0
    tolerance = 0.0

    def __init__(self, name, nodes, line):
        self.name = name
        self.nodes = nodes
        self.line = line
        self.index = []
        self.branch = -1
        self.kt = 0.0

    # every element class has its own parse(reader, models) and stamp(system, ctx)

    def bind(self, layout):
        self.index = [layout.node_index(n) for n in self.nodes]
        self.index += layout.internal_indexes(self)
        if self.branch_count:
            self.branch = layout.branch_index(self.name)

    def setup(self, options):
        self.kt = options.kt

    def stamp_ac(self, system, omega):
        # linear parts have the same stamp in ac
        self.stamp(system, None)

    def start_transient(self, x, initial):
        pass

    def accept(self, x, ctx):
        pass

    def breakpoints(self, tstop):
        return []

    def max_step(self):
        return math.inf

    def move(self, deviation):
        # deviation -1 to 1 gives the value from -tol to +tol
        self.scale_value(1.0 + self.tolerance * deviation)

    def changed_state(self):
        # true when a switch flips in the step that is being tried
        return False

    def links(self):
        return [(self.nodes[0], self.nodes[1])]

    def dc_links(self):
        return self.links()

    def voltage_links(self):
        return []

    def current(self, x):
        # None means this element can not give its current
        if self.branch >= 0:
            return x[self.branch]
        return None

    def current_series(self, solutions, sweep, kind):
        # current for every point of a result, None when not known
        values = [self.current(row) for row in solutions]
        return None if any(v is None for v in values) else values

    def power(self, x):
        # power used by the element at a dc point
        return (node_value(x, self.index[0]) - node_value(x, self.index[1])) * self.current(x)

    def operating_info(self, x):
        return None

    def noise_sources(self, x):
        # list of (label, node a, node b, current noise in A^2/Hz)
        return []

    def sensitivity(self, adjoint, x):
        # (value, d output / d value) or None when not supported
        return None

    def describe(self):
        return f"{self.name} {' '.join(self.nodes)} {self.value_text()}".strip()
