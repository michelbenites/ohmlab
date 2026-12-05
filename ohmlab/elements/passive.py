import numpy as np

from ..errors import NetlistError
from ..integration import StateVar
from ..units import format_eng
from .base import Element, node_value, read_tolerance


class Resistor(Element):
    kind = "r"

    def __init__(self, name, nodes, line, resistance, tc1=0.0, tc2=0.0, tol=0.0):
        super().__init__(name, nodes, line)
        self.nominal = resistance
        self.tc1 = tc1
        self.tc2 = tc2
        self.tolerance = tol
        self.resistance = resistance
        self.conductance = 1.0 / resistance

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(2)
        resistance = reader.number("resistance")
        params = reader.numeric_pairs(("tc1", "tc2", "tol"))
        params["tol"] = read_tolerance(reader, params)
        if resistance == 0:
            raise reader.error(f"resistor '{reader.card.name}' can not be zero ohm")
        return cls(reader.card.name, nodes, reader.card.line, resistance, **params)

    def setup(self, options):
        super().setup(options)
        delta = options.temp - options.tnom
        self.resistance = self.nominal * (1 + self.tc1 * delta + self.tc2 * delta * delta)
        if self.resistance == 0:
            raise NetlistError(f"resistor '{self.name}' is zero ohm at {options.temp:g} C", self.line)
        self.conductance = 1.0 / self.resistance

    def scale_value(self, factor):
        self.nominal *= factor
        self.resistance *= factor
        self.conductance = 1.0 / self.resistance

    def stamp(self, system, ctx):
        system.conductance(self.index[0], self.index[1], self.conductance)

    def drop(self, x):
        return node_value(x, self.index[0]) - node_value(x, self.index[1])

    def current(self, x):
        return self.drop(x) * self.conductance

    def noise_sources(self, x):
        return [(f"{self.name} thermal", self.index[0], self.index[1], 4 * self.kt * abs(self.conductance))]

    def sensitivity(self, adjoint, x):
        slope = self.drop(adjoint) * self.drop(x) / self.resistance ** 2
        return self.resistance, slope

    def value_text(self):
        return format_eng(self.resistance, "Ohm")


class Capacitor(Element):
    kind = "c"
    reactive = True

    def __init__(self, name, nodes, line, capacitance, initial=None, tol=0.0):
        super().__init__(name, nodes, line)
        self.capacitance = capacitance
        self.initial = initial
        self.tolerance = tol
        self.state = StateVar()

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(2)
        capacitance = reader.number("capacitance")
        params = reader.numeric_pairs(("ic", "tol"))
        if capacitance <= 0:
            raise reader.error(f"capacitor '{reader.card.name}' must be above zero")
        tol = read_tolerance(reader, params)
        return cls(reader.card.name, nodes, reader.card.line, capacitance, params.get("ic"), tol)

    def scale_value(self, factor):
        self.capacitance *= factor

    def voltage(self, x):
        return node_value(x, self.index[0]) - node_value(x, self.index[1])

    def stamp(self, system, ctx):
        # in dc a capacitor is open
        if ctx.integrator is None:
            return
        a0, rest = self.state.companion(ctx.integrator)
        system.conductance(self.index[0], self.index[1], self.capacitance * a0)
        system.current(self.index[0], self.index[1], self.capacitance * rest)

    def stamp_ac(self, system, omega):
        system.conductance(self.index[0], self.index[1], 1j * omega * self.capacitance)

    def start_transient(self, x, initial):
        use_ic = initial and self.initial is not None
        self.state.reset(self.initial if use_ic else self.voltage(x))

    def accept(self, x, ctx):
        if ctx.integrator is not None:
            self.state.update(self.voltage(x), ctx.integrator)

    def dc_links(self):
        return []

    def power(self, x):
        # open circuit at a dc point
        return 0.0

    def current_series(self, solutions, sweep, kind):
        v = np.array([self.voltage(row) for row in solutions])
        if kind == "ac":
            return 2j * np.pi * np.asarray(sweep) * self.capacitance * v
        if kind == "tran" and len(v) > 1:
            # c dv/dt from the saved points, so it is not exact
            return self.capacitance * np.gradient(v, sweep)
        return np.zeros(len(v))

    def value_text(self):
        return format_eng(self.capacitance, "F")


class Inductor(Element):
    kind = "l"
    branch_count = 1
    reactive = True

    def __init__(self, name, nodes, line, inductance, initial=None, tol=0.0):
        super().__init__(name, nodes, line)
        self.inductance = inductance
        self.initial = initial
        self.tolerance = tol
        self.state = StateVar()

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(2)
        inductance = reader.number("inductance")
        params = reader.numeric_pairs(("ic", "tol"))
        if inductance <= 0:
            raise reader.error(f"inductor '{reader.card.name}' must be above zero")
        tol = read_tolerance(reader, params)
        return cls(reader.card.name, nodes, reader.card.line, inductance, params.get("ic"), tol)

    def scale_value(self, factor):
        self.inductance *= factor

    def stamp(self, system, ctx):
        a, b, k = self.index[0], self.index[1], self.branch
        system.voltage_branch(a, b, k)
        # in dc an inductor is a short, v_a - v_b = 0
        if ctx.integrator is None:
            return
        a0, rest = self.state.companion(ctx.integrator)
        system.add(k, k, -self.inductance * a0)
        system.add_rhs(k, self.inductance * rest)

    def stamp_ac(self, system, omega):
        system.voltage_branch(self.index[0], self.index[1], self.branch)
        system.add(self.branch, self.branch, -1j * omega * self.inductance)

    def start_transient(self, x, initial):
        use_ic = initial and self.initial is not None
        self.state.reset(self.initial if use_ic else x[self.branch])

    def accept(self, x, ctx):
        if ctx.integrator is not None:
            self.state.update(x[self.branch], ctx.integrator)

    def voltage_links(self):
        return [(self.nodes[0], self.nodes[1])]

    def value_text(self):
        return format_eng(self.inductance, "H")
