import bisect
import cmath

from ..units import format_eng
from .base import Element, node_value


class TransmissionLine(Element):
    kind = "t"
    lumped = False
    node_count = 4
    branch_count = 2

    def __init__(self, name, nodes, line, impedance, delay):
        super().__init__(name, nodes, line)
        self.impedance = impedance
        self.delay = delay
        self.times = []
        self.history = []

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(4)
        params = reader.numeric_pairs(("z0", "td"))
        if "z0" not in params or "td" not in params:
            raise reader.error(f"line '{reader.card.name}' needs z0=... and td=...")
        if params["z0"] <= 0 or params["td"] <= 0:
            raise reader.error("z0 and td must be above zero")
        return cls(reader.card.name, nodes, reader.card.line, params["z0"], params["td"])

    def ports(self, x):
        a1, b1, a2, b2 = (node_value(x, i) for i in self.index)
        return a1 - b1, x[self.branch], a2 - b2, x[self.branch + 1]

    def stamp_ports(self, system, factor):
        # factor is 1 in dc and exp(-jw td) in ac
        a1, b1, a2, b2 = self.index
        k1, k2 = self.branch, self.branch + 1
        z0 = self.impedance
        for k, (a, b), (c, d), other in ((k1, (a1, b1), (a2, b2), k2), (k2, (a2, b2), (a1, b1), k1)):
            system.voltage_branch(a, b, k)
            system.add(k, k, -z0)
            if factor:
                system.add(k, c, -factor)
                system.add(k, d, factor)
                system.add(k, other, -z0 * factor)

    def delayed(self, time):
        # port values at an older time, from the saved history
        if time <= self.times[0]:
            return self.history[0]
        index = bisect.bisect_left(self.times, time)
        if index >= len(self.times):
            return self.history[-1]
        t0, t1 = self.times[index - 1], self.times[index]
        w = (time - t0) / (t1 - t0)
        return tuple(p + w * (q - p) for p, q in zip(self.history[index - 1], self.history[index]))

    def stamp(self, system, ctx):
        if ctx.integrator is None:
            self.stamp_ports(system, 1.0)
            return
        self.stamp_ports(system, 0.0)
        v1, i1, v2, i2 = self.delayed(ctx.time - self.delay)
        system.add_rhs(self.branch, v2 + self.impedance * i2)
        system.add_rhs(self.branch + 1, v1 + self.impedance * i1)

    def stamp_ac(self, system, omega):
        self.stamp_ports(system, cmath.exp(-1j * omega * self.delay))

    def start_transient(self, x, initial):
        self.times = [0.0]
        self.history = [self.ports(x)]

    def accept(self, x, ctx):
        if ctx.integrator is not None:
            self.times.append(ctx.time)
            self.history.append(self.ports(x))

    def max_step(self):
        return self.delay

    def links(self):
        a1, b1, a2, b2 = self.nodes
        return [(a1, b1), (a2, b2), (a1, a2)]

    def power(self, x):
        v1, i1, v2, i2 = self.ports(x)
        return v1 * i1 + v2 * i2

    def value_text(self):
        return f"z0 {format_eng(self.impedance, 'Ohm')}, td {format_eng(self.delay, 's')}"
