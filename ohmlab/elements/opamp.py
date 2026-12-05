import math

from ..integration import StateVar
from ..models import default_model
from .base import Element, node_value, read_model


class OpAmp(Element):
    kind = "u"
    node_count = 3
    branch_count = 1

    def __init__(self, name, nodes, line, model):
        super().__init__(name, nodes, line)
        self.model = model
        self.gain = model["gain"]
        self.has_rout = model["rout"] > 0
        self.has_pole = model["gbw"] > 0
        self.internal_count = int(self.has_rout) + int(self.has_pole)
        self.nonlinear = math.isfinite(model["vpos"]) or math.isfinite(model["vneg"])
        self.reactive = self.has_pole
        if self.has_pole:
            pole_freq = model["gbw"] / self.gain
            self.pole_cap = 1.0 / (2 * math.pi * pole_freq)
        self.state = StateVar()
        self.slope = 1.0

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(3)
        model = default_model("opamp")
        if not reader.at_end():
            model = read_model(reader, models, ("opamp",), "op-amp")
        reader.finish()
        if model["rout"] == 0 and nodes[2] == "0":
            raise reader.error(f"op-amp '{reader.card.name}' output can not be ground")
        return cls(reader.card.name, nodes, reader.card.line, model)

    @property
    def drive(self):
        return self.index[3] if self.has_rout else self.index[2]

    @property
    def pole(self):
        return self.index[3 + int(self.has_rout)]

    def clip(self, u):
        top, bottom = self.model["vpos"], self.model["vneg"]
        if not (math.isfinite(top) and math.isfinite(bottom)):
            # one open rail: hard limit, slope 0 outside
            if u > top:
                return top, 0.0
            if u < bottom:
                return bottom, 0.0
            return u, 1.0
        middle = (top + bottom) / 2
        half = (top - bottom) / 2
        t = math.tanh((u - middle) / half)
        return middle + half * t, 1.0 - t * t

    def stamp_common(self, system, admittance):
        p, n, o = self.index[:3]
        system.conductance(p, n, 1.0 / self.model["rin"])
        if self.has_rout:
            system.conductance(self.drive, o, 1.0 / self.model["rout"])
        system.voltage_branch(self.drive, -1, self.branch)
        if self.has_pole:
            q = self.pole
            system.add(q, q, 1.0 + admittance)
            system.add(q, p, -self.gain)
            system.add(q, n, self.gain)

    def stamp_gain(self, system, slope):
        # row of the output: v_drive - slope * u = constant
        p, n = self.index[0], self.index[1]
        k = self.branch
        if self.has_pole:
            system.add(k, self.pole, -slope)
        else:
            system.add(k, p, -slope * self.gain)
            system.add(k, n, slope * self.gain)

    def control(self, ctx):
        if self.has_pole:
            return ctx.voltage(self.pole)
        return self.gain * (ctx.voltage(self.index[0]) - ctx.voltage(self.index[1]))

    def stamp(self, system, ctx):
        admittance = 0.0
        if self.has_pole and ctx.integrator is not None:
            a0, rest = self.state.companion(ctx.integrator)
            admittance = self.pole_cap * a0
            system.add_rhs(self.pole, -self.pole_cap * rest)
        self.stamp_common(system, admittance)
        u = self.control(ctx)
        out, slope = self.clip(u)
        self.slope = slope
        self.stamp_gain(system, slope)
        system.add_rhs(self.branch, out - slope * u)

    def stamp_ac(self, system, omega):
        admittance = 1j * omega * self.pole_cap if self.has_pole else 0.0
        self.stamp_common(system, admittance)
        self.stamp_gain(system, self.slope)

    def start_transient(self, x, initial):
        if self.has_pole:
            self.state.reset(x[self.pole])

    def accept(self, x, ctx):
        if self.has_pole and ctx.integrator is not None:
            self.state.update(x[self.pole], ctx.integrator)

    def links(self):
        return [(self.nodes[0], self.nodes[1]), (self.nodes[2], "0")]

    def voltage_links(self):
        return [] if self.has_rout else [(self.nodes[2], "0")]

    def current(self, x):
        # current that comes out of the output pin
        return -x[self.branch]

    def power(self, x):
        p, n, o = (node_value(x, i) for i in self.index[:3])
        drive = node_value(x, self.drive)
        used = (p - n) ** 2 / self.model["rin"] + drive * x[self.branch]
        if self.has_rout:
            used += (drive - o) ** 2 / self.model["rout"]
        return used

    def value_text(self):
        return f"model {self.model.name}"
