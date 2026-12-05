import math

import numpy as np

from ..integration import StateVar
from .base import Element, node_value, read_model

# biggest change of gate and drain voltage in one newton step
GATE_STEP = 1.0
DRAIN_STEP = 2.0


def clamp_change(new, old, limit):
    if abs(new - old) <= limit:
        return new, False
    return old + math.copysign(limit, new - old), True


class Mosfet(Element):
    kind = "m"
    node_count = 4
    nonlinear = True

    def __init__(self, name, nodes, line, model, width=1e-6, length=1e-6):
        super().__init__(name, nodes, line)
        self.model = model
        self.width = width
        self.length = length
        self.polarity = 1.0 if model.kind == "nmos" else -1.0
        self.beta = model["kp"] * width / length
        # overlap capacitance gate-source and gate-drain, they do not change with voltage
        self.overlap = (model["cgso"] * width, model["cgdo"] * width)
        self.reactive = any(c > 0 for c in self.overlap)
        self.states = (StateVar(), StateVar())
        self.v_gs = 0.0
        self.v_ds = 0.0
        self.small = (0.0, 0.0, 0.0, 1)
        self.gmin = 0.0

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(4)
        model = read_model(reader, models, ("nmos", "pmos"), "mosfet")
        size = reader.numeric_pairs(("w", "l"))
        width, length = size.get("w", 1e-6), size.get("l", 1e-6)
        if width <= 0 or length <= 0:
            raise reader.error("mosfet w and l must be above zero")
        return cls(reader.card.name, nodes, reader.card.line, model, width, length)

    def setup(self, options):
        super().setup(options)
        self.gmin = options.gmin

    def frame_voltages(self, x):
        d, g, s, b = (node_value(x, i) for i in self.index)
        p = self.polarity
        return p * (g - s), p * (d - s), p * (b - s)

    def evaluate(self, v_gs, v_ds, v_bs):
        # level 1 (shichman-hodges); drain and source swap when v_ds < 0
        mode = 1
        if v_ds < 0:
            mode = -1
            v_gs, v_ds, v_bs = v_gs - v_ds, -v_ds, v_bs - v_ds
        m = self.model
        root = math.sqrt(max(m["phi"] - v_bs, 1e-12))
        overdrive = v_gs - self.threshold(v_bs)
        frame = (v_gs, v_ds, v_bs)
        if overdrive <= 0:
            return 0.0, (0.0, 0.0, 0.0), mode, frame
        lam = m["lambda"]
        length_mod = 1 + lam * v_ds
        if v_ds < overdrive:
            core = overdrive * v_ds - v_ds * v_ds / 2
            current = self.beta * core * length_mod
            gm = self.beta * v_ds * length_mod
            gds = self.beta * (overdrive - v_ds) * length_mod + self.beta * core * lam
        else:
            current = self.beta / 2 * overdrive ** 2 * length_mod
            gm = self.beta * overdrive * length_mod
            gds = self.beta / 2 * overdrive ** 2 * lam
        gmbs = gm * m["gamma"] / (2 * root)
        return current, (gm, gds, gmbs), mode, frame

    def channel(self, mode):
        d, _, s, _ = self.index
        return (d, s) if mode == 1 else (s, d)

    def stamp_small(self, system):
        gm, gds, gmbs, mode = self.small
        drain, source = self.channel(mode)
        system.transconductance(drain, source, self.index[1], source, gm)
        system.conductance(drain, source, gds)
        system.transconductance(drain, source, self.index[3], source, gmbs)
        system.conductance(self.index[0], self.index[2], self.gmin)

    def stamp(self, system, ctx):
        v_gs, v_ds, v_bs = self.frame_voltages(ctx.x)
        v_gs, gate_limited = clamp_change(v_gs, self.v_gs, GATE_STEP)
        v_ds, drain_limited = clamp_change(v_ds, self.v_ds, DRAIN_STEP)
        if gate_limited or drain_limited:
            ctx.limited = True
        self.v_gs, self.v_ds = v_gs, v_ds
        current, (gm, gds, gmbs), mode, (f_gs, f_ds, f_bs) = self.evaluate(v_gs, v_ds, v_bs)
        self.small = (gm, gds, gmbs, mode)
        self.stamp_small(system)
        rest = self.polarity * (current - gm * f_gs - gds * f_ds - gmbs * f_bs)
        system.current(*self.channel(mode), rest)
        if self.reactive and ctx.integrator is not None:
            for state, cap, other in zip(self.states, self.overlap, self.gate_pairs()):
                a0, past = state.companion(ctx.integrator)
                system.conductance(self.index[1], other, cap * a0)
                system.current(self.index[1], other, cap * past)

    def gate_pairs(self):
        # the other pin of the gate-source and the gate-drain capacitance
        return self.index[2], self.index[0]

    def gate_voltages(self, x):
        gate = node_value(x, self.index[1])
        return [gate - node_value(x, other) for other in self.gate_pairs()]

    def stamp_ac(self, system, omega):
        self.stamp_small(system)
        for cap, other in zip(self.overlap, self.gate_pairs()):
            system.conductance(self.index[1], other, 1j * omega * cap)

    def start_transient(self, x, initial):
        for state, v in zip(self.states, self.gate_voltages(x)):
            state.reset(v)

    def accept(self, x, ctx):
        if self.reactive and ctx.integrator is not None:
            for state, v in zip(self.states, self.gate_voltages(x)):
                state.update(v, ctx.integrator)

    def current(self, x):
        # drain current, it goes into the drain pin
        if np.iscomplexobj(x):
            return None
        current, _, mode, _ = self.evaluate(*self.frame_voltages(x))
        return self.polarity * mode * current

    def power(self, x):
        d, _, s, _ = (node_value(x, i) for i in self.index)
        return (d - s) * self.current(x)

    def threshold(self, v_bs):
        m = self.model
        root = math.sqrt(max(m["phi"] - v_bs, 1e-12))
        return self.polarity * m["vto"] + m["gamma"] * (root - math.sqrt(m["phi"]))

    def operating_info(self, x):
        current, (gm, gds, _), mode, (v_gs, v_ds, v_bs) = self.evaluate(*self.frame_voltages(x))
        v_th = self.threshold(v_bs)
        if v_gs <= v_th:
            region = "cutoff"
        else:
            region = "linear" if v_ds < v_gs - v_th else "saturation"
        p = self.polarity
        return {
            "id": p * mode * current, "vgs": p * v_gs, "vds": p * v_ds,
            "vth": p * v_th, "gm": gm, "gds": gds, "region": region,
        }

    def noise_sources(self, x):
        gm = self.small[0]
        d, _, s, _ = self.index
        return [(f"{self.name} channel", d, s, 8 * self.kt * gm / 3)]

    def links(self):
        return [(self.nodes[0], self.nodes[2])]

    def value_text(self):
        return f"{self.model.kind} model {self.model.name}, w/l = {self.width / self.length:g}"
