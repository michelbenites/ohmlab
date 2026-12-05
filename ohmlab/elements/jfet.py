import numpy as np

from ..integration import StateVar
from ..options import CELSIUS_ZERO, CHARGE
from .base import Element, node_value, read_area, read_model
from .diode import (
    critical_voltage, depletion_charge, forward_current, limit_junction, saturation_current,
    stamp_charge,
)
from .mosfet import DRAIN_STEP, GATE_STEP, clamp_change

# the gate junctions of a jfet have a square root grading
GRADING = 0.5


class Jfet(Element):
    kind = "j"
    node_count = 3
    nonlinear = True

    def __init__(self, name, nodes, line, model, area=1.0):
        super().__init__(name, nodes, line)
        self.model = model
        self.area = area
        self.polarity = 1.0 if model.kind == "njf" else -1.0
        self.reactive = model["cgs"] > 0 or model["cgd"] > 0
        self.states = (StateVar(), StateVar())
        self.caps = (0.0, 0.0)
        self.v_gs = 0.0
        self.v_gd = 0.0
        # gm, gds, mode, gate-source and gate-drain conductance from the last stamp
        self.small = (0.0, 0.0, 1, 0.0, 0.0)
        self.beta = 0.0
        self.threshold = 0.0
        self.sat_current = 0.0
        self.nvt = 0.0
        self.gmin = 0.0

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(3)
        model = read_model(reader, models, ("njf", "pjf"), "jfet")
        return cls(reader.card.name, nodes, reader.card.line, model, read_area(reader, "jfet"))

    def setup(self, options):
        super().setup(options)
        m = self.model
        ratio = (options.temp + CELSIUS_ZERO) / (options.tnom + CELSIUS_ZERO)
        self.beta = m["beta"] * self.area * ratio ** m["bex"]
        # the threshold is kept in the n-channel frame, so pinch-off is below zero
        self.threshold = self.polarity * (m["vto"] + m["vtotc"] * (options.temp - options.tnom))
        self.nvt = m["n"] * options.thermal_voltage
        self.sat_current = saturation_current(m["is"] * self.area, options, m["n"], m["xti"], m["eg"])
        self.gmin = options.gmin

    def frame_voltages(self, x):
        d, g, s = (node_value(x, i) for i in self.index)
        return self.polarity * (g - s), self.polarity * (g - d)

    def junction(self, v):
        current, conductance = forward_current(self.sat_current, self.nvt, v)
        return current + self.gmin * v, conductance + self.gmin

    def evaluate_channel(self, v_gs, v_ds):
        # square law channel, beta is idss / vto^2; drain and source swap when v_ds < 0
        mode = 1
        if v_ds < 0:
            mode = -1
            v_gs, v_ds = v_gs - v_ds, -v_ds
        frame = (v_gs, v_ds)
        overdrive = v_gs - self.threshold
        if overdrive <= 0:
            return 0.0, 0.0, 0.0, mode, frame
        lam = self.model["lambda"]
        length_mod = 1 + lam * v_ds
        if v_ds < overdrive:
            core = v_ds * (2 * overdrive - v_ds)
            current = self.beta * core * length_mod
            gm = 2 * self.beta * v_ds * length_mod
            gds = 2 * self.beta * (overdrive - v_ds) * length_mod + self.beta * core * lam
        else:
            current = self.beta * overdrive ** 2 * length_mod
            gm = 2 * self.beta * overdrive * length_mod
            gds = self.beta * overdrive ** 2 * lam
        return current, gm, gds, mode, frame

    def channel_nodes(self, mode):
        d, _, s = self.index
        return (d, s) if mode == 1 else (s, d)

    def limit(self, v_gs, v_gd):
        crit = critical_voltage(self.nvt, self.sat_current)
        v_gs, limited_gs = limit_junction(v_gs, self.v_gs, self.nvt, crit)
        v_gd, limited_gd = limit_junction(v_gd, self.v_gd, self.nvt, crit)
        v_gs, moved_gs = clamp_change(v_gs, self.v_gs, GATE_STEP)
        v_gd, moved_gd = clamp_change(v_gd, self.v_gd, DRAIN_STEP)
        return v_gs, v_gd, limited_gs or limited_gd or moved_gs or moved_gd

    def stamp_small(self, system):
        gm, gds, mode, g_gs, g_gd = self.small
        d, g, s = self.index
        drain, source = self.channel_nodes(mode)
        system.transconductance(drain, source, g, source, gm)
        system.conductance(drain, source, gds)
        system.conductance(g, s, g_gs)
        system.conductance(g, d, g_gd)

    def stamp(self, system, ctx):
        v_gs, v_gd, limited = self.limit(*self.frame_voltages(ctx.x))
        if limited:
            ctx.limited = True
        self.v_gs, self.v_gd = v_gs, v_gd
        i_gs, g_gs = self.junction(v_gs)
        i_gd, g_gd = self.junction(v_gd)
        current, gm, gds, mode, (f_gs, f_ds) = self.evaluate_channel(v_gs, v_gs - v_gd)
        self.small = (gm, gds, mode, g_gs, g_gd)
        self.stamp_small(system)
        p = self.polarity
        d, g, s = self.index
        system.current(*self.channel_nodes(mode), p * (current - gm * f_gs - gds * f_ds))
        system.current(g, s, p * (i_gs - g_gs * v_gs))
        system.current(g, d, p * (i_gd - g_gd * v_gd))
        if self.reactive:
            self.stamp_charges(system, ctx, v_gs, v_gd)

    def charges(self, v_gs, v_gd):
        m = self.model
        return (
            depletion_charge(v_gs, m["cgs"] * self.area, m["pb"], GRADING, m["fc"]),
            depletion_charge(v_gd, m["cgd"] * self.area, m["pb"], GRADING, m["fc"]),
        )

    def stamp_charges(self, system, ctx, v_gs, v_gd):
        d, g, s = self.index
        (q_gs, c_gs), (q_gd, c_gd) = self.charges(v_gs, v_gd)
        self.caps = (c_gs, c_gd)
        if ctx.integrator is None:
            return
        for state, other, charge, cap, v in ((self.states[0], s, q_gs, c_gs, v_gs),
                                             (self.states[1], d, q_gd, c_gd, v_gd)):
            stamp_charge(system, state, ctx.integrator, g, other, charge, cap, v, self.polarity)

    def stamp_ac(self, system, omega):
        self.stamp_small(system)
        d, g, s = self.index
        system.conductance(g, s, 1j * omega * self.caps[0])
        system.conductance(g, d, 1j * omega * self.caps[1])

    def charge_values(self, x):
        (q_gs, _), (q_gd, _) = self.charges(*self.frame_voltages(x))
        return q_gs, q_gd

    def start_transient(self, x, initial):
        if self.reactive:
            for state, charge in zip(self.states, self.charge_values(x)):
                state.reset(charge)

    def accept(self, x, ctx):
        if self.reactive and ctx.integrator is not None:
            for state, charge in zip(self.states, self.charge_values(x)):
                state.update(charge, ctx.integrator)

    def terminal_currents(self, x):
        # current into the drain pin and into the gate pin
        v_gs, v_gd = self.frame_voltages(x)
        current, _, _, mode, _ = self.evaluate_channel(v_gs, v_gs - v_gd)
        p = self.polarity
        i_gs, i_gd = self.junction(v_gs)[0], self.junction(v_gd)[0]
        return p * (mode * current - i_gd), p * (i_gs + i_gd)

    def current(self, x):
        if np.iscomplexobj(x):
            return None
        return self.terminal_currents(x)[0]

    def power(self, x):
        d, g, s = (node_value(x, i) for i in self.index)
        i_d, i_g = self.terminal_currents(x)
        return (d - s) * i_d + (g - s) * i_g

    def operating_info(self, x):
        v_gs, v_gd = self.frame_voltages(x)
        _, gm, gds, _, (f_gs, f_ds) = self.evaluate_channel(v_gs, v_gs - v_gd)
        if f_gs <= self.threshold:
            region = "cutoff"
        else:
            region = "linear" if f_ds < f_gs - self.threshold else "saturation"
        i_d, i_g = self.terminal_currents(x)
        p = self.polarity
        return {
            "id": i_d, "ig": i_g, "vgs": p * v_gs, "vds": p * (v_gs - v_gd),
            "vto": p * self.threshold, "gm": gm, "gds": gds, "region": region,
        }

    def noise_sources(self, x):
        d, g, s = self.index
        v_gs, v_gd = self.frame_voltages(x)
        return [
            (f"{self.name} channel", d, s, 8 * self.kt * self.small[0] / 3),
            (f"{self.name} gate-source shot", g, s, 2 * CHARGE * abs(self.junction(v_gs)[0])),
            (f"{self.name} gate-drain shot", g, d, 2 * CHARGE * abs(self.junction(v_gd)[0])),
        ]

    def links(self):
        return [(self.nodes[0], self.nodes[2]), (self.nodes[1], self.nodes[2])]

    def value_text(self):
        return f"{self.model.kind} model {self.model.name}"
