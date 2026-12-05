import numpy as np

from ..integration import StateVar
from ..options import CHARGE
from .base import Element, node_value, read_area, read_model
from .diode import (
    critical_voltage, depletion_charge, limit_junction, safe_exp, saturation_current, stamp_charge,
)

# a junction above this voltage counts as on in the region report
ON_VOLTAGE = 0.4


class Bjt(Element):
    kind = "q"
    node_count = 3
    nonlinear = True

    def __init__(self, name, nodes, line, model, area=1.0):
        super().__init__(name, nodes, line)
        self.model = model
        self.polarity = 1.0 if model.kind == "npn" else -1.0
        self.area = area
        self.sat_current = model["is"] * area
        self.reactive = model["cje"] > 0 or model["cjc"] > 0 or model["tf"] > 0
        self.states = (StateVar(), StateVar())
        self.caps = (0.0, 0.0)
        self.v_be = 0.0
        self.v_bc = 0.0
        self.slopes = (0.0, 0.0, 0.0, 0.0)
        self.gmin = 0.0
        self.vt = 0.0

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(3)
        model = read_model(reader, models, ("npn", "pnp"), "bjt")
        return cls(reader.card.name, nodes, reader.card.line, model, read_area(reader, "bjt"))

    def setup(self, options):
        super().setup(options)
        self.vt = options.thermal_voltage
        m = self.model
        self.sat_current = saturation_current(m["is"] * self.area, options, 1.0, m["xti"], m["eg"])
        self.gmin = options.gmin

    def junction_voltages(self, x):
        c, b, e = self.index
        vb = node_value(x, b)
        return self.polarity * (vb - node_value(x, e)), self.polarity * (vb - node_value(x, c))

    def evaluate(self, v_be, v_bc):
        # ebers-moll transport model with early effect
        m = self.model
        nf, nr = m["nf"] * self.vt, m["nr"] * self.vt
        grow_f, slope_f = safe_exp(v_be / nf)
        grow_r, slope_r = safe_exp(v_bc / nr)
        i_f = self.sat_current * (grow_f - 1)
        i_r = self.sat_current * (grow_r - 1)
        g_f = self.sat_current * slope_f / nf
        g_r = self.sat_current * slope_r / nr
        early = 1 - v_bc / m["vaf"]
        transport = (i_f - i_r) * early
        i_c = transport - i_r / m["br"] - self.gmin * v_bc
        i_b = i_f / m["bf"] + i_r / m["br"] + self.gmin * (v_be + v_bc)
        gc_be = g_f * early
        gc_bc = -g_r * early - (i_f - i_r) / m["vaf"] - g_r / m["br"] - self.gmin
        gb_be = g_f / m["bf"] + self.gmin
        gb_bc = g_r / m["br"] + self.gmin
        return i_c, i_b, (gc_be, gc_bc, gb_be, gb_bc)

    def charges(self, v_be, v_bc):
        # base-emitter and base-collector charge with their capacitance
        m = self.model
        q_be, c_be = depletion_charge(v_be, m["cje"] * self.area, m["vje"], m["mje"], m["fc"])
        q_bc, c_bc = depletion_charge(v_bc, m["cjc"] * self.area, m["vjc"], m["mjc"], m["fc"])
        if m["tf"] > 0:
            nf = m["nf"] * self.vt
            grow, slope = safe_exp(v_be / nf)
            q_be += m["tf"] * self.sat_current * (grow - 1)
            c_be += m["tf"] * self.sat_current * slope / nf
        return (q_be, c_be), (q_bc, c_bc)

    def limit(self, v_be, v_bc):
        m = self.model
        nf, nr = m["nf"] * self.vt, m["nr"] * self.vt
        v_be, limited_be = limit_junction(v_be, self.v_be, nf, critical_voltage(nf, self.sat_current))
        v_bc, limited_bc = limit_junction(v_bc, self.v_bc, nr, critical_voltage(nr, self.sat_current))
        return v_be, v_bc, limited_be or limited_bc

    def stamp_slopes(self, system, slopes):
        c, b, e = self.index
        gc_be, gc_bc, gb_be, gb_bc = slopes
        # current into c is gc_be * v_be + gc_bc * v_bc, with v_be = vb - ve, v_bc = vb - vc
        for row, g_be, g_bc, sign in ((c, gc_be, gc_bc, 1.0), (b, gb_be, gb_bc, 1.0),
                                      (e, gc_be + gb_be, gc_bc + gb_bc, -1.0)):
            system.add(row, b, sign * (g_be + g_bc))
            system.add(row, e, -sign * g_be)
            system.add(row, c, -sign * g_bc)

    def stamp(self, system, ctx):
        v_be, v_bc = self.junction_voltages(ctx.x)
        v_be, v_bc, limited = self.limit(v_be, v_bc)
        if limited:
            ctx.limited = True
        self.v_be, self.v_bc = v_be, v_bc
        i_c, i_b, slopes = self.evaluate(v_be, v_bc)
        self.slopes = slopes
        self.stamp_slopes(system, slopes)
        gc_be, gc_bc, gb_be, gb_bc = slopes
        p = self.polarity
        ic_rest = p * (i_c - gc_be * v_be - gc_bc * v_bc)
        ib_rest = p * (i_b - gb_be * v_be - gb_bc * v_bc)
        c, b, e = self.index
        system.add_rhs(c, -ic_rest)
        system.add_rhs(b, -ib_rest)
        system.add_rhs(e, ic_rest + ib_rest)
        if self.reactive:
            self.stamp_charges(system, ctx, v_be, v_bc)

    def stamp_charges(self, system, ctx, v_be, v_bc):
        c, b, e = self.index
        (q_be, c_be), (q_bc, c_bc) = self.charges(v_be, v_bc)
        self.caps = (c_be, c_bc)
        if ctx.integrator is None:
            return
        for state, other, charge, cap, v in ((self.states[0], e, q_be, c_be, v_be),
                                             (self.states[1], c, q_bc, c_bc, v_bc)):
            stamp_charge(system, state, ctx.integrator, b, other, charge, cap, v, self.polarity)

    def stamp_ac(self, system, omega):
        self.stamp_slopes(system, self.slopes)
        c, b, e = self.index
        system.conductance(b, e, 1j * omega * self.caps[0])
        system.conductance(b, c, 1j * omega * self.caps[1])

    def charge_values(self, x):
        (q_be, _), (q_bc, _) = self.charges(*self.junction_voltages(x))
        return q_be, q_bc

    def start_transient(self, x, initial):
        for state, charge in zip(self.states, self.charge_values(x)):
            state.reset(charge)

    def accept(self, x, ctx):
        if self.reactive and ctx.integrator is not None:
            for state, charge in zip(self.states, self.charge_values(x)):
                state.update(charge, ctx.integrator)

    def terminal_currents(self, x):
        i_c, i_b, _ = self.evaluate(*self.junction_voltages(x))
        return self.polarity * i_c, self.polarity * i_b

    def current(self, x):
        # collector current, it goes into the collector pin
        if np.iscomplexobj(x):
            return None
        return self.terminal_currents(x)[0]

    def power(self, x):
        c, b, e = (node_value(x, i) for i in self.index)
        i_c, i_b = self.terminal_currents(x)
        return (c - e) * i_c + (b - e) * i_b

    def operating_info(self, x):
        v_be, v_bc = self.junction_voltages(x)
        i_c, i_b, (gc_be, _, gb_be, _) = self.evaluate(v_be, v_bc)
        on_be, on_bc = v_be > ON_VOLTAGE, v_bc > ON_VOLTAGE
        region = {(True, False): "active", (True, True): "saturation",
                  (False, True): "reverse", (False, False): "cutoff"}[(on_be, on_bc)]
        p = self.polarity
        return {
            "ic": p * i_c, "ib": p * i_b, "vbe": p * v_be, "vce": p * (v_be - v_bc),
            "beta": i_c / i_b if i_b else 0.0, "gm": gc_be, "rpi": 1 / gb_be, "region": region,
        }

    def noise_sources(self, x):
        c, b, e = self.index
        i_c, i_b = self.terminal_currents(x)
        return [
            (f"{self.name} collector shot", c, e, 2 * CHARGE * abs(i_c)),
            (f"{self.name} base shot", b, e, 2 * CHARGE * abs(i_b)),
        ]

    def links(self):
        return [(self.nodes[0], self.nodes[1]), (self.nodes[1], self.nodes[2])]

    def value_text(self):
        return f"{self.model.kind} model {self.model.name}"
