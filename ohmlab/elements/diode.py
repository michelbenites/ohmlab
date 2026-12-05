import math

import numpy as np

from ..integration import StateVar
from ..models import default_model
from ..options import CELSIUS_ZERO, CHARGE
from .base import Element, node_value, read_area, read_model

EXP_LIMIT = 80.0


def safe_exp(arg):
    # linear above the limit, so big voltages do not overflow
    if arg > EXP_LIMIT:
        base = math.exp(EXP_LIMIT)
        return base * (1.0 + arg - EXP_LIMIT), base
    value = math.exp(arg)
    return value, value


def limit_junction(v_new, v_old, nvt, v_crit):
    # same idea as pnjlim in spice: do not let the exponent jump too far
    if v_new > v_crit and abs(v_new - v_old) > 2 * nvt:
        if v_old > 0:
            arg = 1 + (v_new - v_old) / nvt
            return (v_old + nvt * math.log(arg) if arg > 0 else v_crit), True
        return nvt * math.log(v_new / nvt), True
    return v_new, False


def critical_voltage(nvt, current):
    return nvt * math.log(nvt / (math.sqrt(2) * current))


def depletion_charge(v, cjo, vj, m, fc):
    # returns charge and capacitance of the depletion layer
    if cjo == 0:
        return 0.0, 0.0
    if v < fc * vj:
        arg = 1 - v / vj
        return cjo * vj * (1 - arg ** (1 - m)) / (1 - m), cjo * arg ** (-m)
    # above fc*vj the capacitance goes on as a straight line
    f1 = vj * (1 - (1 - fc) ** (1 - m)) / (1 - m)
    f2 = (1 - fc) ** (1 + m)
    f3 = 1 - fc * (1 + m)
    start = fc * vj
    charge = cjo * (f1 + (f3 * (v - start) + m / (2 * vj) * (v * v - start * start)) / f2)
    return charge, cjo * (f3 + m * v / vj) / f2


def saturation_current(nominal, options, n, xti, eg):
    # is grows with temperature: (T/Tnom)^(xti/n) * exp((T/Tnom - 1) * eg / (n vt))
    ratio = (options.temp + CELSIUS_ZERO) / (options.tnom + CELSIUS_ZERO)
    return nominal * ratio ** (xti / n) * math.exp((ratio - 1) * eg / (n * options.thermal_voltage))


def forward_current(sat_current, nvt, v):
    # shockley current and its slope
    grow, slope = safe_exp(v / nvt)
    return sat_current * (grow - 1.0), sat_current * slope / nvt


def stamp_charge(system, state, integrator, a, b, charge, capacitance, v, sign=1.0):
    # i = dq/dt, linear around v: a0 * (q + c (v' - v)) + rest
    a0, rest = state.companion(integrator)
    system.conductance(a, b, a0 * capacitance)
    system.current(a, b, sign * (a0 * charge + rest - a0 * capacitance * v))


class Diode(Element):
    kind = "d"
    nonlinear = True

    def __init__(self, name, nodes, line, model, area=1.0):
        super().__init__(name, nodes, line)
        self.model = model
        self.area = area
        self.sat_current = model["is"] * area
        self.series_r = model["rs"] / area
        self.cjo = model["cjo"] * area
        self.internal_count = 1 if self.series_r > 0 else 0
        self.reactive = self.cjo > 0 or model["tt"] > 0
        self.v_last = 0.0
        self.g_small = 0.0
        self.c_small = 0.0
        self.state = StateVar()
        self.nvt = 0.0
        self.gmin = 0.0

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(2)
        model = default_model("d")
        if not reader.at_end() and not reader.next_is_pair():
            model = read_model(reader, models, ("d",), "diode")
        return cls(reader.card.name, nodes, reader.card.line, model, read_area(reader, "diode"))

    def setup(self, options):
        super().setup(options)
        m = self.model
        self.nvt = m["n"] * options.thermal_voltage
        self.sat_current = saturation_current(m["is"] * self.area, options, m["n"], m["xti"], m["eg"])
        self.gmin = options.gmin

    @property
    def junction(self):
        anode = self.index[2] if self.internal_count else self.index[0]
        return anode, self.index[1]

    def evaluate(self, v):
        current, conductance = forward_current(self.sat_current, self.nvt, v)
        bv = self.model["bv"]
        if math.isfinite(bv):
            grow, slope = safe_exp(-(v + bv) / self.nvt)
            ibv = self.model["ibv"]
            current -= ibv * grow
            conductance += ibv * slope / self.nvt
        return current + self.gmin * v, conductance + self.gmin

    def charge(self, v, current, conductance):
        m = self.model
        charge, capacitance = depletion_charge(v, self.cjo, m["vj"], m["m"], m["fc"])
        return charge + m["tt"] * current, capacitance + m["tt"] * conductance

    def limit(self, v):
        v_crit = critical_voltage(self.nvt, self.sat_current)
        v, forward = limit_junction(v, self.v_last, self.nvt, v_crit)
        bv = self.model["bv"]
        if not math.isfinite(bv) or v > 0:
            return v, forward
        v_crit = critical_voltage(self.nvt, self.model["ibv"])
        reverse, limited = limit_junction(-(v + bv), -(self.v_last + bv), self.nvt, v_crit)
        return -reverse - bv, forward or limited

    def stamp(self, system, ctx):
        anode, cathode = self.junction
        v, limited = self.limit(ctx.voltage(anode) - ctx.voltage(cathode))
        if limited:
            ctx.limited = True
        current, conductance = self.evaluate(v)
        self.v_last = v
        self.g_small = conductance
        system.conductance(anode, cathode, conductance)
        system.current(anode, cathode, current - conductance * v)
        if self.series_r > 0:
            system.conductance(self.index[0], anode, 1.0 / self.series_r)
        if not self.reactive:
            return
        charge, capacitance = self.charge(v, current, conductance)
        self.c_small = capacitance
        if ctx.integrator is not None:
            stamp_charge(system, self.state, ctx.integrator, anode, cathode, charge, capacitance, v)

    def stamp_ac(self, system, omega):
        anode, cathode = self.junction
        system.conductance(anode, cathode, self.g_small + 1j * omega * self.c_small)
        if self.series_r > 0:
            system.conductance(self.index[0], anode, 1.0 / self.series_r)

    def junction_voltage(self, x):
        anode, cathode = self.junction
        return node_value(x, anode) - node_value(x, cathode)

    def charge_at(self, x):
        v = self.junction_voltage(x)
        return self.charge(v, *self.evaluate(v))[0]

    def start_transient(self, x, initial):
        if self.reactive:
            self.state.reset(self.charge_at(x))

    def accept(self, x, ctx):
        if self.reactive and ctx.integrator is not None:
            self.state.update(self.charge_at(x), ctx.integrator)

    def current(self, x):
        if np.iscomplexobj(x):
            return None
        return self.evaluate(self.junction_voltage(x))[0]

    def operating_info(self, x):
        v = self.junction_voltage(x)
        current, conductance = self.evaluate(v)
        return {"id": current, "vd": v, "gd": conductance, "cd": self.charge(v, current, conductance)[1]}

    def noise_sources(self, x):
        anode, cathode = self.junction
        sources = [(f"{self.name} shot", anode, cathode, 2 * CHARGE * abs(self.current(x)))]
        if self.series_r > 0:
            sources.append((f"{self.name} rs", self.index[0], anode, 4 * self.kt / self.series_r))
        return sources

    def value_text(self):
        return f"model {self.model.name}"
