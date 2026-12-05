import math

import pytest

from helpers import netlist, op_values, prepared, result_of, simulate
from ohmlab.errors import NetlistError

DIODE_MODEL = ".model dd d is=1e-14"


def error_of(*lines):
    with pytest.raises(NetlistError) as info:
        simulate(*lines, ".op")
    return str(info.value)


# passive parts

def test_resistor_temperature_and_tolerance():
    value = op_values("V1 a 0 1", "R1 a 0 1k tc1=0.01 tc2=1e-4", ".temp 77", ".op")("i(r1)")
    # r = 1k * (1 + 0.01 * 50 + 1e-4 * 2500)
    assert value == pytest.approx(1 / (1000 * 1.75))
    assert "tol must be from 0 to below 1" in error_of("V1 a 0 1", "R1 a 0 1k tol=1")
    assert "can not be zero ohm" in error_of("V1 a 0 1", "R1 a 0 0")
    assert "is zero ohm at 127 C" in error_of("V1 a 0 1", "R1 a 0 1k tc1=-0.01", ".temp 127")


def test_capacitor_and_inductor_values():
    assert "capacitor 'c1' must be above zero" in error_of("V1 a 0 1", "R1 a 0 1", "C1 a 0 0")
    assert "inductor 'l1' must be above zero" in error_of("V1 a 0 1", "R1 a 0 1", "L1 a 0 -1m")
    tol = prepared("V1 a 0 1", "R1 a b 1", "C1 a 0 1u tol=0.2", "L1 b 0 1m tol=0.5", ".op").circuit
    tol.by_name["c1"].move(1)
    tol.by_name["l1"].move(-1)
    assert tol.by_name["c1"].capacitance == pytest.approx(1.2e-6)
    assert tol.by_name["l1"].inductance == pytest.approx(0.5e-3)


def test_capacitor_current_in_every_analysis():
    tran = result_of(simulate("V1 a 0 sin(0 1 1k)", "C1 a 0 1u", ".tran 2u 1m"), "tran")
    # i = c dv/dt, at t = 0 the slope is 2 pi f
    assert tran.value_at("i(c1)", 0.0) == pytest.approx(1e-6 * 2 * math.pi * 1000, rel=1e-2)
    ac = result_of(simulate("V1 a 0 ac 1", "C1 a 0 1u", ".ac list 1k"), "ac")
    assert ac.value_at("i(c1)", 1000) == pytest.approx(2 * math.pi * 1000 * 1e-6, rel=1e-6)


def test_inductor_dc_is_a_short():
    value = op_values("V1 a 0 1", "R1 a b 1k", "L1 b 0 1m", ".op")
    assert value("v(b)") == pytest.approx(0, abs=1e-12)
    assert value("i(l1)") == pytest.approx(1e-3)


def test_mutual_inductance():
    lines = ("V1 a 0 sin(0 1 1k)", "R1 a p 1m", "L1 p 0 10m", "L2 s 0 2.5m", "K1 l1 l2 1", "R2 s 0 1k",
             ".tran 2u 2m")
    tran = result_of(simulate(*lines), "tran")
    # turns ratio sqrt(l2 / l1) = 0.5
    assert max(tran.signal("v(s)")) == pytest.approx(0.5, rel=1e-2)
    assert "couples 'l1' with itself" in error_of("L1 a 0 1m", "R1 a 0 1", "K1 l1 l1 0.5")
    assert "coupling factor must be above 0" in error_of("L1 a 0 1m", "L2 b 0 1m", "R1 a b 1", "K1 l1 l2 1.5")
    assert "can only couple inductors, 'r1' is not one" in error_of("L1 a 0 1m", "R1 a 0 1", "K1 l1 r1 0.5")
    assert "element 'l9' used by 'k1' is not defined" in error_of("L1 a 0 1m", "R1 a 0 1", "K1 l1 l9 0.5")


# sources

def test_source_forms():
    p = prepared("V1 a 0 dc 2 ac 1 90 sin(0 1 1k)", "V2 b 0 3", "V3 c 0 pulse(1 2 1m)", "I1 0 d ac 2", "R1 a 0 1",
                 "R2 b 0 1", "R3 c 0 1", "R4 d 0 1", ".op")
    v1 = p.circuit.by_name["v1"]
    assert (v1.dc, v1.ac_mag, v1.ac_phase) == (2.0, 1.0, 90.0)
    assert v1.value_text() == "dc 2 V, ac 1 V 90 deg, sin"
    assert p.circuit.by_name["v2"].level(None) == 3.0
    assert p.circuit.by_name["v3"].level(None) == 1.0
    assert p.circuit.by_name["i1"].value_text() == "dc 0 A, ac 2 A 0 deg"
    assert v1.phasor() == pytest.approx(1j)


def test_source_errors():
    assert "has more than one waveform" in error_of("V1 a 0 sin(0 1 1k) pulse(0 1)", "R1 a 0 1")
    assert "unexpected 'junk' in source 'v1'" in error_of("V1 a 0 junk", "R1 a 0 1")
    assert "sin needs 3 to 6 values" in error_of("V1 a 0 sin(0 1)", "R1 a 0 1")


def test_pwl_file(workdir):
    (workdir / "w.csv").write_text("time,value\n0,0\n1m,5\n# note\n2m 5\n")
    text, loader = netlist("V1 a 0 pwl file=w.csv", "R1 a 0 1k", ".tran 0.5m 2m"), (
        lambda name, line: (workdir / name).read_text())
    from ohmlab.runner import run_all
    tran = result_of(run_all(text, loader=loader), "tran")
    assert tran.value_at("v(a)", 0.5e-3) == pytest.approx(2.5)
    (workdir / "bad.csv").write_text("0 0\n1m\n")
    with pytest.raises(NetlistError, match="need time and value, found 1 numbers"):
        run_all(netlist("V1 a 0 pwl file=bad.csv", "R1 a 0 1", ".op"), loader=loader)
    (workdir / "bad.csv").write_text("0 0\n1m x\n")
    with pytest.raises(NetlistError, match="bad number in '1m x'"):
        run_all(netlist("V1 a 0 pwl file=bad.csv", "R1 a 0 1", ".op"), loader=loader)
    (workdir / "bad.csv").write_text("only,words\n")
    with pytest.raises(NetlistError, match="has no time and value pairs"):
        run_all(netlist("V1 a 0 pwl file=bad.csv", "R1 a 0 1", ".op"), loader=loader)
    with pytest.raises(NetlistError, match="pwl needs \\(t1 v1 t2 v2 ...\\) or file=name"):
        run_all(netlist("V1 a 0 pwl name=w.csv", "R1 a 0 1", ".op"), loader=loader)
    with pytest.raises(NetlistError, match="only works when the netlist is a file"):
        simulate("V1 a 0 pwl file=w.csv", "R1 a 0 1", ".op")


# controlled sources

def test_controlled_sources():
    value = op_values(
        "V1 a 0 2", "R0 a 0 1k", "E1 e 0 a 0 3", "Re e 0 1k", "G1 0 g a 0 1m", "Rg g 0 1k",
        "F1 0 f v1 -2", "Rf f 0 1k", "H1 h 0 v1 500", "Rh h 0 1k", ".op",
    )
    i_v1 = -2e-3
    assert value("v(e)") == pytest.approx(6)
    assert value("v(g)") == pytest.approx(2)
    assert value("v(f)") == pytest.approx(-2 * i_v1 * 1000)
    assert value("v(h)") == pytest.approx(500 * i_v1)
    assert prepared("V1 a 0 2", "R0 a 0 1k", "E1 e 0 a 0 3", "Re e 0 1k", ".op").circuit.by_name["e1"].value_text() == "gain 3"


# behavioral sources

def test_behavioral_sources():
    value = op_values("V1 a 0 3", "R1 a 0 1k", "B1 b 0 v={v(a)*v(a)}", "R2 b 0 1k",
                      "B2 0 c i={v(a)/1k}", "R3 c 0 1k", ".op")
    assert value("v(b)") == pytest.approx(9)
    assert value("v(c)") == pytest.approx(3)
    assert value("i(b1)") == pytest.approx(-9e-3)
    tran = result_of(simulate("B1 a 0 v={sin(2*pi*1k*time)}", "R1 a 0 1k", ".tran 1u 1m"), "tran")
    assert tran.value_at("v(a)", 0.25e-3) == pytest.approx(1, abs=1e-3)
    assert tran.value_at("i(b1)", 0.25e-3) == pytest.approx(-1e-3, abs=1e-5)


def test_behavioral_errors():
    assert "needs v={expression} or i={expression}" in error_of("B1 a 0 5", "R1 a 0 1")
    assert "unknown parameter 'k' in 'b1'" in error_of("B1 a 0 v={k*2}", "R1 a 0 1")
    assert "unknown node 'zz' in 'b1'" in error_of("B1 a 0 v={v(zz)}", "R1 a 0 1")
    assert "element 'v9' used by 'b1' is not defined" in error_of("B1 a 0 v={i(v9)}", "R1 a 0 1")


def test_behavioral_in_subcircuit_uses_inside_names():
    lines = (".subckt dbl in out", "B1 out 0 v={v(in)*2}", "R1 out 0 1k", ".ends", "V1 a 0 1", "X1 a b dbl", ".op")
    assert op_values(*lines)("v(b)") == pytest.approx(2)


def test_behavioral_ac_uses_slope():
    lines = ("V1 a 0 2 ac 1", "B1 b 0 v={v(a)*v(a)}", "R1 b 0 1k", ".ac list 1k")
    # d(v^2)/dv at 2 V is 4
    assert result_of(simulate(*lines), "ac").value_at("vm(b)", 1000) == pytest.approx(4)


# diode

def test_diode_forward_voltage_and_temperature():
    value = op_values("I1 0 a 1m", "D1 a 0 dd", DIODE_MODEL, ".op")
    assert value("v(a)") == pytest.approx(0.025865 * math.log(1e-3 / 1e-14), rel=1e-3)
    hot = op_values("I1 0 a 1m", "D1 a 0 dd", DIODE_MODEL, ".temp 127", ".op")("v(a)")
    assert hot < value("v(a)")


def test_diode_series_resistance_and_area():
    plain = op_values("I1 0 a 1m", "D1 a 0 dd", DIODE_MODEL, ".op")("v(a)")
    with_rs = op_values("I1 0 a 1m", "D1 a 0 dd", ".model dd d is=1e-14 rs=100", ".op")("v(a)")
    assert with_rs == pytest.approx(plain + 0.1, abs=2e-3)
    big = op_values("I1 0 a 1m", "D1 a 0 dd area=10", DIODE_MODEL, ".op")("v(a)")
    assert big == pytest.approx(plain - 0.025865 * math.log(10), abs=1e-3)
    assert "diode area must be above zero" in error_of("D1 a 0 dd area=0", "R1 a 0 1", DIODE_MODEL)


def test_diode_breakdown():
    value = op_values("V1 0 a 10", "R1 a b 1k", "D1 b 0 dz", ".model dz d bv=5.1", ".op")
    assert value("v(b)") == pytest.approx(-5.1 - 0.0, abs=0.35)


def test_diode_capacitance_slows_switching():
    lines = ("V1 a 0 pulse(0 1 0 1n 1n 1 2)", "R1 a b 1k", "D1 b 0 dd", ".model dd d cjo=1n tt=1u",
             ".tran 0.1u 5u")
    tran = result_of(simulate(*lines), "tran")
    assert tran.value_at("v(b)", 0.5e-6) < tran.value_at("v(b)", 5e-6)


def test_model_lookup_errors():
    assert "diode model 'xx' is not defined" in error_of("D1 a 0 xx", "R1 a 0 1")
    assert "did you mean 'dd'" in error_of("D1 a 0 ddd", "R1 a 0 1", DIODE_MODEL)


# transistors

def test_bjt_active_region():
    lines = ("Vcc c 0 10", "Vb b 0 0.7", "Q1 c b 0 qq", ".model qq npn is=1e-14 bf=100", ".op")
    value = op_values(*lines)
    ic = 1e-14 * math.exp(0.7 / 0.025865)
    assert -value("i(vcc)") == pytest.approx(ic, rel=2e-2)
    assert -value("i(vb)") == pytest.approx(ic / 100, rel=2e-2)


def test_bjt_pnp_and_early_effect():
    pnp = op_values("Vcc c 0 -10", "Vb b 0 -0.7", "Q1 c b 0 qq", ".model qq pnp is=1e-14 bf=100", ".op")
    assert pnp("i(vcc)") > 0
    low = op_values("Vcc c 0 2", "Vb b 0 0.65", "Q1 c b 0 qq", ".model qq npn is=1e-14 vaf=50", ".op")("i(vcc)")
    high = op_values("Vcc c 0 10", "Vb b 0 0.65", "Q1 c b 0 qq", ".model qq npn is=1e-14 vaf=50", ".op")("i(vcc)")
    assert abs(high) > abs(low)
    assert "bjt area must be above zero" in error_of("Q1 a b 0 qq area=0", "R1 a 0 1", "R2 b 0 1", ".model qq npn")


def test_bjt_amplifier_gain():
    lines = ("Vcc cc 0 12", "Rc cc c 4.7k", "Rb cc b 1meg", "Q1 c b 0 qq", ".model qq npn is=1e-14 bf=100",
             "Vin in 0 ac 1", "Cin in b 10u", ".ac list 1k")
    ac = result_of(simulate(*lines), "ac")
    op = result_of(simulate(*lines[:-1], ".op"), "op")
    gm = abs(op.value_at("i(rc)")) / 0.025865
    assert ac.value_at("vm(c)", 1000) == pytest.approx(gm * 4.7e3, rel=0.1)


def test_mosfet_regions():
    sat = op_values("Vd d 0 5", "Vg g 0 1.7", "M1 d g 0 0 nm w=2u l=1u", ".model nm nmos kp=1e-3", ".op")
    # id = kp / 2 * w / l * (vgs - vt)^2 = 0.5e-3 * 2 * 1
    assert -sat("i(vd)") == pytest.approx(1e-3, rel=1e-3)
    triode = op_values("Vd d 0 0.1", "Vg g 0 1.7", "M1 d g 0 0 nm", ".model nm nmos kp=1e-3", ".op")
    assert -triode("i(vd)") == pytest.approx(1e-3 * (1.0 * 0.1 - 0.005), rel=1e-3)
    cutoff = op_values("Vd d 0 5", "Vg g 0 0.2", "M1 d g 0 0 nm", ".model nm nmos", ".op")
    assert cutoff("i(vd)") == pytest.approx(0, abs=1e-9)


def test_pmos_and_swapped_terminals():
    pmos = op_values("Vd d 0 -5", "Vg g 0 -1.7", "M1 d g 0 0 pm w=2u l=1u", ".model pm pmos kp=1e-3", ".op")
    assert abs(pmos("i(vd)")) == pytest.approx(1e-3, rel=1e-3)
    swapped = op_values("Vd d 0 -2", "Vg g 0 1.7", "M1 d g 0 0 nm", ".model nm nmos kp=1e-3", ".op")
    assert swapped("i(vd)") > 0
    assert "mosfet w and l must be above zero" in error_of("M1 d g 0 0 nm w=0", "R1 d 0 1", ".model nm nmos")


def test_mosfet_gate_capacitance_and_body_effect():
    lines = ("V1 a 0 pulse(0 3 0 1n 1n 1 2)", "R1 a g 10k", "M1 d g 0 0 nm", "R2 d 0 1k",
             ".model nm nmos kp=1e-3 cgso=1n cgdo=1n", ".tran 0.1u 20u")
    tran = result_of(simulate(*lines), "tran")
    assert tran.value_at("v(g)", 1e-6) < tran.value_at("v(g)", 20e-6)
    plain = op_values("Vd d 0 5", "Vg g 0 1.7", "Vb b 0 -1", "M1 d g 0 b nm", ".model nm nmos kp=1e-3 gamma=0.5", ".op")
    assert abs(plain("i(vd)")) < 1e-3


# switches

def test_voltage_switch_with_hysteresis():
    lines = ("Vc c 0 pwl(0 0 1m 2 2m 0)", "V1 a 0 1", "R1 a b 100", "S1 b 0 c 0 sw1",
             ".model sw1 sw ron=1 roff=1e6 vt=1 vh=0.2", ".tran 10u 2m")
    tran = result_of(simulate(*lines), "tran")
    on = tran.signal("v(b)") < 0.05
    first, last = tran.sweep[on][0], tran.sweep[on][-1]
    # turns on above 1.2 V (0.6 ms), turns off below 0.8 V (1.6 ms)
    assert first == pytest.approx(0.6e-3, abs=3e-5)
    assert last == pytest.approx(1.6e-3, abs=3e-5)


def test_current_switch():
    lines = ("V1 a 0 1", "Vs s 0 pwl(0 0 1m 2)", "Rs s 0 1k", "R1 a b 100", "W1 b 0 vs cm",
             ".model cm csw ron=1 roff=1e6 it=-1m", ".tran 10u 1m")
    tran = result_of(simulate(*lines), "tran")
    # i(vs) is negative and goes from 0 to -2 mA, the switch is on first and off at the end
    assert tran.signal("v(b)")[0] < 0.05
    assert tran.signal("v(b)")[-1] > 0.9
    assert prepared(*lines[:-1], ".op").circuit.by_name["w1"].value_text() == "model cm, off, sense i(vs)"


def test_switch_op_and_text():
    p = prepared("V1 a 0 2", "R1 a b 100", "S1 b 0 a 0 sw1", ".model sw1 sw vt=1", ".op")
    assert p.circuit.by_name["s1"].value_text() == "model sw1, off"


# op-amp and transmission line

def test_opamp_inverting_amplifier():
    value = op_values("V1 in 0 1", "R1 in n 1k", "R2 n out 10k", "U1 0 n out", ".op")
    assert value("v(out)") == pytest.approx(-10, rel=1e-3)


def test_opamp_limits_and_poles():
    value = op_values("V1 in 0 1", "R1 in n 1k", "R2 n out 10k", "U1 0 n out opm",
                      ".model opm opamp gain=1e5 vpos=5 vneg=-5", ".op")
    assert value("v(out)") == pytest.approx(-5, abs=0.05)
    lines = ("V1 in 0 ac 1", "U1 in n out opm", "R1 n out 1k", "R2 n 0 1k", "Rl out 0 10k",
             ".model opm opamp gain=1e5 gbw=1meg rout=100", ".ac list 10k")
    # follower with gain 2: closed loop gain 2 until gbw / 2 = 500 kHz
    assert result_of(simulate(*lines), "ac").value_at("vm(out)", 10000) == pytest.approx(2, rel=2e-2)
    assert "op-amp 'u1' output can not be ground" in error_of("U1 a b 0", "R1 a 0 1", "R2 b 0 1")


def test_transmission_line_delay():
    lines = ("V1 a 0 pulse(0 1 0 0.1n 0.1n 1)", "Rs a b 50", "T1 b 0 c 0 z0=50 td=5n", "Rl c 0 50",
             ".tran 0.1n 20n", ".measure tran t_in when v(b)=0.25", ".measure tran t_out when v(c)=0.25")
    found = {m.name: m.value for m in simulate(*lines).measures}
    assert found["t_out"] - found["t_in"] == pytest.approx(5e-9, abs=0.3e-9)
    assert result_of(simulate(*lines), "tran").value_at("v(c)", 15e-9) == pytest.approx(0.5, abs=0.02)
    assert "needs z0=... and td=..." in error_of("T1 a 0 b 0", "R1 a 0 1", "R2 b 0 1")
    assert "z0 and td must be above zero" in error_of("T1 a 0 b 0 z0=0 td=1n", "R1 a 0 1", "R2 b 0 1")
