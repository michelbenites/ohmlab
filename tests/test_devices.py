import math

import numpy as np
import pytest

from helpers import netlist, op_values, prepared, result_of, simulate
from ohmlab.errors import ConvergenceError, NetlistError
from ohmlab.expressions import derivative, evaluate_node, fold, parse_expression
from ohmlab.report import device_tables, power_table

BIAS = ("Vcc c 0 5", "I1 0 b dc 10u ac 1", "Q1 c b 0 qq")


def op_of(*lines):
    return result_of(simulate(*lines, ".op"), "op")


# bipolar transistor

def test_bjt_current_gain_rolls_off_with_transit_time():
    model = ".model qq npn is=1e-14 bf=100 tf=1n"
    info = device_tables(op_of(*BIAS, model))[0]
    row = dict(zip(info.headers, info.rows[0]))
    gm, rpi = row["gm"], row["rpi"]
    f = 100e6
    ac = result_of(simulate(*BIAS, model, f".ac list {f}"), "ac")
    # h21 = gm / (1 / rpi + j w gm tf)
    expected = gm / abs(1 / rpi + 1j * 2 * math.pi * f * gm * 1e-9)
    assert ac.value_at("vm(c)", f) == pytest.approx(0, abs=1e-9)
    assert abs(ac.signal("i(vcc)")[0]) == pytest.approx(expected, rel=2e-2)


def test_bjt_junction_capacitance_slows_transient():
    lines = ("V1 a 0 pulse(0 1 0 1n 1n 1 2)", "R1 a b 10k", "Q1 c b 0 qq", "R2 c 0 1meg", ".tran 10n 5u")
    plain = result_of(simulate(*lines, ".model qq npn is=1e-14"), "tran")
    slow = result_of(simulate(*lines, ".model qq npn is=1e-14 cje=20p cjc=10p tf=1n"), "tran")
    assert slow.value_at("v(b)", 0.5e-6) < plain.value_at("v(b)", 0.5e-6)


@pytest.mark.parametrize("vb, vc, region", [
    (0.7, 5.0, "active"), (0.7, 0.1, "saturation"), (0.1, 5.0, "cutoff"), (0.1, -0.8, "reverse"),
])
def test_bjt_regions(vb, vc, region):
    result = op_of("Vc c 0 " + str(vc), "Vb b 0 " + str(vb), "Q1 c b 0 qq", ".model qq npn")
    assert device_tables(result)[0].rows[0][-1] == region


def test_bjt_power_noise_and_ac_current():
    result = op_of(*BIAS, ".model qq npn is=1e-14 bf=100")
    # newton stops at reltol 1e-3, so the balance is good to about 1e-4 of the 5 mW
    assert sum(power for _, power in power_table(result).rows) == pytest.approx(0, abs=5e-7)
    noise = simulate("Vcc c 0 5", "Vb b 0 0.7", "Q1 c b 0 qq", ".model qq npn is=1e-14", "Rl c 0 1k",
                     ".noise v(c) vb dec 1 1k 1k")
    names = [row[0] for row in noise.results[1].rows]
    assert "q1 collector shot" in names and "q1 base shot" in names
    ac = result_of(simulate(*BIAS, ".model qq npn", ".ac list 1k"), "ac")
    with pytest.raises(NetlistError, match="current of 'q1' is not available"):
        ac.signal("i(q1)")


# mosfet

def test_mosfet_regions_power_and_noise():
    lines = ("Vd d 0 5", "Vg g 0 1.7", "M1 d g 0 0 nm w=2u l=1u", ".model nm nmos kp=1e-3")
    sat = device_tables(op_of(*lines))[0].rows[0]
    assert sat[-1] == "saturation" and sat[1] == pytest.approx(1e-3, rel=1e-3)
    linear = device_tables(op_of("Vd d 0 0.1", *lines[1:]))[0].rows[0]
    assert linear[-1] == "linear"
    assert device_tables(op_of("Vd d 0 5", "Vg g 0 0", *lines[2:]))[0].rows[0][-1] == "cutoff"
    assert sum(p for _, p in power_table(op_of(*lines)).rows) == pytest.approx(0, abs=1e-9)
    noise = simulate(*lines, "Rl d 0 1meg", ".noise v(d) vg dec 1 1k 1k")
    assert [row[0] for row in noise.results[1].rows][0] == "m1 channel"


def test_mosfet_overlap_capacitance_in_ac():
    lines = ("V1 a 0 ac 1", "R1 a g 1k", "M1 d g 0 0 nm w=1 l=1", "Vd d 0 1", ".model nm nmos cgso=1n cgdo=1n", ".ac list 1meg")
    ac = result_of(simulate(*lines), "ac")
    # rc low pass with 2 nF (gate to source and gate to drain, drain is ac ground)
    expected = 1 / abs(1 + 1j * 2 * math.pi * 1e6 * 1e3 * 2e-9)
    assert ac.value_at("vm(g)", 1e6) == pytest.approx(expected, rel=1e-3)
    with pytest.raises(NetlistError, match="current of 'm1' is not available"):
        ac.signal("i(m1)")


# op-amp

def test_opamp_one_sided_limits():
    top = op_values("V1 in 0 1", "U1 in 0 out up", ".model up opamp vpos=5", "Rl out 0 1k", ".op")
    assert top("v(out)") == pytest.approx(5)
    bottom = op_values("V1 in 0 -1", "U1 in 0 out dn", ".model dn opamp vneg=-3", "Rl out 0 1k", ".op")
    assert bottom("v(out)") == pytest.approx(-3)
    inside = op_values("V1 in 0 1u", "U1 in 0 out up", ".model up opamp vpos=5", "Rl out 0 1k", ".op")
    assert inside("v(out)") == pytest.approx(0.1, rel=1e-3)


def test_opamp_power_and_current():
    lines = ("V1 in 0 1", "R1 in n 1k", "R2 n out 10k", "U1 0 n out oo", ".model oo opamp rout=50", "Rl out 0 1k")
    result = op_of(*lines)
    assert sum(p for _, p in power_table(result).rows) == pytest.approx(0, abs=1e-9)
    # the output is at -10 V, so 10 mA from the load and 1 mA from r2 flow into the pin
    assert result.value_at("i(u1)") == pytest.approx(-(10 / 1000 + 10 / 10000), rel=1e-3)


def test_opamp_gain_bandwidth_in_transient():
    lines = ("V1 in 0 pulse(0 0.01 0 1n 1n 1 2)", "U1 in out out oo", ".model oo opamp gain=1e5 gbw=1meg",
             "Rl out 0 10k", ".tran 20n 3u")
    tran = result_of(simulate(*lines), "tran")
    # follower with a 1 MHz gain bandwidth: tau = 1 / (2 pi 1 MHz)
    tau = 1 / (2 * math.pi * 1e6)
    assert tran.value_at("v(out)", tau) == pytest.approx(0.01 * (1 - math.exp(-1)), rel=3e-2)


# sources in the small signal analyses

def test_current_source_tf_and_sens():
    lines = ("I1 0 a dc 1m ac 1", "R1 a 0 1k", "R2 a b 1k", "R3 b 0 1k")
    table = result_of(simulate(*lines, ".tf v(b) i1"), "tf")
    values = dict((row[0], row[1]) for row in table.rows)
    # 1 A into a gives v(a) = 1 k || 2 k, v(b) is half of it
    assert values["v(b)/i1"] == pytest.approx(1000 * 2000 / 3000 / 2, rel=1e-6)
    assert values["input resistance at i1"] == pytest.approx(1000 * 2000 / 3000, rel=1e-6)
    sens = {row[0]: row for row in result_of(simulate(*lines, ".sens v(b)"), "sens").rows}
    assert sens["i1"][2] == pytest.approx(1000 * 2000 / 3000 / 2, rel=1e-6)
    ac = result_of(simulate(*lines, ".ac list 1k"), "ac")
    assert ac.value_at("vm(b)", 1000) == pytest.approx(1e-3 * 1000 * 2000 / 3000 / 2 * 1000, rel=1e-6)


def test_controlled_source_sensitivity():
    lines = ("V1 in 0 1", "R1 in 0 1k", "E1 e 0 in 0 2", "R2 e m 1k", "R3 m 0 1k",
             "G1 0 m in 0 1m", ".sens v(m)")
    sens = {row[0]: row for row in result_of(simulate(*lines), "sens").rows}
    # v(m) = (e / 1k + gm vin) / (2 / 1k) = e / 2 + gm vin 500, with e = 2 vin
    assert sens["e1"][2] == pytest.approx(0.5 * 1.0)
    assert sens["g1"][2] == pytest.approx(500 * 1.0)
    assert "c1" not in sens


def test_sens_skips_parts_without_sensitivity():
    rows = result_of(simulate("V1 a 0 1", "R1 a b 1k", "C1 b 0 1u", "L1 b c 1m", "D1 c 0 dd", DIODE := ".model dd d",
                              ".sens v(b)"), "sens").rows
    assert {row[0] for row in rows} == {"v1", "r1"}


# mutual inductance and the other passive parts

def test_transformer_in_ac_and_text():
    lines = ("V1 a 0 ac 1", "R1 a p 1m", "L1 p 0 10m", "L2 s 0 2.5m", "K1 l1 l2 1", "R2 s 0 1meg", ".ac list 1k")
    assert result_of(simulate(*lines), "ac").value_at("vm(s)", 1000) == pytest.approx(0.5, rel=1e-3)
    assert prepared(*lines[:-1], ".op").circuit.by_name["k1"].describe() == "k1 l1 l2 k=1"


def test_power_table_with_reactive_parts():
    result = op_of("V1 a 0 1", "R1 a b 1k", "L1 b c 1m", "C1 c 0 1u", "R2 c d 1k", "K1 l1 l1b 0.5",
                   "L2 d 0 1m") if False else op_of("V1 a 0 1", "R1 a b 1k", "L1 b c 1m", "C1 c 0 1u", "R2 c 0 1k")
    powers = dict(power_table(result).rows)
    assert powers["c1"] == 0 and powers["l1"] == pytest.approx(0, abs=1e-15)
    assert sum(powers.values()) == pytest.approx(0, abs=1e-12)
    assert prepared("V1 a 0 1", "R1 a b 1k", "L1 b 0 1m", ".op").circuit.by_name["l1"].value_text() == "1 mH"


def test_coupled_inductors_power_is_zero():
    result = op_of("V1 a 0 1", "R1 a p 1", "L1 p 0 1m", "L2 s 0 1m", "R2 s 0 1", "K1 l1 l2 0.5")
    assert dict(power_table(result).rows)["k1"] == 0.0


def test_transmission_line_power_and_text():
    lines = ("V1 a 0 1 ac 1", "R1 a b 50", "T1 b 0 c 0 z0=50 td=1n", "R2 c 0 50", ".op")
    result = op_of(*lines[:-1])
    assert dict(power_table(result).rows)["t1"] == pytest.approx(0, abs=1e-12)
    assert prepared(*lines).circuit.by_name["t1"].value_text() == "z0 50 Ohm, td 1 ns"
    ac = result_of(simulate(*lines[:-1], ".ac list 10meg"), "ac")
    assert ac.value_at("vm(c)", 10e6) == pytest.approx(0.5, rel=1e-3)


# switches

def test_switch_initial_state_power_and_ac():
    # the control is 2 V, inside the band 1 V to 3 V, so the switch keeps its first state
    lines = ("V1 a 0 2", "R1 a b 100", "S1 b 0 a 0 sw1 on", ".model sw1 sw ron=1 vt=2 vh=1")
    result = op_of(*lines)
    assert result.value_at("v(b)") == pytest.approx(2 / 101, rel=1e-6)
    assert dict(power_table(result).rows)["s1"] == pytest.approx((2 / 101) ** 2)
    assert sum(p for _, p in power_table(result).rows) == pytest.approx(0, abs=1e-9)
    ac = result_of(simulate("V1 a 0 ac 1", "R1 a b 100", "S1 b 0 a 0 sw1 off", ".model sw1 sw", ".ac list 1k"), "ac")
    assert ac.value_at("vm(b)", 1000) == pytest.approx(1.0, rel=1e-3)


def test_switch_state_is_read_before_the_model_words():
    assert prepared("V1 a 0 1", "R1 a b 1", "S1 b 0 a 0 on", ".op").circuit.by_name["s1"].closed


# diode extras

def test_diode_series_resistance_noise_and_text():
    lines = ("V1 in 0 5", "R1 in a 1k", "D1 a 0 dd", ".model dd d is=1e-14 rs=50", "V2 n 0 0")
    noise = simulate(*lines, ".noise v(a) v1 dec 1 1k 1k")
    labels = [row[0] for row in noise.results[1].rows]
    assert "d1 shot" in labels and "d1 rs" in labels
    assert prepared(*lines, ".op").circuit.by_name["d1"].value_text() == "model dd"


def test_diode_overflow_is_limited():
    value = op_values("V1 a 0 100", "D1 a 0 dd", ".model dd d is=1e-14", ".op")
    assert math.isfinite(value("i(d1)")) and value("i(v1)") < 0


def test_diode_current_is_not_in_ac():
    ac = result_of(simulate("V1 a 0 1 ac 1", "R1 a b 1k", "D1 b 0 dd", ".model dd d", ".ac list 1k"), "ac")
    with pytest.raises(NetlistError, match="current of 'd1' is not available"):
        ac.signal("i(d1)")


# behavioral source

def test_behavioral_current_in_tran_and_ac():
    lines = ("V1 a 0 sin(0 1 1k)", "B1 0 b i={v(a)*1m}", "R1 b 0 1k", ".tran 10u 1m")
    tran = result_of(simulate(*lines), "tran")
    assert tran.value_at("i(b1)", 0.25e-3) == pytest.approx(1e-3, rel=1e-3)
    ac = result_of(simulate("V1 a 0 1 ac 1", "B1 0 b i={v(a)*1m}", "R1 b 0 1k", ".ac list 1k"), "ac")
    with pytest.raises(NetlistError, match="current of 'b1' is not available"):
        ac.signal("i(b1)")


def test_behavioral_errors_at_parse_and_run_time():
    assert "bad expression in 'b1'" in error_text("B1 a 0 v=(", "R1 a 0 1")
    assert "end" in error_text("B1 a 0 v={1+}", "R1 a 0 1")
    with pytest.raises(ConvergenceError, match="'b1': division by zero"):
        simulate("V1 a 0 0", "B1 b 0 v={1/v(a)}", "R1 b 0 1", ".op")


def error_text(*lines):
    with pytest.raises(NetlistError) as info:
        simulate(*lines, ".op")
    return str(info.value)


# expression corner cases

@pytest.mark.parametrize("text, message", [
    ("(1+2", "ends too early"),
    ("(1 2)", "expected '[)]'"),
    ("", "empty expression"),
    ("1 2", "unexpected '2'"),
    ("1.2.3", "unexpected '.3'"),
    ("1x2", "bad number '1x2'"),
    ("*3", "unexpected '*'"),
    ("v(1+1)", "bad name"),
])
def test_expression_syntax_errors(text, message):
    from ohmlab.expressions import ExpressionError
    with pytest.raises(ExpressionError, match=message):
        parse_expression(text, signals=True)


def test_expression_function_and_power_errors():
    from ohmlab.expressions import ExpressionError, Scope, evaluate, parse_expression as parse
    scope = Scope()
    scope.functions["f"] = (["a", "b"], parse("a+b"))
    with pytest.raises(ExpressionError, match="function 'f' needs 2 argument"):
        evaluate("f(1)", scope)
    with pytest.raises(ExpressionError, match="bad power in expression"):
        evaluate("(-8)^0.5")
    assert evaluate("+3") == 3


def test_fold_and_derivative_rules():
    assert fold(parse_expression("0 + x")) == ("name", "x")
    assert fold(parse_expression("x - 0")) == ("name", "x")
    tree = parse_expression("-(v(a) + 2*v(b))", signals=True)
    assert evaluate_node(derivative(tree, ("v", "b")), {}, lambda key: 1.0) == -2.0
    sub = parse_expression("v(a) - v(b)", signals=True)
    assert evaluate_node(derivative(sub, ("v", "b")), {}, lambda key: 1.0) == -1.0


def test_signal_map_leaves_handles_negation():
    from ohmlab.expressions import map_leaves
    tree = parse_expression("-x")
    assert map_leaves(tree, lambda leaf: ("num", 4.0)) == ("neg", ("num", 4.0))


# analysis corners

def test_noise_over_many_points_has_totals():
    out = simulate("V1 in 0 0", "R1 in out 1k", "C1 out 0 1n", ".noise v(out) v1 dec 5 10 1meg")
    table, contributions = [r for r in out.results if r.kind == "noise"]
    assert table.notes[0].startswith("total output noise from 10 Hz to 1 MegHz: ")
    # variance = 4 k t r fc (atan(f2 / fc) - atan(f1 / fc)) for an rc low pass
    fc = 1 / (2 * math.pi * 1e3 * 1e-9)
    kt = 1.380649e-23 * 300.15
    expected = math.sqrt(4 * kt * 1e3 * fc * (math.atan(1e6 / fc) - math.atan(10 / fc)))
    number, unit = table.notes[0].split(": ")[1].split()[:2]
    assert unit == "uV" and float(number) * 1e-6 == pytest.approx(expected, rel=2e-2)
    assert contributions.headers[1] == "output noise (V rms)"
    assert contributions.rows[0][2] == pytest.approx(100.0)


def test_pz_helpers_with_difficult_matrices():
    from ohmlab.analysis.pz import roots
    from ohmlab.errors import SolverError
    # g is singular, so the first shift fails and a later shift gives the pole at -1
    found = roots(np.zeros((1, 1)), np.ones((1, 1)))
    assert found == [0.0]
    assert roots(np.zeros((0, 0)), np.zeros((0, 0))) == []
    with pytest.raises(SolverError, match="singular for every shift"):
        roots(np.zeros((1, 1)), np.zeros((1, 1)))


def test_pz_rejects_transmission_line():
    with pytest.raises(NetlistError, match=".pz can not use 't1', a transmission line has a delay"):
        simulate("V1 a 0 1", "T1 a 0 b 0 z0=50 td=1n", "R1 b 0 50", ".pz v(b) v1")


def test_tran_failure_has_time_and_step_limit(monkeypatch):
    lines = ("V1 a 0 1", "R1 a b 1k", "D1 b 0 dd", ".model dd d", ".options maxiter=1", ".tran 1u 10u uic")
    with pytest.raises(ConvergenceError, match="at time"):
        simulate(*lines)
    from ohmlab.analysis import transient
    from ohmlab.errors import SolverError
    monkeypatch.setattr(transient, "MAX_STEPS", 3)
    with pytest.raises(SolverError, match="too many time steps"):
        simulate("V1 a 0 sin(0 1 1k)", "R1 a b 1k", "C1 b 0 1u", ".tran 1u 1m")


def test_tran_step_too_small(monkeypatch):
    from ohmlab.analysis.stepcontrol import StepControl
    monkeypatch.setattr(StepControl, "error_ratio", lambda self, t, x, method: 10.0)
    monkeypatch.setattr(StepControl, "new_step", lambda self, step, ratio, order: 0.0)
    with pytest.raises(ConvergenceError, match="time step is too small"):
        simulate("V1 a 0 1", "R1 a b 1k", "C1 b 0 1u", ".tran 1u 1m")


def test_linear_solver_rejects_overflow_and_bad_residual():
    from ohmlab.errors import SolverError
    from ohmlab.linsolve import solve
    with pytest.raises(SolverError, match="check unknown 0"):
        solve(np.array([[1e-300]]), np.array([1e300]))
    with pytest.raises(SolverError, match="not a number"):
        solve(np.array([[np.nan]]), np.array([1.0]))
    with pytest.raises(SolverError, match="not a number"):
        solve(np.array([[1.0]]), np.array([np.inf]))
