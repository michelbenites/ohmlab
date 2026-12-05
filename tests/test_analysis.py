import math

import numpy as np
import pytest

from helpers import netlist, prepared, result_of, simulate
from ohmlab.analysis.fourier import harmonics_of, wrap_degrees
from ohmlab.analysis.noise import integrate
from ohmlab.analysis.op import gmin_stepping, solve_operating_point, source_stepping
from ohmlab.analysis.pz import clean, roots
from ohmlab.analysis.stepcontrol import extrapolate
from ohmlab.errors import ConvergenceError, NetlistError
from ohmlab.mna import Context

RC = ("V1 in 0 pulse(0 1 0 1n 1n 1 2)", "R1 in out 1k", "C1 out 0 1u")
DIODE = ("V1 in 0 5", "R1 in out 1k", "D1 out 0 dd", ".model dd d is=1e-14")


def table_rows(output, kind):
    return {row[0]: row[1:] for row in result_of(output, kind).rows}


def test_op_with_every_strategy():
    p = prepared(*DIODE, ".op")
    expected = solve_operating_point(p.circuit, p.options)
    for strategy in (gmin_stepping, source_stepping):
        ctx = Context(p.options)
        x = strategy(p.circuit, ctx, p.circuit.first_guess())
        assert x == pytest.approx(expected, rel=1e-4, abs=1e-6)
    assert p.circuit.stats["operating points"] == 1


def test_op_failure_message():
    p = prepared(*DIODE, ".options maxiter=1", ".op")
    with pytest.raises(ConvergenceError, match="dc operating point failed"):
        solve_operating_point(p.circuit, p.options)


def test_dc_sweep_nested_and_restored():
    output = simulate("V1 a 0 1", "V2 b 0 1", "R1 a c 1k", "R2 b c 1k", "R3 c 0 1k",
                      ".dc v1 0 2 1 v2 0 3 3")
    low, high = [r for r in output.results if r.kind == "dc"]
    assert low.label == "v2 = 0" and high.label == "v2 = 3"
    # v(c) = (v1 + v2) / 3
    assert list(low.signal("v(c)")) == pytest.approx([0, 1 / 3, 2 / 3])
    assert list(high.signal("v(c)")) == pytest.approx([1, 4 / 3, 5 / 3])
    again = simulate("V1 a 0 1", "R1 a 0 1k", ".dc v1 0 1 1", ".op")
    assert result_of(again, "op").value_at("v(a)") == 1.0


def test_dc_sweep_of_resistor_and_temp():
    output = simulate("V1 a 0 1", "R1 a b 1k tc1=0.001", "R2 b 0 1k", ".dc r2 1k 3k 1k", ".dc temp 27 127 100")
    by_r, by_temp = [r for r in output.results]
    assert list(by_r.signal("v(b)")) == pytest.approx([0.5, 2 / 3, 0.75])
    # r1 grows 10 % at 127 C
    assert by_temp.signal("v(b)")[1] == pytest.approx(1000 / 2100)


def test_dc_sweep_convergence_message():
    with pytest.raises(ConvergenceError, match="dc sweep at v1 = "):
        simulate(*DIODE[1:], "V1 in 0 5", ".options maxiter=1", ".dc v1 1 5 1")


def test_ac_low_pass():
    output = simulate("V1 in 0 ac 1", "R1 in out 1k", "C1 out 0 1u", ".ac list 159.1549431")
    ac = result_of(output, "ac")
    assert ac.value_at("vm(out)", 159.1549431) == pytest.approx(math.sqrt(0.5), rel=1e-6)
    assert ac.value_at("vp(out)", 159.1549431) == pytest.approx(-45, abs=1e-4)


def test_ac_uses_diode_small_signal():
    # dynamic resistance of the diode: vt / i
    output = simulate("V1 in 0 5 ac 1", "R1 in out 1k", "D1 out 0 dd", ".model dd d is=1e-14", ".ac list 1k")
    op = result_of(simulate(*DIODE, ".op"), "op")
    i = op.value_at("i(r1)")
    rd = 0.025865 / i
    assert result_of(output, "ac").value_at("vm(out)", 1000) == pytest.approx(rd / (rd + 1000), rel=2e-2)


@pytest.mark.parametrize("method, tolerance", [("trap", 1e-3), ("euler", 2e-2), ("gear", 1e-3)])
@pytest.mark.parametrize("step", ["adaptive", "fixed"])
def test_tran_methods(method, tolerance, step):
    output = simulate(*RC, f".options method={method} step={step}", ".tran 20u 3m")
    tran = result_of(output, "tran")
    for t in (0.5e-3, 1e-3, 2e-3):
        assert tran.value_at("v(out)", t) == pytest.approx(1 - math.exp(-t / 1e-3), abs=tolerance)


def test_tran_start_and_uic():
    tran = result_of(simulate(*RC, ".tran 20u 3m 1m"), "tran")
    assert tran.sweep[0] >= 1e-3 - 1e-15
    uic = result_of(simulate("R1 a 0 1k", "C1 a 0 1u ic=2", ".tran 20u 5m uic"), "tran")
    assert uic.value_at("v(a)", 1e-3) == pytest.approx(2 * math.exp(-1), abs=1e-2)
    ic = result_of(simulate("R1 a 0 1k", "C1 a 0 1u", ".ic v(a)=3", ".tran 20u 5m uic"), "tran")
    assert ic.signal("v(a)")[0] == 3.0


def test_tran_time_step_too_small():
    with pytest.raises(ConvergenceError):
        simulate("V1 a 0 1", "R1 a b 1", "D1 b 0 dd", ".model dd d is=1e-14 bv=1e-3",
                 ".options maxiter=1", ".tran 1u 10u")


def test_tf():
    table = table_rows(simulate("V1 in 0 1", "R1 in out 1k", "R2 out 0 1k", ".tf v(out) v1"), "tf")
    assert table["v(out)/v1"][0] == pytest.approx(0.5)
    assert table["input resistance at v1"][0] == pytest.approx(2000)
    assert table["output resistance at v(out)"][0] == pytest.approx(500)


def test_tf_errors():
    with pytest.raises(NetlistError, match=".tf input must be a v or i source, not 'r1'"):
        simulate("V1 in 0 1", "R1 in 0 1k", ".tf v(in) r1")
    with pytest.raises(NetlistError, match="input source 'v9' is not defined"):
        simulate("V1 in 0 1", "R1 in 0 1k", ".tf v(in) v9")


def test_sens():
    rows = result_of(simulate("V1 in 0 1", "R1 in out 1k", "R2 out 0 1k", ".sens v(out)"), "sens").rows
    by_name = {row[0]: row for row in rows}
    # v = r2 / (r1 + r2): dv/dr2 = r1 / (r1 + r2)^2 = 2.5e-4
    assert by_name["r2"][2] == pytest.approx(2.5e-4)
    assert by_name["r1"][2] == pytest.approx(-2.5e-4)
    assert by_name["v1"][2] == pytest.approx(0.5)


def test_noise_resistor():
    lines = ("V1 in 0 0", "R1 in out 1k", "R2 out 0 1k", ".noise v(out) v1 dec 1 1k 1k")
    output = simulate(*lines)
    table, contributions = [r for r in output.results if r.kind == "noise"]
    # two 1k resistors seen from out: 500 ohm, sqrt(4 k t r)
    kt = 1.380649e-23 * 300.15
    assert table.rows[0][1] == pytest.approx(math.sqrt(4 * kt * 500), rel=1e-6)
    assert contributions.rows[0][2] == pytest.approx(50.0)
    assert integrate(np.array([1.0, 3.0]), [2.0, 2.0]) == pytest.approx(math.sqrt(8))


def test_pole_zero_rc():
    table = result_of(simulate(*RC[:1], "R1 in out 1k", "C1 out 0 1u", ".pz v(out) v1"), "pz")
    poles = [row for row in table.rows if row[0] == "pole"]
    assert len(poles) == 1 and poles[0][1] == pytest.approx(-1000, rel=1e-6)
    assert clean(1e-18 + 1j, 1.0) == 1j
    found = roots(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[1.0, 0.0], [0.0, 0.5]]))
    assert sorted(np.real(found)) == pytest.approx([-2.0, -1.0])


def test_fourier_of_square_wave():
    lines = ("V1 a 0 pulse(-1 1 0 1n 1n 0.5m 1m)", "R1 a 0 1k", ".tran 1u 5m", ".four 1k v(a)")
    table = result_of(simulate(*lines), "four")
    # square wave: odd harmonics 4 / (n pi), thd about 42.9 % for 9 harmonics
    assert table.rows[1][2] == pytest.approx(4 / math.pi, rel=1e-2)
    assert table.rows[3][2] == pytest.approx(4 / (3 * math.pi), rel=2e-2)
    assert table.rows[2][2] == pytest.approx(0, abs=1e-2)
    assert "total harmonic distortion: 42" in table.notes[1]


def test_fourier_needs_long_enough_tran():
    with pytest.raises(NetlistError, match="at least one period long"):
        simulate("V1 a 0 sin(0 1 1k)", "R1 a 0 1k", ".tran 1u 0.5m", ".four 1k v(a)")
    with pytest.raises(NetlistError, match="needs a .tran"):
        simulate("V1 a 0 sin(0 1 1k)", "R1 a 0 1k", ".op", ".four 1k v(a)")


def test_fourier_helpers():
    times = np.linspace(0, 2e-3, 4001)
    found = harmonics_of(times, 2 + 3 * np.sin(2 * np.pi * 1e3 * times), 1e3, 3)
    assert found[0][0] == pytest.approx(2, abs=1e-3)
    assert found[1] == pytest.approx((3.0, 0.0), abs=1e-2)
    assert wrap_degrees(270) == -90 and wrap_degrees(-190) == 170


def test_extrapolate_is_exact_for_polynomials():
    points = [(0.0, np.array([0.0])), (1.0, np.array([1.0])), (2.0, np.array([4.0]))]
    assert extrapolate(points, 3.0)[0] == pytest.approx(9.0)
