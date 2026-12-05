import math

import pytest

from helpers import measures, result_of, simulate


def test_voltage_divider():
    # vout = vin * r2 / (r1 + r2)
    result = result_of(simulate("V1 in 0 12", "R1 in out 2k", "R2 out 0 1k", ".op"), "op")
    assert result.value_at("v(out)") == pytest.approx(12 * 1000 / 3000, rel=1e-9)
    assert result.value_at("i(v1)") == pytest.approx(-12 / 3000, rel=1e-9)


@pytest.mark.parametrize("method", ["trap", "euler", "gear"])
def test_rc_time_constant(method):
    # v(t) = v0 * (1 - exp(-t / (r c))), at t = tau the value is 63.2 %
    lines = ("V1 in 0 pulse(0 5 0 1n 1n 1 2)", "R1 in out 1k", "C1 out 0 1u",
             f".options method={method}", ".tran 10u 5m",
             ".measure tran tau when v(out)=3.1606028 rise=1")
    tau = measures(*lines)["tau"]
    tolerance = 5e-3 if method == "euler" else 1e-4
    assert tau == pytest.approx(1e-3, rel=tolerance)
    result = result_of(simulate(*lines), "tran")
    for t in (0.5e-3, 2e-3, 4e-3):
        assert result.value_at("v(out)", t) == pytest.approx(5 * (1 - math.exp(-t / 1e-3)), abs=0.03)


def test_rlc_resonance_frequency():
    # f0 = 1 / (2 pi sqrt(l c)), the current of a series rlc peaks there
    l, c = 10e-3, 100e-9
    f0 = 1 / (2 * math.pi * math.sqrt(l * c))
    lines = ("V1 in 0 ac 1", "R1 in a 10", "L1 a b 10m", "C1 b 0 100n",
             ".ac dec 200 100 10k", ".measure ac peak max vm(a)")
    result = result_of(simulate(*lines), "ac")
    freqs = result.sweep
    magnitude = result.signal("i(v1)")
    peak = freqs[abs(magnitude).argmax()]
    assert peak == pytest.approx(f0, rel=0.01)
    # at resonance l and c cancel, so only r is left: i = 1 / 10 and vc = Q = w0 l / r
    exact = result_of(simulate(*lines[:4], f".ac list {f0!r}"), "ac")
    assert exact.value_at("i(v1)", f0) == pytest.approx(0.1, rel=1e-6)
    assert exact.value_at("vm(b)", f0) == pytest.approx(2 * math.pi * f0 * l / 10, rel=1e-6)


def test_rlc_resonance_from_poles():
    l, c = 10e-3, 100e-9
    f0 = 1 / (2 * math.pi * math.sqrt(l * c))
    lines = ("V1 in 0 1", "R1 in a 10", "L1 a b 10m", "C1 b 0 100n", ".pz v(b) v1")
    table = result_of(simulate(*lines), "pz")
    poles = [row for row in table.rows if row[0] == "pole"]
    assert len(poles) == 2
    # a pole pair at -r / 2l +- j w0, so |pole| is w0
    assert abs(complex(poles[0][1], poles[0][2])) / (2 * math.pi) == pytest.approx(f0, rel=1e-3)


def test_half_wave_rectifier_peak():
    # peak = amplitude - one diode drop, the drop is about 0.6 to 0.7 V at 1 mA to 10 mA
    lines = ("V1 in 0 sin(0 5 1k)", "D1 in out dd", ".model dd d is=1e-14",
             "R1 out 0 1k", ".tran 5u 3m", ".measure tran peak max v(out)",
             ".measure tran low min v(out)")
    found = measures(*lines)
    assert 5 - 0.8 < found["peak"] < 5 - 0.6
    assert found["low"] == pytest.approx(0, abs=1e-6)
    # diode drop at the peak: vd = vt ln(i / is) with i = (5 - vd) / 1k
    vt = 0.025864
    drop = 0.7
    for _ in range(50):
        drop = vt * math.log((5 - drop) / 1000 / 1e-14)
    assert found["peak"] == pytest.approx(5 - drop, abs=0.01)
