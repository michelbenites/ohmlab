import math

import numpy as np
import pytest

from helpers import measures, simulate
from ohmlab.errors import NetlistError
from ohmlab.measure import find_crossing, integral, window

SINE = ("V1 a 0 sin(0 1 1k)", "R1 a 0 1k", ".tran 1u 2m 0 1u")


def test_window_adds_exact_edges():
    xs, ys = window(np.array([0.0, 1.0, 2.0]), np.array([0.0, 10.0, 20.0]), 0.5, 1.5)
    assert list(xs) == [0.5, 1.0, 1.5]
    assert list(ys) == [5.0, 10.0, 15.0]
    xs, _ = window(np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5, 0.5)
    assert list(xs) == [0.5]
    xs, _ = window(np.array([0.0, 1.0]), np.array([0.0, 1.0]), 2, 3)
    assert len(xs) == 0


def test_integral_and_crossing():
    xs = np.array([0.0, 1.0, 2.0, 3.0])
    ys = np.array([0.0, 2.0, 0.0, 2.0])
    assert integral(xs, ys) == 3.0
    assert find_crossing(xs, ys, 1.0, "rise", 2) == 2.5
    assert find_crossing(xs, ys, 1.0, "fall", 1) == 1.5
    assert find_crossing(xs, ys, 1.0, "cross", 3) == 2.5
    assert find_crossing(xs, ys, 5.0, "cross", 1) is None
    assert find_crossing(xs, ys, 0.0, "cross", 1) == 0.0


def test_window_functions_on_sine():
    found = measures(
        *SINE,
        ".measure tran top max v(a)",
        ".measure tran low min v(a)",
        ".measure tran swing pp v(a)",
        ".measure tran mean avg v(a) from=0 to=1m",
        ".measure tran eff rms v(a) from=0 to=1m",
        ".measure tran area integ v(a) from=0 to=0.5m",
    )
    assert found["top"] == pytest.approx(1, abs=1e-4)
    assert found["low"] == pytest.approx(-1, abs=1e-4)
    assert found["swing"] == pytest.approx(2, abs=1e-4)
    assert found["mean"] == pytest.approx(0, abs=1e-4)
    assert found["eff"] == pytest.approx(2 ** -0.5, rel=1e-3)
    assert found["area"] == pytest.approx(1 / (math.pi * 1000), rel=1e-3)


def test_point_functions_on_sine():
    found = measures(
        *SINE,
        ".measure tran at_quarter find v(a) at=0.25m",
        ".measure tran slope deriv v(a) at=0",
        ".measure tran half when v(a)=0.5 rise=2",
        ".measure tran fall_zero when v(a)=0 fall=1",
        ".measure tran period trig v(a) val=0 rise=1 targ v(a) val=0 rise=2",
        ".measure tran double param={period*2}",
    )
    assert found["at_quarter"] == pytest.approx(1, abs=1e-4)
    assert found["slope"] == pytest.approx(2 * math.pi * 1000, rel=1e-3)
    assert found["half"] == pytest.approx(1e-3 + 1 / 12 * 1e-3, rel=1e-3)
    assert found["fall_zero"] == pytest.approx(0.5e-3, rel=1e-3)
    assert found["period"] == pytest.approx(1e-3, rel=1e-3)
    assert found["double"] == pytest.approx(2e-3, rel=1e-3)


def test_param_measure_uses_params():
    found = measures("V1 a 0 1", "R1 a 0 1", ".param k=3", ".op", ".measure op va find v(a)",
                     ".measure op both param={va*k}")
    assert found == {"va": 1.0, "both": 3.0}


def test_problems_are_kept():
    output = simulate(*SINE, ".measure tran never when v(a)=5", ".measure tran bad param={nope}")
    never, bad = output.measures
    assert never.value is None and "never reaches 5" in never.problem
    assert "unknown parameter 'nope'" in bad.problem


def test_measure_needs_analysis():
    with pytest.raises(NetlistError, match="measure 'x' needs a .ac analysis"):
        simulate("V1 a 0 1", "R1 a 0 1", ".op", ".measure ac x max vdb(a)")


def test_measure_signal_is_checked():
    with pytest.raises(NetlistError, match="unknown node 'zz'"):
        simulate("V1 a 0 1", "R1 a 0 1", ".op", ".measure op x find v(zz)")


@pytest.mark.parametrize("line, message", [
    (".measure tran x avg v(a) from=3m to=4m", "window has no points"),
    (".measure tran x deriv v(a) at=5m", "outside the tran sweep"),
])
def test_window_problems(line, message):
    assert message in simulate(*SINE, line).measures[0].problem
