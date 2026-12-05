import pytest

from ohmlab.errors import NetlistError
from ohmlab.options import SimOptions, build_options


def test_defaults():
    options = SimOptions()
    assert (options.method, options.step, options.temp) == ("trap", "adaptive", 27.0)
    assert options.thermal_voltage == pytest.approx(0.025865, rel=1e-4)


def test_build_options_with_overrides():
    options = build_options({"reltol": (1e-4, 3), "method": ("gear", 4)}, {"method": "euler", "step": None})
    assert options.reltol == 1e-4
    assert options.method == "euler"
    assert options.step == "adaptive"


def test_maxiter_becomes_int():
    assert build_options({"maxiter": (50.0, 2)}).maxiter == 50


@pytest.mark.parametrize("key, value, message", [
    ("reltl", 1, "unknown option 'reltl', did you mean 'reltol'?"),
    ("method", "rk4", "option 'method' must be trap or euler or gear, not 'rk4'"),
    ("reltol", "abc", "needs a number"),
    ("reltol", 0, "must be above zero"),
    ("gmin", -1, "'gmin' can not be negative"),
    ("maxiter", 2.5, "must be a whole number"),
])
def test_bad_options(key, value, message):
    with pytest.raises(NetlistError) as info:
        build_options({key: (value, 5)})
    assert str(info.value).startswith("line 5: ")
    assert message in str(info.value)


def test_tnom_moves_the_reference_temperature():
    from helpers import op_values
    lines = ("V1 a 0 1", "R1 a 0 1k tc1=0.01", ".temp 77", ".op")
    # at 77 C with tnom 27 the resistor is 1.5 k, with tnom 77 it keeps 1 k
    assert op_values(*lines)("i(r1)") == pytest.approx(1 / 1500)
    assert op_values(*lines[:3], ".options tnom=77", ".op")("i(r1)") == pytest.approx(1 / 1000)
    diode = ("I1 0 a 1m", "D1 a 0 dd", ".model dd d is=1e-14", ".temp 77")
    assert op_values(*diode, ".op")("v(a)") != pytest.approx(op_values(*diode, ".options tnom=77", ".op")("v(a)"), abs=1e-3)
