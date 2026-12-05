import math

import pytest

from ohmlab.waveforms import WAVEFORMS, Exp, Pulse, Pwl, Sffm, Sine


def test_sine():
    wave = Sine([1, 2, 1000])
    assert wave.value(0) == 1
    assert wave.value(0.25e-3) == pytest.approx(3)
    assert wave.breakpoints(1) == []


def test_sine_delay_damping_phase():
    wave = Sine([0, 1, 1, 0.5, 1, 90])
    assert wave.value(0.2) == pytest.approx(1)
    assert wave.value(1.5) == pytest.approx(math.exp(-1) * math.cos(2 * math.pi))
    assert wave.breakpoints(1) == [0.5]


def test_pulse_shape():
    wave = Pulse([0, 5, 1, 1, 1, 2, 10])
    values = [wave.value(t) for t in (0.5, 1.5, 2, 3, 4.5, 6, 11.5)]
    assert values == pytest.approx([0, 2.5, 5, 5, 2.5, 0, 2.5])
    assert wave.breakpoints(12) == [1, 2, 4, 5, 11]


def test_pulse_without_period_has_one_edge():
    wave = Pulse([0, 1])
    assert wave.value(0) == 1
    assert wave.breakpoints(5) == []


def test_pwl():
    wave = Pwl([0, 0, 1, 2, 3, 2])
    assert [wave.value(t) for t in (-1, 0.5, 2, 9)] == [0, 1, 2, 2]
    assert wave.breakpoints(2) == [1]


def test_exp():
    wave = Exp([0, 1, 1, 1, 3, 1])
    assert wave.value(0.5) == 0
    assert wave.value(2) == pytest.approx(1 - math.exp(-1))
    rise = 1 - math.exp(-3)
    assert wave.value(4) == pytest.approx(rise - (1 - math.exp(-1)))
    assert wave.breakpoints(10) == [1, 3]


def test_exp_without_fall():
    wave = Exp([0, 1, 0, 1])
    assert wave.value(100) == pytest.approx(1)
    assert wave.breakpoints(10) == []


def test_sffm():
    wave = Sffm([1, 1, 1, 0, 1])
    assert wave.value(0.25) == pytest.approx(2)
    assert wave.breakpoints(1) == []


@pytest.mark.parametrize("cls, args, message", [
    (Sine, [1], "sin needs 3 to 6 values"),
    (Sine, [0, 1, -1], "can not be negative"),
    (Pulse, [1], "pulse needs 2 to 7 values"),
    (Pulse, [0, 1, -1], "times can not be negative"),
    (Pulse, [0, 1, 0, 0, 0, 1, 0], "period must be above zero"),
    (Pulse, [0, 1, 0, 1, 1, 1, 2], "longer than the period"),
    (Pwl, [0, 1, 2], "pairs"),
    (Pwl, [-1, 0], "can not be negative"),
    (Pwl, [0, 0, 0, 1], "must go up"),
    (Exp, [0, 1, 0], "exp needs 4 to 6 values"),
    (Exp, [0, 1, 0, 0], "must be above zero"),
    (Exp, [0, 1, 2, 1, 1], "td2 not before td1"),
    (Sffm, [0, 1], "sffm needs 5 values"),
    (Sffm, [0, 1, -1, 0, 1], "can not be negative"),
])
def test_bad_arguments(cls, args, message):
    with pytest.raises(ValueError, match=message):
        cls(args)


def test_registry():
    assert set(WAVEFORMS) == {"sin", "pulse", "pwl", "exp", "sffm"}
