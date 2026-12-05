import pytest

from helpers import result_of, simulate
from ohmlab.report import device_tables, power_table


def op_result(*lines):
    return result_of(simulate(*lines, ".op"), "op")


def test_power_sums_to_zero():
    result = op_result("V1 a 0 10", "R1 a b 1k", "R2 b 0 1k", "I1 0 b 1m")
    table = power_table(result)
    powers = dict(table.rows)
    assert powers["r2"] == pytest.approx(5.5 ** 2 / 1000)
    assert sum(powers.values()) == pytest.approx(0, abs=1e-12)
    assert "about zero" in table.notes[1]


def test_power_of_behavioral_current_source():
    result = op_result("V1 a 0 2", "R1 a 0 1k", "B1 0 b i={v(a)*1m}", "R2 b 0 1k")
    powers = dict(power_table(result).rows)
    assert powers["b1"] == pytest.approx(-4e-3)
    assert sum(powers.values()) == pytest.approx(0, abs=1e-12)


def test_device_tables():
    result = op_result(
        "V1 a 0 5", "R1 a b 1k", "D1 b 0 dd", ".model dd d",
        "Q1 a c 0 qq", "R2 a c 100k", ".model qq npn",
    )
    tables = device_tables(result)
    assert [t.label for t in tables] == ["Diodes", "Bipolar transistors"]
    assert tables[0].headers[:3] == ["name", "id", "vd"]
    assert tables[1].rows[0][-1] == "active"


def test_no_devices():
    assert device_tables(op_result("V1 a 0 1", "R1 a 0 1")) == []
