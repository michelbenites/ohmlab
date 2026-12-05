import numpy as np
import pytest

from helpers import result_of, simulate
from ohmlab.results import TableResult

RC = ("V1 a 0 pulse(0 1 0 1n 1n 1 2)", "R1 a b 1k", "C1 b 0 1u", ".tran 0.1m 1m")


def test_default_signals():
    tran = result_of(simulate(*RC), "tran")
    assert tran.default_signals() == ["v(a)", "v(b)", "i(v1)"]
    assert tran.sweep_name == "time"
    ac = result_of(simulate("V1 a 0 ac 1", "R1 a 0 1", ".ac list 1"), "ac")
    assert ac.default_signals() == ["vm(a)", "vp(a)"]


def test_selected_signals_from_print():
    tran = result_of(simulate(*RC, ".print tran v(b)"), "tran")
    assert tran.signals() == ["v(b)"]
    headers, rows = tran.table()
    assert headers == ["time", "v(b)"]
    assert len(rows) == tran.points


def test_value_at_interpolates_and_checks_range():
    tran = result_of(simulate(*RC), "tran")
    assert tran.value_at("v(b)", 1e-3) == pytest.approx(1 - np.exp(-1), abs=1e-3)
    with pytest.raises(ValueError, match="outside the tran sweep"):
        tran.value_at("v(b)", 2e-3)


def test_value_at_on_falling_sweep():
    dc = result_of(simulate("V1 a 0 1", "R1 a 0 1", ".dc v1 2 0 -1"), "dc")
    assert dc.value_at("v(a)", 1.5) == pytest.approx(1.5)


def test_signal_cache():
    tran = result_of(simulate(*RC), "tran")
    first = tran.signal("v(b)")
    assert tran.signal("V(B)") is first


def test_resampled_grid():
    tran = result_of(simulate(*RC), "tran")
    grid = tran.resampled(0.1e-3)
    assert grid.points == 11
    assert np.allclose(grid.sweep, np.arange(11) * 1e-4)
    assert grid.value_at("v(b)", 0.5e-3) == pytest.approx(tran.value_at("v(b)", 0.5e-3), abs=1e-6)


def test_table_result():
    table = TableResult("tf", ["name", "value"], [["gain", 0.5]], ["note"], "label")
    assert table.points == 1
    assert table.table() == (["name", "value"], [["gain", 0.5]])
    assert table.notes == ["note"] and table.label == "label"
