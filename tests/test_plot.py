import numpy as np
import pytest

from helpers import result_of, simulate
from ohmlab.errors import OhmlabError
from ohmlab.plot import HEIGHT, WIDTH, ascii_plot, histogram, plot_result, scale_positions


def test_scale_positions():
    assert list(scale_positions([0, 5, 10], 0, 10, 11)) == [0, 5, 10]
    assert list(scale_positions([1, 10, 100], 1, 100, 3, log=True)) == [0, 1, 2]
    assert list(scale_positions([3, 3], 3, 3, 9)) == [4, 4]


def test_ascii_plot_layout():
    xs = np.linspace(0, 1, 50)
    text = ascii_plot(xs, {"up": xs, "down": 1 - xs}, "time")
    lines = text.splitlines()
    assert len(lines) == HEIGHT + 4
    assert lines[0].startswith("         1 |")
    assert lines[HEIGHT - 1].startswith("         0 |")
    assert len(lines[0]) == 12 + WIDTH
    assert lines[-1].strip() == "* up  o down"
    assert "x: time" in lines[-2]


def test_flat_signal_and_log_check():
    text = ascii_plot([1, 2], {"flat": np.array([2.0, 2.0])}, "x")
    assert "3 |" in text.splitlines()[0]
    with pytest.raises(OhmlabError, match="log scale needs x values above zero"):
        ascii_plot([0, 1], {"a": np.array([1.0, 2.0])}, "x", log_x=True)


def test_plot_result():
    output = simulate("V1 a 0 ac 1", "R1 a b 1k", "C1 b 0 1u", ".ac dec 5 10 10k", ".op")
    text = plot_result(result_of(output, "ac"), ["vdb(b)"])
    assert "(log)" in text
    with pytest.raises(OhmlabError, match="can not plot op results"):
        plot_result(result_of(output, "op"), ["v(b)"])
    with pytest.raises(OhmlabError, match="at most 8 signals"):
        plot_result(result_of(output, "ac"), ["v(b)"] * 9)


def test_histogram():
    text = histogram([1, 2, 2, 3, float("nan")], "x", bins=2, width=10)
    lines = text.splitlines()
    assert lines[0] == "Histogram of x (4 values)"
    assert lines[2].endswith("|### 1")
    assert lines[3].endswith("|########## 3")
    assert histogram([2, 2], "y") == "y: all 2 values are 2"
    assert histogram([], "z") == "z: no values to show"
