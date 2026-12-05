import math

import pytest

from helpers import netlist, result_of, simulate
from ohmlab.errors import NetlistError, OhmlabError
from ohmlab.runner import prepare, read_netlist, read_text, run_all, step_label
from ohmlab.directives import StepSpec

DIVIDER = ("V1 a 0 10", "R1 a b {r}", "R2 b 0 1k", ".param r=1k", ".op", ".measure op vb find v(b)")


def test_prepare_needs_analysis():
    with pytest.raises(NetlistError, match="no analysis found, add .op, .dc, .ac or .tran"):
        prepare(netlist("V1 a 0 1", "R1 a 0 1"))


def test_signals_from_print_and_arguments():
    output = simulate(*DIVIDER, ".print op v(b)")
    assert result_of(output, "op").signals() == ["v(b)"]
    output = simulate(*DIVIDER, signals=["i(v1)", "v(*)"])
    assert result_of(output, "op").signals() == ["i(v1)", "v(a)", "v(b)"]
    with pytest.raises(NetlistError, match="unknown node 'q'"):
        simulate(*DIVIDER, signals=["v(q)"])


def test_initial_values_are_checked():
    with pytest.raises(NetlistError, match="line 8: .ic node 'q' is not in the circuit"):
        simulate(*DIVIDER, ".ic v(q)=1")
    with pytest.raises(NetlistError, match=".nodeset node '0' is not in the circuit"):
        simulate(*DIVIDER, ".nodeset v(0)=1")


def test_ic_without_uic_gives_warning():
    p = prepare(netlist(*DIVIDER, ".ic v(b)=1"))
    assert p.warnings == ["line 8: .ic is only used by .tran with uic"]


def test_step_param():
    output = simulate(*DIVIDER, ".step param r list 1k 3k")
    assert [run.label for run in output.runs] == ["r = 1 k", "r = 3 k"]
    assert [run.measures[0].value for run in output.runs] == pytest.approx([5, 2.5])
    summary = output.step_summary()
    assert summary.headers == ["r", "vb"]
    assert summary.rows == [[1000.0, pytest.approx(5)], [3000.0, pytest.approx(2.5)]]
    assert summary.notes[0].startswith("vb: mean 3.75")


def test_step_temp():
    lines = ("V1 a 0 1", "R1 a 0 1k tc1=0.01", ".op", ".measure op i find i(v1)", ".step temp list 27 127")
    output = simulate(*lines)
    assert output.runs[1].label == "temp = 127 C"
    assert output.runs[1].measures[0].value == pytest.approx(-1e-3 / 2)


def test_step_needs_param():
    with pytest.raises(NetlistError, match=".step parameter 'q' is not defined with .param"):
        simulate(*DIVIDER, ".step param q list 1 2")


def test_monte_carlo():
    lines = ("V1 a 0 10", "R1 a b 1k tol=0.1", "R2 b 0 1k tol=0.1", ".op",
             ".measure op vb find v(b)", ".mc 30 seed=7")
    output = simulate(*lines)
    values = [run.measures[0].value for run in output.runs]
    assert values[0] == pytest.approx(5)
    assert all(10 / 2.2 * 1.0 <= v <= 10 * 1.1 / 2.0 for v in values)
    assert len(set(values)) == 30
    again = [run.measures[0].value for run in simulate(*lines).runs]
    assert again == values
    assert output.step_summary().headers == ["run", "vb"]


def test_worst_case():
    lines = ("V1 a 0 10", "R1 a b 1k tol=0.1", "R2 b 0 1k tol=0.1", ".op", ".measure op vb find v(b)", ".wc")
    output = simulate(*lines)
    assert len(output.runs) == 4
    assert output.runs[1].label == "corner 2: r1- r2+"
    values = sorted(run.measures[0].value for run in output.runs)
    assert values[0] == pytest.approx(4.5) and values[-1] == pytest.approx(5.5)


def test_worst_case_errors():
    with pytest.raises(NetlistError, match=".wc needs parts with a tol"):
        simulate("V1 a 0 1", "R1 a 0 1", ".op", ".wc")
    parts = [f"R{k} a 0 1k tol=0.01" for k in range(9)]
    with pytest.raises(NetlistError, match="up to 8 parts with tol, this netlist has 9"):
        simulate("V1 a 0 1", *parts, ".op", ".wc")


def test_only_one_repeat():
    with pytest.raises(NetlistError, match="use only one of .step, .mc and .wc"):
        simulate(*DIVIDER, ".step param r list 1 2", ".mc 2")


def test_summary_without_measures_is_none():
    output = simulate("V1 a 0 1", "R1 a 0 1", ".op", ".step temp list 0 1")
    assert output.step_summary() is None


def test_failed_measure_is_nan_in_summary():
    output = simulate("V1 a 0 1", "R1 a 0 1", ".tran 1m 2m", ".measure tran t when v(a)=5",
                      ".step temp list 0 1")
    assert math.isnan(output.step_summary().rows[0][1])


def test_grid_resamples_tran():
    output = simulate("V1 a 0 1", "R1 a b 1k", "C1 b 0 1u", ".tran 0.5m 2m", grid=True)
    assert list(result_of(output, "tran").sweep) == pytest.approx([0, 0.5e-3, 1e-3, 1.5e-3, 2e-3])


def test_step_label():
    assert step_label(StepSpec("r", [], 1), 2200) == "r = 2.2 k"
    assert step_label(StepSpec("temp", [], 1), 50) == "temp = 50 C"


def test_overrides():
    lines = ("V1 a 0 pulse(0 1 0 1n 1n 1 2)", "R1 a b 1k", "C1 b 0 1u", ".tran 0.1m 1m")
    output = run_all(netlist(*lines), {"method": "euler", "step": "fixed"})
    tran = result_of(output, "tran")
    # fixed step is tmax, here min(tstep, tstop / 50)
    assert tran.points == 51
    assert tran.value_at("v(b)", 1e-3) != pytest.approx(1 - math.exp(-1), abs=1e-4)


def test_files_and_include(workdir):
    (workdir / "parts.inc").write_text("R2 b 0 1k\n")
    (workdir / "main.cir").write_text(netlist("V1 a 0 10", "R1 a b 1k", ".include parts.inc", ".op"))
    text, loader = read_netlist(workdir / "main.cir")
    output = run_all(text, loader=loader)
    assert result_of(output, "op").value_at("v(b)") == pytest.approx(5)
    (workdir / "bad.cir").write_text(netlist("V1 a 0 1", ".include missing.inc", ".op"))
    text, loader = read_netlist(workdir / "bad.cir")
    with pytest.raises(NetlistError, match="line 3: can not read"):
        run_all(text, loader=loader)


def test_read_text_errors(workdir):
    with pytest.raises(OhmlabError, match="can not read"):
        read_text(workdir / "nothing.cir")
    (workdir / "binary.cir").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(OhmlabError, match="is not a text file"):
        read_text(workdir / "binary.cir")
