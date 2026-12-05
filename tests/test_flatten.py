import pytest

from helpers import netlist, prepared, result_of
from ohmlab.flatten import flat_netlist, render_tokens
from ohmlab.parser import parse_netlist
from ohmlab.runner import prepare, run_all

SUBCKT = (
    ".param gain=2",
    ".func twice(x) {2*x}",
    ".subckt amp in out params: k=1",
    "E1 out 0 in 0 {k}",
    "B1 mon 0 v={v(out)*1}",
    "R1 mon 0 1k",
    ".ends",
    "V1 a 0 dc 1",
    "R0 a 0 {twice(500)}",
    "X1 a b amp k={gain}",
    "R2 b 0 1k",
    ".model dd d (is=1e-15)",
    "D1 b c dd",
    "R3 c 0 1k",
    ".op",
    ".print op v(b) v(x1.mon)",
)


def test_render_tokens():
    card = parse_netlist("t\nV1 a 0 sin(0 1 1k) ac=1\n").cards[0]
    assert render_tokens(card) == "v1 a 0 sin(0 1 1k) ac=1"


def test_flat_text():
    text = flat_netlist(prepared(*SUBCKT))
    lines = text.splitlines()
    assert lines[0] == "test circuit"
    assert ".param gain=2" in lines
    assert ".func twice(x) {2 * x}" in lines
    assert "e1.x1 b 0 a 0 2" in lines
    assert "b1.x1 x1.mon 0 v={v(b)}" in lines
    assert "r0 a 0 {twice(500)}" in lines
    assert ".model dd d (is=1e-15)" in lines
    assert lines[-1] == ".end"


def test_flat_netlist_gives_same_answer():
    original = result_of(run_all(netlist(*SUBCKT)), "op")
    flat = result_of(run_all(flat_netlist(prepared(*SUBCKT))), "op")
    for probe in ("v(b)", "v(x1.mon)", "v(c)"):
        assert flat.value_at(probe) == pytest.approx(original.value_at(probe))


def test_step_param_still_works_after_flatten():
    lines = ("V1 a 0 1", ".param r=1k", "R1 a 0 {r}", ".op", ".measure op ia find i(v1)",
             ".step param r list 1k 2k")
    text = flat_netlist(prepare(netlist(*lines)))
    values = [run.measures[0].value for run in run_all(text).runs]
    assert values == pytest.approx([-1e-3, -0.5e-3])
