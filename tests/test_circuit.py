import numpy as np
import pytest

from helpers import netlist, prepared
from ohmlab.circuit import build_circuit
from ohmlab.errors import NetlistError
from ohmlab.parser import parse_netlist


def circuit_of(*lines):
    return build_circuit(parse_netlist(netlist(*lines)))


def test_layout_order():
    circuit = circuit_of("V1 a 0 1", "R1 a b 1k", "D1 b 0 dd", ".model dd d rs=10", "L1 b 0 1m")
    layout = circuit.layout
    assert circuit.external_nodes() == ["a", "b"]
    assert layout.node_names[:3] == ["0", "a", "b"]
    assert layout.node_index("0") == -1
    assert layout.has_node("d1#1")
    assert layout.internal_indexes(circuit.by_name["d1"]) == [2]
    assert layout.branch_index("l1") == layout.size - 1


def test_unknown_names_with_internal_node_and_branches():
    circuit = circuit_of("V1 a 0 1", "R1 a b 1k", "D1 b 0 dd", ".model dd d rs=10", "L1 b 0 1m")
    assert circuit.layout.unknown_names == ["v(a)", "v(b)", "v(d1#1)", "i(v1)", "i(l1)"]


def test_transmission_line_has_two_branches():
    circuit = circuit_of("T1 a 0 b 0 z0=50 td=1n", "R1 a 0 50", "R2 b 0 50")
    assert circuit.layout.unknown_names[-2:] == ["i(t1)", "i(t1#2)"]


def test_unknown_element_kind():
    with pytest.raises(NetlistError, match="line 2: unknown element type 'z' in 'z1'"):
        circuit_of("Z1 a b c")


def test_duplicate_name():
    with pytest.raises(NetlistError, match="line 3: duplicate name 'r1', first used on line 2"):
        circuit_of("R1 a 0 1", "R1 a 0 2")


def test_empty_netlist():
    with pytest.raises(NetlistError, match="netlist has no elements"):
        circuit_of(".op")


def test_find_element_hint_and_branch_of():
    with pytest.raises(NetlistError, match="element 'vsens' used by 'f1' is not defined, did you mean 'vsense'"):
        circuit_of("Vsense a 0 1", "F1 0 b vsens 2", "R1 b 0 1")
    with pytest.raises(NetlistError, match="'r1' has no branch current"):
        circuit_of("V1 a 0 1", "R1 a 0 1", "F1 0 b r1 2", "R2 b 0 1")


def test_nonlinear_flag():
    assert not circuit_of("V1 a 0 1", "R1 a 0 1").nonlinear
    assert circuit_of("I1 0 a 1", "D1 a 0").nonlinear


def test_first_guess_uses_nodeset():
    p = prepared("V1 a 0 1", "R1 a b 1", "R2 b 0 1", ".nodeset v(b)=0.3", ".op")
    guess = p.circuit.first_guess()
    assert guess[p.circuit.layout.node_index("b")] == 0.3


def test_vary_moves_only_parts_with_tol():
    p = prepared("V1 a 0 1", "R1 a b 1k tol=0.1", "R2 b 0 1k", ".op")
    circuit = p.circuit
    assert [e.name for e in circuit.toleranced()] == ["r1"]
    rng = np.random.default_rng(1)
    circuit.vary(rng, "uniform")
    assert 900 <= circuit.by_name["r1"].resistance <= 1100
    assert circuit.by_name["r1"].resistance != 1000
    assert circuit.by_name["r2"].resistance == 1000
    circuit.vary(rng, "gauss")
    assert 810 <= circuit.by_name["r1"].resistance <= 1210
