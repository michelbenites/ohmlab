import numpy as np
import pytest

from helpers import prepared, result_of, simulate
from ohmlab.errors import NetlistError
from ohmlab.probes import apply_part, check_probe, expand_wildcards, parse_probe

DIVIDER = ("V1 a 0 10", "R1 a b 1k", "R2 b 0 1k", "C1 b 0 1u", ".op")


def test_parse_probe_forms():
    probe = parse_probe("VDB(Out)")
    assert (probe.text, probe.quantity, probe.part, probe.args) == ("vdb(out)", "v", "db", ["out"])
    assert parse_probe("v(a, gnd)").args == ["a", "0"]
    assert parse_probe("i(r1)").quantity == "i"
    assert parse_probe("p(r1)").quantity == "p"
    assert parse_probe("{v(a)*2}").quantity == "e"


@pytest.mark.parametrize("text, message", [
    ("x(a)", "bad signal 'x(a)'"),
    ("v(a,b,c)", "too many nodes"),
    ("i(a,b)", "needs one element name"),
    ("pdb(r1)", "has no parts like m or db"),
    ("{v(a)*k}", "can only use v(), i() and numbers, not 'k'"),
    ("{v(a)*}", "bad signal {v(a)*}"),
])
def test_parse_probe_errors(text, message):
    with pytest.raises(NetlistError) as info:
        parse_probe(text, 4)
    assert message in str(info.value)


def test_check_probe():
    circuit = prepared(*DIVIDER).circuit
    check_probe(parse_probe("v(a,b)"), circuit)
    check_probe(parse_probe("{v(a) - i(v1)}"), circuit)
    with pytest.raises(NetlistError, match="unknown node 'bb' in 'v\\(bb\\)', did you mean 'b'"):
        check_probe(parse_probe("v(bb)"), circuit)
    with pytest.raises(NetlistError, match="unknown element 'r3'"):
        check_probe(parse_probe("i(r3)"), circuit)
    with pytest.raises(NetlistError, match="only works for elements with two nodes"):
        check_probe(parse_probe("p(e1)"), prepared("V1 a 0 1", "E1 b 0 a 0 2", "R1 b 0 1", ".op").circuit)


def test_values_at_op():
    result = result_of(simulate(*DIVIDER), "op")
    assert result.value_at("v(b)") == pytest.approx(5)
    assert result.value_at("v(a,b)") == pytest.approx(5)
    assert result.value_at("i(v1)") == pytest.approx(-5e-3)
    assert result.value_at("i(r1)") == pytest.approx(5e-3)
    assert result.value_at("p(r1)") == pytest.approx(25e-3)
    assert result.value_at("p(v1)") == pytest.approx(-50e-3)
    assert result.value_at("{v(b)*i(r1)}") == pytest.approx(25e-3)


def test_ac_parts():
    lines = ("V1 a 0 ac 1", "R1 a b 1k", "C1 b 0 1u", ".ac list 159.155")
    result = result_of(simulate(*lines), "ac")
    assert result.value_at("vm(b)", 159.155) == pytest.approx(2 ** -0.5, rel=1e-4)
    assert result.value_at("vdb(b)", 159.155) == pytest.approx(-3.0103, abs=1e-3)
    assert result.value_at("vp(b)", 159.155) == pytest.approx(-45, abs=0.01)
    assert result.value_at("vr(b)", 159.155) == pytest.approx(0.5, rel=1e-3)
    assert result.value_at("vi(b)", 159.155) == pytest.approx(-0.5, rel=1e-3)
    assert result.value_at("v(b)", 159.155) == pytest.approx(2 ** -0.5, rel=1e-4)
    with pytest.raises(NetlistError, match="p\\(r1\\) is not available in .ac"):
        result.signal("p(r1)")


def test_group_delay_of_rc():
    lines = ("V1 a 0 ac 1", "R1 a b 1k", "C1 b 0 1u", ".ac dec 50 1 10")
    result = result_of(simulate(*lines), "ac")
    # at low frequency the delay is close to rc
    assert result.value_at("vg(b)", 1.0) == pytest.approx(1e-3, rel=1e-2)


def test_apply_part_edge_cases():
    assert list(apply_part(np.array([1.0, 2.0]), "", [0, 1])) == [1.0, 2.0]
    assert list(apply_part(np.array([1j]), "g", [1.0])) == [0.0]


def test_current_not_available():
    result = result_of(simulate("V1 a 0 1", "R1 a b 1", "L1 b 0 1m", "L2 c 0 1m", "R2 c 0 1", "K1 l1 l2 0.5", ".op"), "op")
    with pytest.raises(NetlistError, match="current of 'k1' is not available"):
        result.signal("i(k1)")


def test_expression_error_is_reported():
    result = result_of(simulate("V1 a 0 0", "R1 a 0 1", ".op"), "op")
    with pytest.raises(NetlistError, match="can not compute"):
        result.signal("{1/v(a)}")


def test_wildcards():
    circuit = prepared(*DIVIDER).circuit
    names = expand_wildcards(["v(*)", "i(*)", "p(*)", "v(a)"], circuit)
    assert names[:2] == ["v(a)", "v(b)"]
    assert "i(c1)" in names and "p(r2)" in names
    assert names[-1] == "v(a)"
