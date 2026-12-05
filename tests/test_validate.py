import pytest

from helpers import prepared
from ohmlab.errors import NetlistError
from ohmlab.validate import UnionFind


def error_of(*lines):
    with pytest.raises(NetlistError) as info:
        prepared(*lines)
    return str(info.value)


def test_union_find():
    groups = UnionFind()
    assert groups.union("a", "b")
    assert groups.union("b", "c")
    assert not groups.union("a", "c")
    assert groups.find("a") == groups.find("c")
    assert groups.find("z") == "z"


def test_no_ground():
    assert error_of("V1 a b 1", "R1 a b 1", ".op") == (
        "circuit has no ground, connect at least one element to node 0"
    )


def test_floating_node():
    assert error_of("V1 a 0 1", "R1 a 0 1", "R2 x y 1", ".op") == (
        "line 4: node 'x' is floating, it has no connection to ground"
    )


def test_no_dc_path():
    message = error_of("V1 a 0 1", "C1 a b 1u", "C2 b 0 1u", ".op")
    assert message == "line 3: node 'b' has no dc path to ground (only capacitors or current sources)"


def test_capacitor_only_node_is_fine_with_uic():
    assert prepared("V1 a 0 1", "C1 a b 1u", "C2 b 0 1u", ".tran 1u 10u uic").warnings == []


def test_voltage_loop():
    assert error_of("V1 a 0 1", "V2 a 0 2", "R1 a 0 1", ".op") == (
        "line 3: loop of voltage sources or inductors is closed by 'v2'"
    )
    assert "closed by 'l1'" in error_of("V1 a 0 1", "L1 a 0 1m", ".op")


def test_inductor_loop_is_fine_with_uic():
    assert prepared("V1 a 0 1", "L1 a 0 1m", "R1 a 0 1", ".tran 1u 10u uic")


def test_dc_source_must_exist():
    assert error_of("Vin a 0 1", "R1 a 0 1", ".dc vim 0 1 1") == (
        "line 4: .dc source 'vim' is not defined, did you mean 'vin'?"
    )
    assert "source 'r9' is not defined" in error_of("V1 a 0 1", "R1 a 0 1", ".dc v1 0 1 1 r9 1 2 1")
    assert prepared("V1 a 0 1", "R1 a 0 1", ".dc temp 0 50 25")


def test_single_connection_warning():
    p = prepared("V1 a 0 1", "R1 a 0 1", "R2 a b 1", ".op")
    assert p.warnings == ["line 4: node 'b' has only one connection"]


def test_unused_model_and_subckt_warnings():
    p = prepared(
        ".model used d", ".model idle d", ".subckt part a", "R1 a 0 1", ".ends",
        ".subckt inner a", "R1 a 0 1", ".ends", ".subckt outer a", "X1 a inner", ".ends",
        "V1 a 0 1", "D1 a 0 used", "X1 a part", ".op",
    )
    assert p.warnings == [
        "line 3: model 'idle' is never used",
        "line 10: subcircuit 'outer' is never used",
    ]


def test_models_used_only_by_default_are_fine():
    assert prepared("V1 a 0 1", "R1 a b 1", "D1 b 0", ".op").warnings == []
