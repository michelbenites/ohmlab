import pytest

from ohmlab.errors import NetlistError
from ohmlab.parser import parse_netlist
from ohmlab.subckt import expand, instance_parts

HALF = [
    ".subckt half a b params: r=1k",
    "R1 a m {r}",
    "R2 m b {r}",
    "F1 0 m vs 1",
    "Vs m m2 0",
    ".ends",
]


def flat(*lines):
    netlist = parse_netlist("title\n" + "\n".join(lines) + "\n")
    return {card.name: card for card in expand(netlist)}


def texts(card):
    return [t.text for t in card.tokens]


def test_instance_names_nodes_and_refs():
    cards = flat(*HALF, "X1 in 0 half r=2k")
    assert set(cards) == {"r1.x1", "r2.x1", "f1.x1", "vs.x1"}
    assert texts(cards["r1.x1"]) == ["in", "x1.m", "r"]
    assert texts(cards["f1.x1"])[:3] == ["0", "x1.m", "vs.x1"]
    assert cards["r1.x1"].scope.params["r"] == 2000.0
    assert cards["r1.x1"].kind == "r"


def test_default_params():
    assert flat(*HALF, "X1 in 0 half")["r1.x1"].scope.params["r"] == 1000.0


def test_nested_paths():
    cards = flat(*HALF, ".subckt quarter p q", "X1 p n half", "X2 n q half", ".ends", "Xa in 0 quarter")
    assert "r1.xa.x1" in cards
    assert texts(cards["r2.xa.x1"])[:2] == ["xa.x1.m", "xa.n"]
    assert texts(cards["f1.xa.x2"])[2] == "vs.xa.x2"


def test_instance_parts():
    netlist = parse_netlist("title\nX1 a b sub k=1 j={2}\n")
    nodes, name, pairs = instance_parts(netlist.cards[0])
    assert nodes == ["a", "b"] and name == "sub"
    assert [key for key, _ in pairs] == ["k", "j"]


@pytest.mark.parametrize("lines, message", [
    (("X1 a",), "'x1' needs nodes and then a subcircuit name"),
    (("X1 a b half k=1 2",), "bad parameter list in 'x1'"),
    (("X1 a b half r=)",), "bad parameter list in 'x1'"),
    (("X1 a b hlf",), "subcircuit 'hlf' is not defined, did you mean 'half'?"),
    (("X1 a half",), "'x1' has 1 nodes but subcircuit 'half' has 2 ports"),
    (("X1 a b half q=1",), "subcircuit 'half' has no parameter 'q'"),
    (("X1 a b half r={nope}",), "unknown parameter 'nope'"),
])
def test_errors(lines, message):
    with pytest.raises(NetlistError) as info:
        flat(*HALF, *lines)
    assert message in str(info.value)


def test_recursion_is_found():
    with pytest.raises(NetlistError, match="subcircuit 'loop' calls itself"):
        flat(".subckt loop a", "X1 a loop", ".ends", "X1 n loop")


def test_port_named_like_a_global_wins():
    cards = flat(".global vdd", ".subckt s vdd x", "R1 vdd x 1k", ".ends", "X1 p q s")
    assert texts(cards["r1.x1"])[:2] == ["p", "q"]
