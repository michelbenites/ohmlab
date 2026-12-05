import pytest

from ohmlab.cards import Card, CardReader, card_from_line
from ohmlab.errors import NetlistError
from ohmlab.expressions import Scope
from ohmlab.tokenizer import tokenize


def reader_for(text, scope=None, loader=None):
    _, lines = tokenize("title\n" + text + "\n")
    card = card_from_line(lines[0])
    if scope is not None:
        card.scope = scope
    return CardReader(card, loader)


def test_card_from_line():
    reader = reader_for("R1 a b 1k")
    assert reader.card.name == "r1"
    assert reader.card.kind == "r"
    assert reader.card.line == 2


def test_nodes_and_ground_names():
    reader = reader_for("R1 a GND 1k")
    assert reader.nodes(2) == ["a", "0"]
    assert reader.number("resistance") == 1000.0
    reader.finish()


def test_number_from_expression_and_errors():
    reader = reader_for("R1 a b {r*2} abc", Scope({"r": 5.0}))
    reader.nodes(2)
    assert reader.number("resistance") == 10.0
    with pytest.raises(NetlistError, match="line 2: bad value 'abc' for capacitance"):
        reader.number("capacitance")
    with pytest.raises(NetlistError, match="'r1' needs value, but the line ends"):
        reader.number("value")


def test_expression_error_has_line():
    reader = reader_for("R1 a b {nope}")
    reader.nodes(2)
    with pytest.raises(NetlistError, match="line 2: unknown parameter 'nope'"):
        reader.number("resistance")


def test_peek_and_checks():
    reader = reader_for("V1 a 0 dc 5 ac=1")
    reader.nodes(2)
    assert reader.next_is_word("dc")
    assert not reader.next_is_number()
    reader.pos += 1
    assert reader.next_is_number()
    reader.number("dc")
    assert reader.next_is_pair()
    assert reader.pair()[0] == "ac"
    assert reader.at_end()
    assert reader.peek() is None


def test_group():
    reader = reader_for("V1 a 0 sin(0 1 1k)")
    reader.nodes(2)
    reader.word("waveform")
    assert reader.group("sin") == [0.0, 1.0, 1000.0]
    bad = reader_for("V1 a 0 sin 0")
    bad.nodes(2)
    bad.word("waveform")
    with pytest.raises(NetlistError, match="expected '\\(' after sin"):
        bad.group("sin")


def test_numeric_pairs():
    reader = reader_for("C1 a b 1u ic=2 tol=0.1")
    reader.nodes(2)
    reader.number("c")
    assert reader.numeric_pairs(("ic", "tol")) == {"ic": 2.0, "tol": 0.1}
    reader = reader_for("C1 a b 1u xx=2")
    reader.nodes(2)
    reader.number("c")
    with pytest.raises(NetlistError, match="unknown parameter 'xx' for 'c1'"):
        reader.numeric_pairs(("ic",))
    reader = reader_for("C1 a b 1u 2")
    reader.nodes(2)
    reader.number("c")
    with pytest.raises(NetlistError, match="expected name=value, found '2'"):
        reader.numeric_pairs()


def test_probe():
    reader = reader_for(".print dc v(a, gnd) i(v1) {v(a)*2} v a")
    reader.word("kind")
    assert reader.probe() == "v(a,0)"
    assert reader.probe() == "i(v1)"
    assert reader.probe() == "{v(a)*2}"
    with pytest.raises(NetlistError, match="expected '\\(' after 'v'"):
        reader.probe()


def test_probe_needs_a_name():
    reader = reader_for(".print dc v()")
    reader.word("kind")
    with pytest.raises(NetlistError, match="needs a node or element name"):
        reader.probe()


def test_finish_reports_extra_tokens():
    reader = reader_for("R1 a b 1k extra")
    reader.nodes(2)
    reader.number("r")
    with pytest.raises(NetlistError, match="unexpected 'extra' at end of 'r1'"):
        reader.finish()


def test_load_needs_loader():
    with pytest.raises(NetlistError, match="only works when the netlist is a file"):
        reader_for("V1 a 0 pwl file=x.csv").load("x.csv")
    assert reader_for("R1 a b 1", loader=lambda name, line: "data").load("x") == "data"


def test_card_mapping_in_subcircuit():
    card = Card("r1.x1", "r", [], 3, prefix="x1", node_map={"p": "in"})
    assert card.map_node("p") == "in"
    assert card.map_node("mid") == "x1.mid"
    assert card.map_node("gnd") == "0"
    assert card.map_ref("v1") == "v1.x1"
    top = Card("r1", "r", [], 3)
    assert top.map_node("mid") == "mid"
    assert top.map_ref("v1") == "v1"
