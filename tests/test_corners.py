import pytest

from helpers import netlist, prepared, result_of, simulate
from ohmlab import directives
from ohmlab.errors import NetlistError

EVERY_PART = (
    "V1 a 0 5", "R1 a b 1k", "C1 b 0 1u", "L1 b c 1m", "R2 c 0 1k", "I1 0 d 1m", "R3 d 0 1k",
    "E1 e 0 b 0 2", "R4 e 0 1k", "G1 0 g b 0 1m", "R5 g 0 1k", "F1 0 f v1 0.1", "R6 f 0 1k",
    "H1 h 0 v1 100", "R7 h 0 1k", "B1 j 0 v={v(b)*2}", "R8 j 0 1k", "D1 a k dd", "R9 k 0 1k",
    "Q1 a m 0 qq", "R10 a m 100k", "M1 a n 0 0 nm", "R11 n 0 1", "S1 a o a 0 sm", "R12 o 0 1k",
    "W1 p 0 v1 cm", "R13 a p 1k", "U1 0 q r", "R14 r q 1k", "R15 b q 1k",
    "T1 s 0 t 0 z0=50 td=1n", "R16 a s 50", "R17 t 0 50",
    ".model dd d", ".model qq npn", ".model nm nmos", ".model sm sw vt=1", ".model cm csw it=-1m",
    ".op",
)


def test_every_part_describes_itself():
    texts = {e.name: e.describe() for e in prepared(*EVERY_PART).circuit.elements}
    assert texts["r1"] == "r1 a b 1 kOhm"
    assert texts["c1"] == "c1 b 0 1 uF"
    assert texts["l1"] == "l1 b c 1 mH"
    assert texts["v1"] == "v1 a 0 dc 5 V"
    assert texts["e1"] == "e1 e 0 b 0 gain 2"
    assert texts["g1"] == "g1 0 g b 0 gm 0.001 S"
    assert texts["f1"] == "f1 0 f 0.1 x i(v1)"
    assert texts["h1"] == "h1 h 0 100 x i(v1)"
    assert texts["b1"] == "b1 j 0 v={v(b) * 2}"
    assert texts["d1"] == "d1 a k model dd"
    assert texts["q1"] == "q1 a m 0 npn model qq"
    assert texts["m1"] == "m1 a n 0 0 nmos model nm, w/l = 1"
    assert texts["s1"] == "s1 a o a 0 model sm, off"
    assert texts["w1"] == "w1 p 0 model cm, off, sense i(v1)"
    assert texts["u1"] == "u1 0 q r model default opamp"
    assert texts["t1"] == "t1 s 0 t 0 z0 50 Ohm, td 1 ns"


def test_currents_of_controlled_sources_and_transistors():
    lines = ("V1 a 0 2", "R0 a 0 1k", "G1 0 g a 0 1m", "R1 g 0 1k", "F1 0 f v1 -2", "R2 f 0 1k",
             "Vc c 0 5", "Vb b 0 0.7", "Q1 c b 0 qq", ".model qq npn", ".op")
    op = result_of(simulate(*lines), "op")
    # the current goes from the first node (ground) through the part into node g
    assert op.value_at("i(g1)") == pytest.approx(2e-3)
    assert op.value_at("i(f1)") == pytest.approx(4e-3)
    assert op.value_at("i(q1)") > 0


def test_current_source_with_the_first_node_not_ground():
    table = result_of(simulate("I1 a 0 dc 1m", "R1 a 0 1k", ".tf v(a) i1"), "tf")
    # the source takes current out of node a, so the gain is negative
    assert dict((row[0], row[1]) for row in table.rows)["v(a)/i1"] == pytest.approx(-1000)


def test_transmission_line_with_a_step_longer_than_the_delay():
    lines = ("V1 a 0 pulse(0 1 0 0.1n 0.1n 1)", "R1 a b 50", "T1 b 0 c 0 z0=50 td=1n", "R2 c 0 50",
             ".options step=fixed", ".tran 5n 50n 0 5n")
    tran = result_of(simulate(*lines), "tran")
    assert tran.value_at("v(c)", 50e-9) == pytest.approx(0.5, abs=0.05)


def test_measures_on_a_falling_sweep_and_short_windows():
    lines = ("V1 a 0 1", "R1 a 0 1k", ".dc v1 2 0 -1", ".measure dc at1 find v(a) at=1",
             ".measure dc top max v(a)", ".measure dc one deriv v(a) at=1")
    found = {m.name: m.value for m in simulate(*lines).measures}
    assert found == {"at1": 1.0, "top": 2.0, "one": pytest.approx(1.0)}
    single = simulate("V1 a 0 1", "R1 a 0 1k", ".dc v1 1 1 1", ".measure dc s deriv v(a) at=1").measures[0]
    assert single.problem == "deriv needs at least two points"
    short = simulate("V1 a 0 1", "R1 a 0 1k", ".tran 1m 2m", ".measure tran m avg v(a) from=2m to=3m").measures[0]
    assert short.problem == "window is too short for avg or rms"


def test_option_with_a_bad_token():
    with pytest.raises(NetlistError, match="option 'method' must be trap or euler or gear, not '\\('"):
        prepared("V1 a 0 1", "R1 a 0 1", ".options method=(", ".op")


# subcircuit corners

def test_subcircuit_errors_in_the_body_and_the_call():
    with pytest.raises(NetlistError, match="bad parameter list in 'x1'"):
        prepared(".subckt s a", "R1 a 0 1", ".ends", "X1 n s k=", ".op")
    with pytest.raises(NetlistError, match="unknown element type 'z' in 'z1.x1'"):
        prepared(".subckt s a", "Z1 a 0", ".ends", "X1 n s", ".op")
    with pytest.raises(NetlistError, match="expected a node name, found 'x'"):
        prepared(".subckt s a params: x=1", "R1 a {x} 1", ".ends", "X1 n s", ".op")


def test_subcircuits_nested_too_deep():
    lines = [".subckt s0 a", "R1 a 0 1", ".ends"]
    for level in range(1, 22):
        lines += [f".subckt s{level} a", f"X1 a s{level - 1}", ".ends"]
    with pytest.raises(NetlistError, match="subcircuits are nested too deep"):
        prepared(*lines, "V1 n 0 1", "X1 n s21", ".op")


# parser corners

def test_card_reader_errors():
    with pytest.raises(NetlistError, match="expected a node name, found '='"):
        prepared("V1 a = 1", ".op")
    with pytest.raises(NetlistError, match="expected resistance, found '='"):
        prepared("V1 a 0 1", "R1 a 0 =", ".op")
    with pytest.raises(NetlistError, match="bad name '2' inside 'v\\(...\\)'|bad name"):
        prepared("V1 a 0 1", "R1 a 0 1", ".print op v({2})", ".op")
    assert prepared("V1 a 0 {2}", "R1 a 0 1", ".op").circuit.by_name["v1"].dc == 2.0


def test_directive_corners(monkeypatch):
    with pytest.raises(NetlistError, match="expected name=value, found '3'"):
        prepared("V1 a 0 1", "R1 a 0 1", ".op", ".mc 5 3")
    with pytest.raises(NetlistError, match="param needs an expression"):
        prepared("V1 a 0 1", "R1 a 0 1", ".op", ".measure op x param=(")
    with pytest.raises(NetlistError, match=".ac has too many points"):
        prepared("V1 a 0 1", "R1 a 0 1", ".ac dec 1000000 1 10")
    monkeypatch.setattr(directives, "MAX_POINTS", 3)
    with pytest.raises(NetlistError, match=".dc has too many points"):
        prepared("V1 a 0 1", "R1 a 0 1", ".dc v1 list 1 2 3 4")


def test_netlist_without_a_trailing_directive_parses():
    assert prepared("V1 a 0 1", "R1 a 0 1", ".op").circuit.by_name["r1"].nodes == ["a", "0"]
    assert netlist("R1 a 0 1").endswith(".end\n")
