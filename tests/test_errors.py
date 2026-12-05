from ohmlab.errors import ConvergenceError, NetlistError, OhmlabError, SolverError, suggest


def test_netlist_error_shows_line():
    assert str(NetlistError("bad thing", 7)) == "line 7: bad thing"
    assert str(NetlistError("bad thing")) == "bad thing"


def test_netlist_error_keeps_parts():
    error = NetlistError("msg", "lib.cir:3")
    assert error.message == "msg"
    assert error.line == "lib.cir:3"
    assert str(error) == "line lib.cir:3: msg"


def test_error_classes():
    assert issubclass(NetlistError, OhmlabError)
    assert issubclass(ConvergenceError, SolverError)
    assert issubclass(SolverError, OhmlabError)


def test_suggest():
    assert suggest("r11", ["r1", "c1"]) == ", did you mean 'r1'?"
    assert suggest("zzz", ["r1", "c1"]) == ""
    assert suggest("x", []) == ""
