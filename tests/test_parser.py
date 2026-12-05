import pytest

from ohmlab.errors import NetlistError
from ohmlab.parser import parse_netlist


def parse(*lines, **options):
    return parse_netlist("title\n" + "\n".join(lines) + "\n", **options)


def error_of(*lines):
    with pytest.raises(NetlistError) as info:
        parse(*lines)
    return str(info.value)


def test_cards_and_directives_are_split():
    netlist = parse("R1 a 0 1k", ".op", "V1 a 0 1")
    assert netlist.title == "title"
    assert [c.name for c in netlist.cards] == ["r1", "v1"]
    assert [c.name for c in netlist.directives] == [".op"]
    assert netlist.analyses[0].kind == "op"


def test_params_use_earlier_params():
    netlist = parse(".param r=1k c={r*2}", ".param d={c+1}")
    assert netlist.scope.params == {"r": 1000.0, "c": 2000.0, "d": 2001.0}


def test_fixed_params_win():
    netlist = parse(".param r=1k c={r*2}", fixed_params={"r": 5.0})
    assert netlist.scope.params["r"] == 5.0
    assert netlist.scope.params["c"] == 10.0


@pytest.mark.parametrize("line, message", [
    (".param", ".param needs name=value"),
    (".param r 1k", "expected name=value, found 'r'"),
    (".param r={x*2}", "unknown parameter 'x'"),
    (".param r=(", "bad value for parameter 'r'"),
])
def test_param_errors(line, message):
    assert message in error_of(line)


def test_function():
    netlist = parse(".func par(a b) {a*b/(a+b)}", ".param r={par(2k, 2k)}")
    assert netlist.scope.params["r"] == pytest.approx(1000.0)
    netlist = parse(".func twice(x) = {2*x}", ".param y={twice(3)}")
    assert netlist.scope.params["y"] == 6.0


@pytest.mark.parametrize("line, message", [
    (".func f x {x}", "expected '(' after function name 'f'"),
    (".func f(1) {x}", "bad argument name '1'"),
    (".func f(x) (", "bad body for function 'f'"),
    (".func f(x) {x +}", "end"),
])
def test_function_errors(line, message):
    assert message in error_of(line)


def test_options_and_temp():
    netlist = parse(".options reltol=1e-4 method=gear gmin={1e-12*10}", ".temp 50")
    assert netlist.options["reltol"] == (1e-4, 2)
    assert netlist.options["method"] == ("gear", 2)
    assert netlist.options["gmin"][0] == pytest.approx(1e-11)
    assert netlist.options["temp"] == (50.0, 3)
    assert ".options needs name=value" in error_of(".options")
    assert "expected name=value, found 'x'" in error_of(".option x")


def test_temp_list_becomes_step():
    step = parse(".temp 0 27 85").step
    assert (step.target, step.values) == ("temp", [0.0, 27.0, 85.0])
    assert "only one .step or .temp list" in error_of(".temp 0 1", ".step param r 1 2 1")


def test_only_one_of_each():
    assert "only one .mc is allowed, first one is on line 2" in error_of(".mc 2", ".mc 3")
    assert "only one .wc is allowed" in error_of(".wc", ".wc")


def test_models():
    netlist = parse(".model dd d (is=1e-12 n=2)", ".model sw1 sw ron=2")
    assert netlist.models["dd"]["n"] == 2.0
    assert netlist.models["sw1"]["ron"] == 2.0
    assert "model 'dd' is already defined on line 2" in error_of(".model dd d", ".model dd d")


def test_unknown_command_hint():
    assert error_of(".tarn 1 2") == "line 2: unknown command '.tarn', did you mean '.tran'?"


def test_subckt_structure():
    netlist = parse(".subckt div a b params: r=1k", "R1 a b {r}", ".ends div", "X1 in 0 div")
    sub = netlist.subckts["div"]
    assert sub.ports == ["a", "b"]
    assert list(sub.defaults) == ["r"]
    assert [c.name for c in sub.cards] == ["r1"]
    assert [c.name for c in netlist.cards] == ["x1"]


@pytest.mark.parametrize("lines, message", [
    ((".subckt a p", ".subckt b q", ".ends", ".ends"), ".subckt inside another .subckt"),
    ((".ends",), ".ends without .subckt"),
    ((".subckt a p", ".ends b"), ".ends name 'b' does not match 'a'"),
    ((".subckt a p", ".op", ".ends"), "'.op' is not allowed inside .subckt"),
    ((".subckt a p",), "subcircuit 'a' has no .ends"),
    ((".subckt a",), "needs at least one port"),
    ((".subckt a 0", ".ends"), "can not use ground as a port"),
    ((".subckt a p p", ".ends"), "same port two times"),
    ((".subckt a p", ".ends", ".subckt a q", ".ends"), "subcircuit 'a' is already defined on line 2"),
])
def test_subckt_errors(lines, message):
    assert message in error_of(*lines)


def test_loader_is_kept():
    def loader(name, line):
        return "R9 a 0 1\n"

    netlist = parse(".include x.cir", loader=loader)
    assert netlist.loader is loader
    assert netlist.cards[0].line == "x.cir:1"


def test_global_nodes_keep_their_name_in_subcircuits():
    from ohmlab.subckt import expand
    netlist = parse(".global vdd", ".subckt load a", "R1 a vdd 1k", "R2 a mid 1k", ".ends", "X1 n load")
    assert netlist.globals == {"vdd"}
    cards = {card.name: [t.text for t in card.tokens] for card in expand(netlist)}
    assert cards["r1.x1"][:2] == ["n", "vdd"]
    assert cards["r2.x1"][:2] == ["n", "x1.mid"]


def test_global_errors():
    assert ".global needs at least one node name" in error_of(".global")
    assert "ground is global already" in error_of(".global gnd")
