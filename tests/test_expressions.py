import math

import pytest

from ohmlab.expressions import (
    ExpressionError, Scope, derivative, evaluate, evaluate_node, expression_text, fold,
    leaves, names_in, parse_expression, signals_in, split_tokens, substitute, table_lookup,
    table_slope,
)


@pytest.mark.parametrize("text, value", [
    ("1+2*3", 7.0),
    ("(1+2)*3", 9.0),
    ("2^3^2", 512.0),
    ("2**3", 8.0),
    ("-2^2", -4.0),
    ("10/4", 2.5),
    ("1k + 1", 1001.0),
    ("4u7 * 1meg", 4.7),
    ("sqrt(16)", 4.0),
    ("max(1, 3) + min(1, 3)", 4.0),
    ("abs(-2) + sgn(-5)", 1.0),
    ("step(1) + step(-1)", 1.0),
    ("pi", math.pi),
    ("log10(1000)", 3.0),
    ("exp(ln(5))", 5.0),
    ("limit(5, 0, 2)", 2.0),
    ("limit(-5, 0, 2)", 0.0),
    ("table(0.5, 0, 0, 1, 10)", 5.0),
    ("table(9, 0, 0, 1, 10)", 10.0),
])
def test_evaluate(text, value):
    assert evaluate(text) == pytest.approx(value)


def test_params_and_child_scope():
    scope = Scope({"r": 1000.0})
    assert evaluate("r*2", scope) == 2000.0
    child = scope.child({"c": 1e-6})
    assert evaluate("1/(r*c)", child) == pytest.approx(1000.0)
    assert "c" not in scope.params


def test_user_function_is_inlined():
    scope = Scope()
    scope.functions["par"] = (["a", "b"], parse_expression("a*b/(a+b)"))
    assert evaluate("par(2k, 2k)", scope) == pytest.approx(1000.0)


@pytest.mark.parametrize("text, message", [
    ("1 +", "end"),
    ("foo", "unknown parameter 'foo'"),
    ("bar(1)", "unknown function 'bar'"),
    ("sqrt(1, 2)", "needs 1 argument"),
    ("1/0", "division by zero"),
    ("1 $ 2", "bad character '$'"),
    ("table(1, 2)", "needs x and then pairs"),
    ("sqrt(-1)", "bad argument for function 'sqrt'"),
])
def test_errors(text, message):
    with pytest.raises(ExpressionError) as info:
        evaluate(text)
    assert message in str(info.value)


def test_split_tokens():
    assert split_tokens("2*v(a)") == [("number", "2"), ("op", "*"), ("name", "v"),
                                      ("op", "("), ("name", "a"), ("op", ")")]


def test_signals_need_signal_mode():
    tree = parse_expression("v(a) - v(b, c) + i(v1)", signals=True)
    assert signals_in(tree) == {("v", "a"), ("v", "b"), ("v", "c"), ("i", "v1")}
    with pytest.raises(ExpressionError):
        parse_expression("v(a, b, c)", signals=True)


def test_evaluate_node_with_signals():
    tree = parse_expression("2*v(a) + i(v1)", signals=True)
    values = {("v", "a"): 3.0, ("i", "v1"): 0.5}
    assert evaluate_node(tree, {}, values.get) == 6.5


def test_tree_helpers():
    tree = parse_expression("a*b + c")
    assert names_in(tree) == {"a", "b", "c"}
    assert len(leaves(tree)) == 3
    replaced = substitute(tree, {"a": ("num", 2.0)})
    assert names_in(replaced) == {"b", "c"}


def test_fold():
    assert fold(parse_expression("2*3")) == ("num", 6.0)
    assert fold(parse_expression("x*1")) == ("name", "x")
    assert fold(parse_expression("0*x")) == ("num", 0.0)
    assert fold(parse_expression("x+0")) == ("name", "x")
    assert fold(parse_expression("-(2)")) == ("num", -2.0)


@pytest.mark.parametrize("text, point, slope", [
    ("X*X", 3.0, 6.0),
    ("X^3", 2.0, 12.0),
    ("2^X", 1.0, 2 * math.log(2)),
    ("1/X", 2.0, -0.25),
    ("exp(2*X)", 0.0, 2.0),
    ("sin(X)", 0.0, 1.0),
    ("cos(X)", 0.0, 0.0),
    ("tan(X)", 0.0, 1.0),
    ("atan(X)", 1.0, 0.5),
    ("sqrt(X)", 4.0, 0.25),
    ("ln(X)", 2.0, 0.5),
    ("log10(X)", 1.0, 1 / math.log(10)),
    ("abs(X)", -2.0, -1.0),
    ("max(X, 1)", 3.0, 1.0),
    ("min(X, 1)", 3.0, 0.0),
    ("pow(X, 2)", 3.0, 6.0),
    ("limit(X, 0, 1)", 0.5, 1.0),
    ("limit(X, 0, 1)", 2.0, 0.0),
    ("table(X, 0, 0, 1, 4, 2, 5)", 1.5, 1.0),
])
def test_derivative_matches_numbers(text, point, slope):
    tree = parse_expression(text.replace("X", "v(x)"), signals=True)
    d = derivative(tree, ("v", "x"))
    assert evaluate_node(d, {}, lambda key: point) == pytest.approx(slope)


def test_table_helpers():
    assert table_lookup(-1, 0, 1, 1, 3) == 1
    assert table_slope(0.5, 0, 1, 1, 3) == 2
    assert table_slope(5, 0, 1, 1, 3) == 0
    with pytest.raises(ValueError):
        table_lookup(0, 1, 0, 0, 1)


@pytest.mark.parametrize("text", [
    "a - (b - c)", "a - b - c", "-a ^ 2", "(-a) ^ 2", "-(a + b) * 2", "(a ^ b) ^ c", "a / (b * c)",
    "v(x) * 2 + i(v1)", "max(1, -a)", "2 ^ -1", "x * -3",
])
def test_expression_text_round_trip(text):
    tree = parse_expression(text, signals=True)
    assert parse_expression(expression_text(tree), signals=True) == tree


def test_expression_text_numbers():
    assert expression_text(("num", 2.0)) == "2"
    assert expression_text(("num", 1e-9)) == "1e-09"
