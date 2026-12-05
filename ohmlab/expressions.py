import math
import re

import numpy as np

from .units import parse_value


def unit_step(x):
    return 1.0 if x > 0 else 0.0


def sign(x):
    return (x > 0) - (x < 0)


def table_points(pairs):
    xs, ys = pairs[0::2], pairs[1::2]
    if any(b <= a for a, b in zip(xs, xs[1:])):
        raise ValueError("table x values must go up")
    return xs, ys


def table_lookup(x, *pairs):
    # straight lines between the points, flat after the ends
    xs, ys = table_points(pairs)
    return float(np.interp(x, xs, ys))


def table_slope(x, *pairs):
    xs, ys = table_points(pairs)
    if len(xs) < 2 or x <= xs[0] or x >= xs[-1]:
        return 0.0
    k = int(np.searchsorted(xs, x)) - 1
    return (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k])


FUNCTIONS = {
    "sqrt": (1, math.sqrt),
    "exp": (1, math.exp),
    "ln": (1, math.log),
    "log": (1, math.log),
    "log10": (1, math.log10),
    "sin": (1, math.sin),
    "cos": (1, math.cos),
    "tan": (1, math.tan),
    "atan": (1, math.atan),
    "abs": (1, abs),
    "sgn": (1, sign),
    "step": (1, unit_step),
    "min": (2, min),
    "max": (2, max),
    "pow": (2, math.pow),
    "limit": (3, lambda x, low, high: min(max(x, low), high)),
    # None means x and then pairs of points
    "table": (None, table_lookup),
    "dtable": (None, table_slope),
}
CONSTANTS = {"pi": math.pi}
BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
}

TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<number>(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?[a-zµ]*\d*)"
    r"|(?P<name>[a-z_][a-z0-9_.#]*)"
    r"|(?P<op>\*\*|[-+*/^(),])"
    r")"
)

ZERO = ("num", 0.0)
ONE = ("num", 1.0)


class ExpressionError(ValueError):
    pass


class Scope:
    def __init__(self, params=None, functions=None):
        self.params = dict(params or {})
        self.functions = {} if functions is None else functions

    def child(self, extra):
        return Scope({**self.params, **extra}, self.functions)


def split_tokens(text):
    tokens = []
    pos = 0
    text = text.lower().strip()
    while pos < len(text):
        match = TOKEN.match(text, pos)
        if not match or match.end() == pos:
            raise ExpressionError(f"bad character '{text[pos:].strip()[0]}' in expression")
        pos = match.end()
        if match.lastgroup is not None:
            tokens.append((match.lastgroup, match.group(match.lastgroup)))
    return tokens


def map_leaves(node, change):
    kind = node[0]
    if kind in ("num", "name", "sig"):
        return change(node)
    if kind == "neg":
        return ("neg", map_leaves(node[1], change))
    if kind == "call":
        return ("call", node[1], [map_leaves(a, change) for a in node[2]])
    return (kind, map_leaves(node[1], change), map_leaves(node[2], change))


def leaves(node):
    found = []
    map_leaves(node, lambda leaf: found.append(leaf) or leaf)
    return found


def substitute(node, mapping):
    return map_leaves(node, lambda leaf: mapping.get(leaf[1], leaf) if leaf[0] == "name" else leaf)


class ExpressionParser:
    def __init__(self, text, scope, signals):
        self.text = text
        self.tokens = split_tokens(text)
        self.pos = 0
        self.scope = scope or Scope()
        self.signals = signals

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return (None, None)

    def take(self):
        token = self.peek()
        if token[0] is None:
            raise ExpressionError(f"expression '{self.text}' ends too early")
        self.pos += 1
        return token

    def expect(self, op):
        kind, text = self.take()
        if kind != "op" or text != op:
            raise ExpressionError(f"expected '{op}' in expression '{self.text}'")

    def parse(self):
        if not self.tokens:
            raise ExpressionError("empty expression")
        node = self.sum()
        if self.peek()[0] is not None:
            raise ExpressionError(f"unexpected '{self.peek()[1]}' in expression '{self.text}'")
        return node

    def sum(self):
        node = self.product()
        while self.peek() in (("op", "+"), ("op", "-")):
            kind = "add" if self.take()[1] == "+" else "sub"
            node = (kind, node, self.product())
        return node

    def product(self):
        node = self.unary()
        while self.peek() in (("op", "*"), ("op", "/")):
            kind = "mul" if self.take()[1] == "*" else "div"
            node = (kind, node, self.unary())
        return node

    def unary(self):
        # minus is weaker than power: -2^2 = -4
        if self.peek() == ("op", "-"):
            self.take()
            return ("neg", self.unary())
        if self.peek() == ("op", "+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        base = self.primary()
        if self.peek() in (("op", "^"), ("op", "**")):
            self.take()
            # power is right associative: 2^3^2 = 2^9
            return ("pow", base, self.unary())
        return base

    def primary(self):
        kind, text = self.take()
        if kind == "number":
            try:
                return ("num", parse_value(text))
            except ValueError:
                raise ExpressionError(f"bad number '{text}' in expression") from None
        if kind == "name":
            if self.peek() == ("op", "("):
                return self.call(text)
            return ("name", text)
        if (kind, text) == ("op", "("):
            node = self.sum()
            self.expect(")")
            return node
        raise ExpressionError(f"unexpected '{text}' in expression '{self.text}'")

    def arguments(self):
        self.expect("(")
        args = [self.sum()]
        while self.peek() == ("op", ","):
            self.take()
            args.append(self.sum())
        self.expect(")")
        return args

    def signal(self, name):
        self.expect("(")
        args = []
        while True:
            kind, text = self.take()
            if kind in ("name", "number"):
                args.append("0" if text == "gnd" else text)
            elif (kind, text) == ("op", ")"):
                break
            elif (kind, text) != ("op", ","):
                raise ExpressionError(f"bad name '{text}' inside {name}()")
        if name == "i" and len(args) == 1:
            return ("sig", ("i", args[0]))
        if name == "v" and len(args) == 1:
            return ("sig", ("v", args[0]))
        if name == "v" and len(args) == 2:
            return ("sub", ("sig", ("v", args[0])), ("sig", ("v", args[1])))
        raise ExpressionError(f"bad signal {name}({','.join(args)})")

    def call(self, name):
        if self.signals and name in ("v", "i"):
            return self.signal(name)
        if name in self.scope.functions:
            params, body = self.scope.functions[name]
            args = self.arguments()
            if len(args) != len(params):
                raise ExpressionError(f"function '{name}' needs {len(params)} argument(s)")
            return substitute(body, dict(zip(params, args)))
        if name not in FUNCTIONS:
            raise ExpressionError(f"unknown function '{name}'")
        args = self.arguments()
        count = FUNCTIONS[name][0]
        if count is None and (len(args) < 3 or len(args) % 2 == 0):
            raise ExpressionError(f"function '{name}' needs x and then pairs like {name}(x, 0, 0, 1, 2)")
        if count is not None and len(args) != count:
            raise ExpressionError(f"function '{name}' needs {count} argument(s)")
        return ("call", name, args)


def parse_expression(text, scope=None, signals=False):
    return ExpressionParser(text, scope, signals).parse()


def evaluate_node(node, names, signals=None):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "name":
        if node[1] in names:
            return names[node[1]]
        if node[1] in CONSTANTS:
            return CONSTANTS[node[1]]
        raise ExpressionError(f"unknown parameter '{node[1]}'")
    if kind == "sig":
        return signals(node[1])
    if kind == "neg":
        return -evaluate_node(node[1], names, signals)
    if kind == "call":
        args = [evaluate_node(a, names, signals) for a in node[2]]
        try:
            return float(FUNCTIONS[node[1]][1](*args))
        except (ValueError, OverflowError):
            raise ExpressionError(f"bad argument for function '{node[1]}'") from None
    a = evaluate_node(node[1], names, signals)
    b = evaluate_node(node[2], names, signals)
    if kind in BINARY:
        return BINARY[kind](a, b)
    if kind == "div":
        if b == 0:
            raise ExpressionError("division by zero in expression")
        return a / b
    try:
        return math.pow(a, b)
    except (OverflowError, ValueError):
        raise ExpressionError("bad power in expression") from None


def evaluate(text, scope=None):
    scope = scope or Scope()
    return evaluate_node(parse_expression(text, scope), scope.params)


def fold(node):
    # make constant parts into one number, keep trees small
    kind = node[0]
    if kind in ("num", "name", "sig"):
        return node
    if kind == "neg":
        inner = fold(node[1])
        return ("num", -inner[1]) if inner[0] == "num" else ("neg", inner)
    if kind == "call":
        args = [fold(a) for a in node[2]]
        if all(a[0] == "num" for a in args):
            return ("num", evaluate_node(("call", node[1], args), {}))
        return ("call", node[1], args)
    a, b = fold(node[1]), fold(node[2])
    if a[0] == "num" and b[0] == "num":
        return ("num", evaluate_node((kind, a, b), {}))
    if kind == "add" and a == ZERO:
        return b
    if kind in ("add", "sub") and b == ZERO:
        return a
    if kind == "mul" and (a == ZERO or b == ZERO):
        return ZERO
    if kind == "mul" and a == ONE:
        return b
    if kind in ("mul", "div") and b == ONE:
        return a
    return (kind, a, b)


PRECEDENCE = {"add": 1, "sub": 1, "mul": 2, "div": 2, "neg": 3, "pow": 4}
OPERATORS = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "^"}


def number_text(value):
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def expression_text(node, outer=0):
    # tree back to text, it only adds the brackets that are needed
    kind = node[0]
    if kind == "num":
        text = number_text(node[1])
        return f"({text})" if node[1] < 0 and outer else text
    if kind == "name":
        return node[1]
    if kind == "sig":
        return f"{node[1][0]}({node[1][1]})"
    if kind == "call":
        return f"{node[1]}({', '.join(expression_text(a) for a in node[2])})"
    level = PRECEDENCE[kind]
    if kind == "neg":
        text = "-" + expression_text(node[1], level)
    else:
        # left side can share the level, right side needs more except for + and *
        right = level if kind in ("add", "mul") else level + 1
        left = level + 1 if kind == "pow" else level
        text = f"{expression_text(node[1], left)} {OPERATORS[kind]} {expression_text(node[2], right)}"
    return f"({text})" if level < outer else text


def signals_in(node):
    return {leaf[1] for leaf in leaves(node) if leaf[0] == "sig"}


def names_in(node):
    return {leaf[1] for leaf in leaves(node) if leaf[0] == "name"}


def derivative_of_call(name, args, key):
    a = args[0]
    da = derivative(a, key)
    rules = {
        "sqrt": lambda: ("div", da, ("mul", ("num", 2.0), ("call", "sqrt", [a]))),
        "exp": lambda: ("mul", ("call", "exp", [a]), da),
        "ln": lambda: ("div", da, a),
        "log": lambda: ("div", da, a),
        "log10": lambda: ("div", da, ("mul", a, ("num", math.log(10)))),
        "sin": lambda: ("mul", ("call", "cos", [a]), da),
        "cos": lambda: ("neg", ("mul", ("call", "sin", [a]), da)),
        "tan": lambda: ("div", da, ("pow", ("call", "cos", [a]), ("num", 2.0))),
        "atan": lambda: ("div", da, ("add", ONE, ("mul", a, a))),
        "abs": lambda: ("mul", ("call", "sgn", [a]), da),
        "sgn": lambda: ZERO,
        "step": lambda: ZERO,
        "dtable": lambda: ZERO,
        "table": lambda: ("mul", ("call", "dtable", args), da),
        # limit only moves while x is between the ends
        "limit": lambda: ("mul", ("mul", ("call", "step", [("sub", a, args[1])]),
                                  ("call", "step", [("sub", args[2], a)])), da),
    }
    if name in rules:
        return rules[name]()
    b = args[1]
    if name == "pow":
        return derivative(("pow", a, b), key)
    db = derivative(b, key)
    # min and max follow the side that wins
    first = ("call", "step", [("sub", b, a) if name == "min" else ("sub", a, b)])
    return ("add", ("mul", first, da), ("mul", ("sub", ONE, first), db))


def derivative(node, key):
    kind = node[0]
    if kind in ("num", "name"):
        return ZERO
    if kind == "sig":
        return ONE if node[1] == key else ZERO
    if kind == "neg":
        return fold(("neg", derivative(node[1], key)))
    if kind == "call":
        return fold(derivative_of_call(node[1], node[2], key))
    a, b = node[1], node[2]
    da, db = derivative(a, key), derivative(b, key)
    if kind in ("add", "sub"):
        result = (kind, da, db)
    elif kind == "mul":
        result = ("add", ("mul", da, b), ("mul", a, db))
    elif kind == "div":
        result = ("div", ("sub", ("mul", da, b), ("mul", a, db)), ("mul", b, b))
    elif db == ZERO:
        result = ("mul", ("mul", b, ("pow", a, ("sub", b, ONE))), da)
    else:
        # d(a^b) = a^b * (db ln a + b da / a)
        result = ("mul", node, ("add", ("mul", db, ("call", "ln", [a])), ("div", ("mul", b, da), a)))
    return fold(result)
