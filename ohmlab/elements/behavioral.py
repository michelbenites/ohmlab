from ..errors import ConvergenceError
from ..expressions import (
    CONSTANTS, ExpressionError, derivative, evaluate_node, expression_text, fold, map_leaves,
    names_in, parse_expression, signals_in, substitute,
)
from .base import Element, node_value

FREE_NAMES = {"time"} | set(CONSTANTS)


def rename_signals(tree, card):
    # inside a subcircuit v(mid) must point to x1.mid
    def change(leaf):
        if leaf[0] != "sig":
            return leaf
        kind, name = leaf[1]
        return ("sig", (kind, card.map_node(name) if kind == "v" else card.map_ref(name)))
    return map_leaves(tree, change)


class Behavioral(Element):
    kind = "b"

    def __init__(self, name, nodes, line, mode, tree):
        super().__init__(name, nodes, line)
        self.mode = mode
        self.tree = tree
        self.signals = sorted(signals_in(tree))
        self.partials = [derivative(tree, key) for key in self.signals]
        self.branch_count = 1 if mode == "v" else 0
        self.nonlinear = bool(self.signals)
        self.columns = []
        self.slopes = [0.0] * len(self.signals)

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(2)
        if not reader.next_is_word("v", "i") or not reader.next_is_pair():
            raise reader.error(f"'{reader.card.name}' needs v={{expression}} or i={{expression}}")
        mode, token = reader.pair()
        reader.finish()
        if token.kind not in ("word", "expr"):
            raise reader.error(f"bad expression in '{reader.card.name}'")
        scope = reader.card.scope
        try:
            tree = rename_signals(parse_expression(token.text, scope, signals=True), reader.card)
            known = {n: ("num", v) for n, v in scope.params.items()}
            tree = fold(substitute(tree, known))
        except ExpressionError as exc:
            raise reader.error(str(exc)) from None
        unknown = names_in(tree) - FREE_NAMES
        if unknown:
            raise reader.error(f"unknown parameter '{sorted(unknown)[0]}' in '{reader.card.name}'")
        return cls(reader.card.name, nodes, reader.card.line, mode, tree)

    def bind(self, layout):
        super().bind(layout)
        self.columns = []
        for kind, name in self.signals:
            if kind == "i":
                self.columns.append(layout.branch_of(name, self))
            elif layout.has_node(name):
                self.columns.append(layout.node_index(name))
            else:
                raise layout.error(f"unknown node '{name}' in '{self.name}'", self)

    def evaluate(self, ctx):
        values = {key: ctx.voltage(col) for key, col in zip(self.signals, self.columns)}
        names = {"time": ctx.time or 0.0}
        try:
            value = evaluate_node(self.tree, names, values.get)
            slopes = [evaluate_node(p, names, values.get) for p in self.partials]
        except ExpressionError as exc:
            raise ConvergenceError(f"'{self.name}': {exc}") from None
        return value, slopes, [values[key] for key in self.signals]

    def stamp_slopes(self, system, slopes):
        a, b = self.index[0], self.index[1]
        for col, slope in zip(self.columns, slopes):
            if self.mode == "v":
                system.add(self.branch, col, -slope)
            else:
                system.add(a, col, slope)
                system.add(b, col, -slope)
        if self.mode == "v":
            system.voltage_branch(a, b, self.branch)

    def stamp(self, system, ctx):
        value, slopes, points = self.evaluate(ctx)
        self.slopes = slopes
        self.stamp_slopes(system, slopes)
        constant = value - sum(s * p for s, p in zip(slopes, points))
        if self.mode == "v":
            system.add_rhs(self.branch, constant)
        else:
            system.current(self.index[0], self.index[1], constant)

    def stamp_ac(self, system, omega):
        self.stamp_slopes(system, self.slopes)

    def output(self, x, time):
        values = {key: node_value(x, col) for key, col in zip(self.signals, self.columns)}
        return evaluate_node(self.tree, {"time": time}, values.get)

    def current(self, x):
        return x[self.branch] if self.mode == "v" else self.output(x, 0.0)

    def current_series(self, solutions, sweep, kind):
        if self.mode == "v":
            return super().current_series(solutions, sweep, kind)
        if kind == "ac":
            # small signal current is not kept, only the slopes
            return None
        times = sweep if kind == "tran" else [0.0] * len(solutions)
        return [self.output(row, t) for row, t in zip(solutions, times)]

    def dc_links(self):
        return self.links() if self.mode == "v" else []

    def voltage_links(self):
        return self.links() if self.mode == "v" else []

    def value_text(self):
        return f"{self.mode}={{{expression_text(self.tree)}}}"
