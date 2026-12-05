import re
from dataclasses import dataclass

import numpy as np

from .errors import NetlistError, suggest
from .expressions import CONSTANTS, ExpressionError, evaluate_node, names_in, parse_expression, signals_in

PROBE = re.compile(r"^([vip])(m|p|db|r|i|g)?\((.+)\)$")
TINY = 1e-300


@dataclass
class Probe:
    text: str
    quantity: str
    part: str
    args: list
    tree: tuple = None


def parse_expression_probe(text, line):
    body = text[1:-1].strip()
    try:
        tree = parse_expression(body, signals=True)
    except ExpressionError as exc:
        raise NetlistError(f"bad signal {text}: {exc}", line) from None
    free = names_in(tree) - set(CONSTANTS)
    if free:
        raise NetlistError(f"signal {text} can only use v(), i() and numbers, not '{sorted(free)[0]}'", line)
    return Probe("{" + body.lower() + "}", "e", "", [], tree)


def parse_probe(text, line=None):
    clean = text.strip().lower()
    if clean.startswith("{") and clean.endswith("}"):
        return parse_expression_probe(clean, line)
    match = PROBE.match(clean)
    if not match:
        raise NetlistError(f"bad signal '{text}', use v(node), v(a,b), i(element), p(element) or {{expression}}", line)
    quantity, part, inner = match.groups()
    args = [a.strip() for a in inner.split(",")]
    if quantity == "v" and len(args) > 2:
        raise NetlistError(f"'{text}' has too many nodes", line)
    if quantity in "ip" and len(args) != 1:
        raise NetlistError(f"'{text}' needs one element name", line)
    if quantity == "p" and part:
        raise NetlistError(f"power '{text}' has no parts like m or db, use p(element)", line)
    args = ["0" if a == "gnd" else a for a in args]
    return Probe(f"{quantity}{part or ''}({','.join(args)})", quantity, part or "", args)


def has_current(element, circuit):
    zero = np.zeros((1, circuit.layout.size))
    return element.current_series(zero, np.zeros(1), "op") is not None


def expand_wildcards(names, circuit):
    # v(*) gives all nodes, i(*) and p(*) all two node elements with a known current
    out = []
    for name in names:
        clean = name.strip().lower()
        if clean == "v(*)":
            out += [f"v({node})" for node in circuit.external_nodes()]
        elif clean in ("i(*)", "p(*)"):
            out += [
                f"{clean[0]}({e.name})" for e in circuit.elements
                if len(e.nodes) == 2 and has_current(e, circuit)
            ]
        else:
            out.append(name)
    return out


def simple_probe(key):
    kind, name = key
    return Probe(f"{kind}({name})", kind, "", [name])


def check_probe(probe, circuit, line=None):
    if probe.quantity == "e":
        for key in signals_in(probe.tree):
            check_probe(simple_probe(key), circuit, line)
    elif probe.quantity == "v":
        for node in probe.args:
            if not circuit.layout.has_node(node) or "#" in node:
                hint = suggest(node, circuit.node_names)
                raise NetlistError(f"unknown node '{node}' in '{probe.text}'{hint}", line)
    elif probe.args[0] not in circuit.by_name:
        hint = suggest(probe.args[0], circuit.by_name)
        raise NetlistError(f"unknown element '{probe.args[0]}' in '{probe.text}'{hint}", line)
    elif probe.quantity == "p" and len(circuit.by_name[probe.args[0]].nodes) != 2:
        raise NetlistError(f"'{probe.text}' only works for elements with two nodes", line)


def node_column(solutions, layout, node):
    index = layout.node_index(node)
    if index < 0:
        return np.zeros(solutions.shape[0], dtype=solutions.dtype)
    return solutions[:, index]


def expression_values(probe, circuit, solutions, sweep, kind):
    columns = {key: raw_values(simple_probe(key), circuit, solutions, sweep, kind) for key in signals_in(probe.tree)}
    values = []
    for i in range(solutions.shape[0]):
        try:
            values.append(evaluate_node(probe.tree, {}, lambda key: columns[key][i]))
        except (ExpressionError, TypeError) as exc:
            raise NetlistError(f"can not compute {probe.text}: {exc}") from None
    return np.array(values)


def raw_values(probe, circuit, solutions, sweep, kind):
    layout = circuit.layout
    if probe.quantity == "e":
        return expression_values(probe, circuit, solutions, sweep, kind)
    if probe.quantity == "v":
        values = node_column(solutions, layout, probe.args[0])
        if len(probe.args) == 2:
            values = values - node_column(solutions, layout, probe.args[1])
        return values
    element = circuit.by_name[probe.args[0]]
    if probe.quantity == "p":
        return power_values(element, circuit, solutions, sweep, kind)
    values = element.current_series(solutions, sweep, kind)
    if values is None:
        raise NetlistError(
            f"current of '{element.name}' is not available here, "
            "put a 0 V source in series to measure it"
        )
    return np.asarray(values)


def power_values(element, circuit, solutions, sweep, kind):
    # power taken by the element, it is negative when the element gives power
    if kind == "ac":
        raise NetlistError(f"p({element.name}) is not available in .ac, use v() and i()")
    a, b = element.nodes
    drop = node_column(solutions, circuit.layout, a) - node_column(solutions, circuit.layout, b)
    current = raw_values(simple_probe(("i", element.name)), circuit, solutions, sweep, kind)
    return drop * current


def apply_part(values, part, sweep):
    if part == "":
        # plain v() of a complex signal means magnitude, like spice .print
        return np.abs(values) if np.iscomplexobj(values) else np.asarray(values, dtype=float)
    if part == "m":
        return np.abs(values)
    if part == "p":
        return np.degrees(np.angle(values))
    if part == "db":
        return 20 * np.log10(np.maximum(np.abs(values), TINY))
    if part == "r":
        return np.real(values).astype(float)
    if part == "i":
        return np.imag(values).astype(float)
    # group delay: minus the slope of the phase over omega
    if len(sweep) < 2:
        return np.zeros(len(values))
    return -np.gradient(np.unwrap(np.angle(values)), 2 * np.pi * np.asarray(sweep))


def evaluate_probe(probe, circuit, solutions, sweep, kind):
    return apply_part(raw_values(probe, circuit, solutions, sweep, kind), probe.part, sweep)
