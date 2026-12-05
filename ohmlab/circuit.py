from collections import Counter

import numpy as np

from .cards import CardReader
from .elements import ELEMENT_TYPES
from .errors import NetlistError, suggest
from .subckt import expand


class Layout:
    def __init__(self, circuit):
        self.circuit = circuit
        names = list(circuit.node_names)
        self.internal = {}
        for element in circuit.elements:
            if element.internal_count:
                start = len(names)
                names += [f"{element.name}#{k + 1}" for k in range(element.internal_count)]
                self.internal[element.name] = list(range(start, len(names)))
        self.node_names = names
        self.node_count = len(names) - 1
        self.node_numbers = {name: i for i, name in enumerate(names)}
        self.branches = {}
        self.unknown_names = [f"v({n})" for n in names[1:]]
        for element in circuit.elements:
            if element.branch_count:
                self.branches[element.name] = len(self.unknown_names)
                extra = [f"i({element.name}#{k + 1})" for k in range(1, element.branch_count)]
                self.unknown_names += [f"i({element.name})"] + extra
        self.size = len(self.unknown_names)

    def has_node(self, name):
        return name in self.node_numbers

    def node_index(self, name):
        # ground has no unknown, it gives -1
        return self.node_numbers[name] - 1

    def internal_indexes(self, element):
        return [n - 1 for n in self.internal.get(element.name, [])]

    def branch_index(self, name):
        return self.branches[name]

    def error(self, message, owner):
        return NetlistError(message, owner.line)

    def find_element(self, name, owner):
        if name not in self.circuit.by_name:
            hint = suggest(name, self.circuit.by_name)
            raise self.error(f"element '{name}' used by '{owner.name}' is not defined{hint}", owner)
        return self.circuit.by_name[name]

    def branch_of(self, name, owner):
        self.find_element(name, owner)
        if name not in self.branches:
            raise self.error(f"'{name}' has no branch current, use a voltage source to sense the current", owner)
        return self.branches[name]


class Circuit:
    def __init__(self, title):
        self.title = title
        self.elements = []
        self.by_name = {}
        self.node_names = ["0"]
        self.node_lines = {}
        self.layout = None
        self.nodeset = {}
        self.stats = Counter()

    def add(self, element):
        if element.name in self.by_name:
            first = self.by_name[element.name].line
            raise NetlistError(f"duplicate name '{element.name}', first used on line {first}", element.line)
        self.by_name[element.name] = element
        self.elements.append(element)
        for node in element.nodes:
            if node not in self.node_lines:
                self.node_lines[node] = element.line
                if node != "0":
                    self.node_names.append(node)

    def finish(self):
        self.layout = Layout(self)
        for element in self.elements:
            element.bind(self.layout)

    @property
    def nonlinear(self):
        return any(e.nonlinear for e in self.elements)

    def external_nodes(self):
        return self.node_names[1:]

    def first_guess(self):
        # start of newton for the operating point, .nodeset can help it
        x = np.zeros(self.layout.size)
        for node, value in self.nodeset.items():
            x[self.layout.node_index(node)] = value
        return x

    def setup(self, options):
        for element in self.elements:
            element.setup(options)

    def toleranced(self):
        return [e for e in self.elements if e.tolerance > 0]

    def vary(self, rng, distribution):
        for element in self.toleranced():
            if distribution == "gauss":
                # tol is 3 sigma, the rare values outside are cut
                deviation = float(np.clip(rng.normal(0.0, 1.0 / 3.0), -1.0, 1.0))
            else:
                deviation = rng.uniform(-1.0, 1.0)
            element.move(deviation)


def build_circuit(netlist):
    circuit = Circuit(netlist.title)
    for card in expand(netlist):
        cls = ELEMENT_TYPES.get(card.kind)
        if cls is None:
            raise NetlistError(f"unknown element type '{card.kind}' in '{card.name}'", card.line)
        circuit.add(cls.parse(CardReader(card, netlist.loader), netlist.models))
    if not circuit.elements:
        raise NetlistError("netlist has no elements")
    circuit.finish()
    return circuit
