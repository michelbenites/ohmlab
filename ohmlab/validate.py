from collections import Counter

from .errors import NetlistError, suggest
from .subckt import instance_parts


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a, b):
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return False
        self.parent[root_a] = root_b
        return True


def needs_operating_point(analyses):
    # only .tran with uic and .four can work without it
    return any((a.kind == "tran" and not a.uic) or a.kind not in ("tran", "four") for a in analyses)


def check_ground(circuit):
    if "0" not in circuit.node_lines:
        raise NetlistError("circuit has no ground, connect at least one element to node 0")


def check_reach(circuit, link_name, message):
    groups = UnionFind()
    for element in circuit.elements:
        for a, b in getattr(element, link_name)():
            groups.union(a, b)
    ground = groups.find("0")
    for node in circuit.external_nodes():
        if groups.find(node) != ground:
            raise NetlistError(message.format(node=node), circuit.node_lines[node])


def check_voltage_loops(circuit, needs_op):
    groups = UnionFind()
    for element in circuit.elements:
        if element.reactive and not needs_op:
            continue
        for a, b in element.voltage_links():
            if not groups.union(a, b):
                raise NetlistError(
                    f"loop of voltage sources or inductors is closed by '{element.name}'",
                    element.line,
                )


def check_analyses(circuit, analyses):
    for analysis in analyses:
        if analysis.kind != "dc":
            continue
        names = [analysis.source] + ([analysis.outer.name] if analysis.outer else [])
        for name in names:
            # the parser already checked the first letter of the name
            if name != "temp" and name not in circuit.by_name:
                hint = suggest(name, circuit.by_name)
                raise NetlistError(f".dc source '{name}' is not defined{hint}", analysis.line)


def single_connections(circuit):
    count = Counter(node for e in circuit.elements for node in e.nodes)
    return [
        f"line {circuit.node_lines[node]}: node '{node}' has only one connection"
        for node in circuit.external_nodes()
        if count[node] == 1
    ]


def unused_definitions(netlist, circuit):
    # models and subcircuits that nobody uses, most often a typo in a name
    used_models = {e.model.name for e in circuit.elements if hasattr(e, "model")}
    called = {
        instance_parts(card)[1]
        for card in netlist.cards + [c for sub in netlist.subckts.values() for c in sub.cards]
        if card.kind == "x"
    }
    warnings = [
        f"line {m.line}: model '{m.name}' is never used"
        for m in netlist.models.values() if m.name not in used_models
    ]
    warnings += [
        f"line {s.line}: subcircuit '{s.name}' is never used"
        for s in netlist.subckts.values() if s.name not in called
    ]
    return warnings


def validate(circuit, analyses):
    check_ground(circuit)
    check_reach(circuit, "links", "node '{node}' is floating, it has no connection to ground")
    needs_op = needs_operating_point(analyses)
    if needs_op:
        check_reach(
            circuit,
            "dc_links",
            "node '{node}' has no dc path to ground (only capacitors or current sources)",
        )
    check_voltage_loops(circuit, needs_op)
    check_analyses(circuit, analyses)
    return single_connections(circuit)
