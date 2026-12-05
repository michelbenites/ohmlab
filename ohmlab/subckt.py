from .cards import GROUND_NAMES, Card
from .elements import ELEMENT_TYPES
from .errors import NetlistError, suggest
from .expressions import ExpressionError, evaluate
from .tokenizer import Token

MAX_DEPTH = 20


def instance_parts(card):
    # x1 n1 n2 ... subname k=v ...: find where the name=value pairs start
    tokens = card.tokens
    first_pair = len(tokens)
    for i in range(len(tokens) - 1):
        if tokens[i + 1].kind == "equals":
            first_pair = i
            break
    head = tokens[:first_pair]
    if len(head) < 2 or any(t.kind != "word" for t in head):
        raise NetlistError(f"'{card.name}' needs nodes and then a subcircuit name", card.line)
    pairs = []
    pos = first_pair
    while pos < len(tokens):
        if pos + 2 >= len(tokens):
            raise NetlistError(f"bad parameter list in '{card.name}'", card.line)
        key, equals, value = tokens[pos], tokens[pos + 1], tokens[pos + 2]
        if key.kind != "word" or equals.kind != "equals" or value.kind not in ("word", "expr"):
            raise NetlistError(f"bad parameter list in '{card.name}'", card.line)
        pairs.append((key.text, value))
        pos += 3
    return [t.text for t in head[:-1]], head[-1].text, pairs


def value_of(token, scope, line):
    try:
        return evaluate(token.text, scope)
    except ExpressionError as exc:
        raise NetlistError(str(exc), line) from None


def rename(body, path, node_map, scope):
    card = Card(f"{body.name}.{path}", body.kind, list(body.tokens), body.line, scope, path, node_map)
    if body.kind == "x":
        count, refs = len(instance_parts(body)[0]), 0
    elif body.kind in ELEMENT_TYPES:
        count = ELEMENT_TYPES[body.kind].node_count
        refs = ELEMENT_TYPES[body.kind].ref_count
    else:
        count, refs = 0, 0
    tokens = card.tokens
    for i in range(min(count + refs, len(tokens))):
        if tokens[i].kind != "word":
            continue
        text = tokens[i].text
        tokens[i] = Token("word", card.map_node(text) if i < count else card.map_ref(text))
    return card


def expand_card(card, netlist, flat, stack):
    if card.kind != "x":
        flat.append(card)
        return
    nodes, subname, pairs = instance_parts(card)
    if subname not in netlist.subckts:
        hint = suggest(subname, netlist.subckts)
        raise NetlistError(f"subcircuit '{subname}' is not defined{hint}", card.line)
    if subname in stack:
        raise NetlistError(f"subcircuit '{subname}' calls itself", card.line)
    if len(stack) >= MAX_DEPTH:
        raise NetlistError("subcircuits are nested too deep", card.line)
    definition = netlist.subckts[subname]
    if len(nodes) != len(definition.ports):
        raise NetlistError(
            f"'{card.name}' has {len(nodes)} nodes but subcircuit '{subname}' "
            f"has {len(definition.ports)} ports",
            card.line,
        )
    values = {}
    for key, token in definition.defaults.items():
        values[key] = value_of(token, netlist.scope, definition.line)
    for key, token in pairs:
        if key not in definition.defaults:
            raise NetlistError(f"subcircuit '{subname}' has no parameter '{key}'", card.line)
        values[key] = value_of(token, card.scope, card.line)
    # global nodes keep their name, the ports of this subcircuit come after and win
    node_map = {name: name for name in netlist.globals}
    node_map.update(zip(definition.ports, ["0" if n in GROUND_NAMES else n for n in nodes]))
    scope = netlist.scope.child(values)
    path = card.name if card.prefix is None else f"{card.prefix}.{card.name.split('.')[0]}"
    for body in definition.cards:
        expand_card(rename(body, path, node_map, scope), netlist, flat, stack + [subname])


def expand(netlist):
    flat = []
    for card in netlist.cards:
        expand_card(card, netlist, flat, [])
    return flat
