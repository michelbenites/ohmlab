from dataclasses import dataclass, field

from .cards import CardReader, card_from_line
from .directives import ANALYSIS_PARSERS, StepSpec, parse_ic, parse_mc, parse_measure, parse_print, parse_step, parse_wc
from .errors import NetlistError, suggest
from .expressions import ExpressionError, Scope, evaluate, parse_expression
from .models import parse_model
from .tokenizer import tokenize
from .units import parse_value


KNOWN_COMMANDS = list(ANALYSIS_PARSERS) + [
    ".print", ".measure", ".meas", ".options", ".option", ".temp", ".ic", ".nodeset",
    ".step", ".mc", ".wc", ".model", ".param", ".func", ".global", ".subckt", ".ends", ".include", ".end",
]


@dataclass
class SubcktDef:
    name: str
    ports: list
    defaults: dict
    line: int
    cards: list = field(default_factory=list)


@dataclass
class Netlist:
    title: str
    cards: list = field(default_factory=list)
    subckts: dict = field(default_factory=dict)
    scope: Scope = field(default_factory=Scope)
    models: dict = field(default_factory=dict)
    analyses: list = field(default_factory=list)
    prints: list = field(default_factory=list)
    measures: list = field(default_factory=list)
    options: dict = field(default_factory=dict)
    initial: dict = field(default_factory=dict)
    initial_line: int = None
    nodeset: dict = field(default_factory=dict)
    nodeset_line: int = None
    step: object = None
    mc: object = None
    wc: object = None
    # directive cards as written, flatten prints them again
    directives: list = field(default_factory=list)
    # reads files named in the netlist, like pwl file=wave.csv
    loader: object = None
    # nodes with the same name inside every subcircuit, like vdd
    globals: set = field(default_factory=set)


def parse_params(reader, scope, fixed):
    if reader.at_end():
        raise reader.error(".param needs name=value")
    while not reader.at_end():
        if not reader.next_is_pair():
            raise reader.error(f"expected name=value, found '{reader.peek().text}'")
        name, token = reader.pair()
        if token.kind not in ("word", "expr"):
            raise reader.error(f"bad value for parameter '{name}'")
        if name in fixed:
            # .step gives this value, the netlist value is not used
            continue
        try:
            scope.params[name] = evaluate(token.text, scope)
        except ExpressionError as exc:
            raise reader.error(str(exc)) from None


def parse_function(reader, scope):
    name = reader.word("a function name")
    token = reader.take("'(' and argument names")
    if token.kind != "lparen":
        raise reader.error(f"expected '(' after function name '{name}'")
    params = []
    while True:
        token = reader.take("')' after the arguments")
        if token.kind == "rparen":
            break
        if token.kind != "word" or not token.text[0].isalpha():
            raise reader.error(f"bad argument name '{token.text}' in function '{name}'")
        params.append(token.text)
    token = reader.take("the function body")
    if token.kind == "equals":
        token = reader.take("the function body")
    reader.finish()
    if token.kind not in ("word", "expr"):
        raise reader.error(f"bad body for function '{name}'")
    try:
        body = parse_expression(token.text, scope)
    except ExpressionError as exc:
        raise reader.error(str(exc)) from None
    scope.functions[name] = (params, body)


def parse_globals(reader, names):
    if reader.at_end():
        raise reader.error(".global needs at least one node name")
    while not reader.at_end():
        node = reader.node()
        if node == "0":
            raise reader.error("ground is global already, do not list it in .global")
        names.add(node)


def parse_subckt_header(reader):
    name = reader.word("a subcircuit name")
    ports = []
    defaults = {}
    while not reader.at_end():
        if reader.next_is_word("params:"):
            reader.pos += 1
            continue
        if reader.next_is_pair():
            key, token = reader.pair()
            defaults[key] = token
            continue
        ports.append(reader.node())
    if not ports:
        raise reader.error(f"subcircuit '{name}' needs at least one port")
    if "0" in ports:
        raise reader.error(f"subcircuit '{name}' can not use ground as a port")
    if len(set(ports)) != len(ports):
        raise reader.error(f"subcircuit '{name}' has the same port two times")
    return SubcktDef(name, ports, defaults, reader.card.line)


def option_value(token):
    if token.kind != "word":
        return token.text
    try:
        return parse_value(token.text)
    except ValueError:
        return token.text


def parse_options(reader, options):
    if reader.at_end():
        raise reader.error(".options needs name=value")
    while not reader.at_end():
        if not reader.next_is_pair():
            raise reader.error(f"expected name=value, found '{reader.peek().text}'")
        key, token = reader.pair()
        if token.kind == "expr":
            options[key] = (reader.token_value(token, key), reader.card.line)
        else:
            options[key] = (option_value(token), reader.card.line)


def parse_temp(netlist, reader):
    # one value sets the temperature, more values run the netlist at each one
    values = [reader.number("temperature")]
    while not reader.at_end():
        values.append(reader.number("temperature"))
    if len(values) == 1:
        netlist.options["temp"] = (values[0], reader.card.line)
        return
    set_step(netlist, reader, StepSpec("temp", values, reader.card.line))


def set_step(netlist, reader, step):
    if netlist.step is not None:
        raise reader.error(f"only one .step or .temp list is allowed, first one is on line {netlist.step.line}")
    netlist.step = step


def parse_directive(netlist, reader):
    name = reader.card.name
    if name in ANALYSIS_PARSERS:
        netlist.analyses.append(ANALYSIS_PARSERS[name](reader))
    elif name == ".print":
        netlist.prints.append(parse_print(reader))
    elif name in (".measure", ".meas"):
        netlist.measures.append(parse_measure(reader))
    elif name in (".options", ".option"):
        parse_options(reader, netlist.options)
    elif name == ".temp":
        parse_temp(netlist, reader)
    elif name == ".ic":
        netlist.initial.update(parse_ic(reader))
        netlist.initial_line = reader.card.line
    elif name == ".nodeset":
        netlist.nodeset.update(parse_ic(reader))
        netlist.nodeset_line = reader.card.line
    elif name == ".step":
        set_step(netlist, reader, parse_step(reader))
    elif name in (".mc", ".wc"):
        key = name[1:]
        if getattr(netlist, key) is not None:
            raise reader.error(f"only one {name} is allowed, first one is on line {getattr(netlist, key).line}")
        setattr(netlist, key, parse_mc(reader) if key == "mc" else parse_wc(reader))
    elif name == ".model":
        model = parse_model(reader)
        if model.name in netlist.models:
            first = netlist.models[model.name].line
            raise reader.error(f"model '{model.name}' is already defined on line {first}")
        netlist.models[model.name] = model
    else:
        raise reader.error(f"unknown command '{name}'{suggest(name, KNOWN_COMMANDS)}")


def read_structure(netlist, lines, fixed):
    directives = []
    subckt = None
    for line in lines:
        card = card_from_line(line)
        card.scope = netlist.scope
        if card.name == ".subckt":
            if subckt is not None:
                raise NetlistError(".subckt inside another .subckt is not allowed", card.line)
            subckt = parse_subckt_header(CardReader(card))
            if subckt.name in netlist.subckts:
                first = netlist.subckts[subckt.name].line
                raise NetlistError(f"subcircuit '{subckt.name}' is already defined on line {first}", card.line)
        elif card.name == ".ends":
            if subckt is None:
                raise NetlistError(".ends without .subckt", card.line)
            names = [t.text for t in card.tokens]
            if names and names != [subckt.name]:
                raise NetlistError(f".ends name '{' '.join(names)}' does not match '{subckt.name}'", card.line)
            netlist.subckts[subckt.name] = subckt
            subckt = None
        elif subckt is not None:
            if card.name.startswith("."):
                raise NetlistError(f"'{card.name}' is not allowed inside .subckt", card.line)
            subckt.cards.append(card)
        elif card.name == ".param":
            parse_params(CardReader(card), netlist.scope, fixed)
        elif card.name == ".func":
            parse_function(CardReader(card), netlist.scope)
        elif card.name == ".global":
            parse_globals(CardReader(card), netlist.globals)
        elif card.name.startswith("."):
            directives.append(card)
        else:
            netlist.cards.append(card)
    if subckt is not None:
        raise NetlistError(f"subcircuit '{subckt.name}' has no .ends", subckt.line)
    return directives


def parse_netlist(text, fixed_params=None, loader=None):
    title, lines = tokenize(text, loader)
    netlist = Netlist(title, loader=loader)
    fixed = dict(fixed_params or {})
    netlist.scope.params.update(fixed)
    netlist.directives = read_structure(netlist, lines, fixed)
    for card in netlist.directives:
        parse_directive(netlist, CardReader(card))
    return netlist
