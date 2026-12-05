from dataclasses import dataclass, field

from .errors import NetlistError
from .expressions import ExpressionError, Scope, evaluate
from .units import parse_value

GROUND_NAMES = ("0", "gnd")


@dataclass
class Card:
    name: str
    kind: str
    tokens: list
    line: int
    scope: Scope = field(default_factory=Scope)
    # set when the card comes from a subcircuit instance: path like x1.x2
    prefix: str = None
    node_map: dict = field(default_factory=dict)

    def map_node(self, name):
        if name in GROUND_NAMES:
            return "0"
        if self.prefix is None:
            return name
        return self.node_map.get(name, f"{self.prefix}.{name}")

    def map_ref(self, name):
        # element names keep their first letter, so r1 in x1 is r1.x1
        return name if self.prefix is None else f"{name}.{self.prefix}"


def card_from_line(line):
    head = line.tokens[0].text
    return Card(head, head[0], line.tokens[1:], line.number)


class CardReader:
    def __init__(self, card, loader=None):
        self.card = card
        self.tokens = card.tokens
        self.pos = 0
        self.loader = loader

    def load(self, name):
        if self.loader is None:
            raise self.error(f"'{self.card.name}' reads file '{name}', that only works when the netlist is a file")
        return self.loader(name, self.card.line)

    def error(self, message):
        return NetlistError(message, self.card.line)

    def at_end(self):
        return self.pos >= len(self.tokens)

    def peek(self, offset=0):
        index = self.pos + offset
        if index < len(self.tokens):
            return self.tokens[index]
        return None

    def take(self, what):
        if self.at_end():
            raise self.error(f"'{self.card.name}' needs {what}, but the line ends")
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def word(self, what):
        token = self.take(what)
        if token.kind != "word":
            raise self.error(f"expected {what}, found '{token.text}'")
        return token.text

    def node(self):
        name = self.word("a node name")
        return "0" if name in GROUND_NAMES else name

    def nodes(self, count):
        return [self.node() for _ in range(count)]

    def token_value(self, token, what):
        if token.kind == "expr":
            try:
                return evaluate(token.text, self.card.scope)
            except ExpressionError as exc:
                raise self.error(str(exc)) from None
        if token.kind != "word":
            raise self.error(f"expected {what}, found '{token.text}'")
        try:
            return parse_value(token.text)
        except ValueError:
            raise self.error(f"bad value '{token.text}' for {what}") from None

    def number(self, what):
        return self.token_value(self.take(what), what)

    def next_is_number(self):
        token = self.peek()
        if token is None or token.kind not in ("word", "expr"):
            return False
        if token.kind == "expr":
            return True
        try:
            parse_value(token.text)
        except ValueError:
            return False
        return True

    def next_is_word(self, *words):
        token = self.peek()
        return token is not None and token.kind == "word" and token.text in words

    def next_is_pair(self):
        second = self.peek(1)
        return second is not None and second.kind == "equals"

    def group(self, what):
        token = self.take(f"'(' after {what}")
        if token.kind != "lparen":
            raise self.error(f"expected '(' after {what}, found '{token.text}'")
        values = []
        while True:
            token = self.take(f"')' to close {what}")
            if token.kind == "rparen":
                return values
            values.append(self.token_value(token, f"{what} argument"))

    def pair(self):
        key = self.word("a parameter name")
        self.take("'='")
        token = self.take(f"a value for '{key}'")
        return key, token

    def numeric_pairs(self, allowed=None):
        result = {}
        while not self.at_end():
            if not self.next_is_pair():
                raise self.error(f"expected name=value, found '{self.peek().text}'")
            key, token = self.pair()
            if allowed is not None and key not in allowed:
                raise self.error(f"unknown parameter '{key}' for '{self.card.name}'")
            result[key] = self.token_value(token, f"parameter '{key}'")
        return result

    def probe(self):
        token = self.peek()
        if token is not None and token.kind == "expr":
            self.pos += 1
            return "{" + token.text + "}"
        name = self.word("a signal like v(out)")
        if self.peek() is None or self.peek().kind != "lparen":
            raise self.error(f"expected '(' after '{name}'")
        self.pos += 1
        args = []
        while True:
            token = self.take(f"')' to close '{name}('")
            if token.kind == "rparen":
                break
            if token.kind != "word":
                raise self.error(f"bad name '{token.text}' inside '{name}(...)'")
            args.append("0" if token.text in GROUND_NAMES else token.text)
        if not args:
            raise self.error(f"'{name}()' needs a node or element name")
        return f"{name}({','.join(args)})"

    def finish(self):
        if not self.at_end():
            raise self.error(f"unexpected '{self.peek().text}' at end of '{self.card.name}'")
