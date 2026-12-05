from dataclasses import dataclass, field

from .errors import NetlistError

SINGLE_CHARS = {"(": "lparen", ")": "rparen", "=": "equals"}
MAX_INCLUDE_DEPTH = 10
WORD_STOP = set(" \t,(){}=")


@dataclass
class Token:
    kind: str  # word, lparen, rparen, equals or expr
    text: str


@dataclass
class Line:
    number: int
    tokens: list = field(default_factory=list)


def split_line(text, number):
    tokens = []
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char in " \t,":
            pos += 1
        elif char in SINGLE_CHARS:
            tokens.append(Token(SINGLE_CHARS[char], char))
            pos += 1
        elif char == "{":
            end = text.find("}", pos)
            if end < 0:
                raise NetlistError("missing '}' at end of expression", number)
            tokens.append(Token("expr", text[pos + 1:end].strip().lower()))
            pos = end + 1
        elif char == "}":
            raise NetlistError("unexpected '}'", number)
        else:
            start = pos
            while pos < len(text) and text[pos] not in WORD_STOP:
                pos += 1
            tokens.append(Token("word", text[start:pos].lower()))
    return tokens


def include_name(content, where):
    parts = content.split(None, 1)
    if len(parts) != 2:
        raise NetlistError(".include needs a file name", where)
    # keep the case of the name, file systems can care about it
    return parts[1].strip().strip("\"'")


def read_lines(physical, first, source, lines, loader, depth):
    for number, raw in enumerate(physical, start=first):
        where = number if source is None else f"{source}:{number}"
        content = raw.split(";", 1)[0].strip()
        if not content or content.startswith("*"):
            continue
        if content.startswith("+"):
            if not lines:
                raise NetlistError("continuation line '+' has no line before it", where)
            lines[-1].tokens.extend(split_line(content[1:], where))
            continue
        tokens = split_line(content, where)
        if tokens[0].kind != "word":
            raise NetlistError(f"line can not start with '{tokens[0].text}'", where)
        if tokens[0].text == ".end":
            break
        if tokens[0].text == ".include":
            if loader is None:
                raise NetlistError(".include only works when the netlist is read from a file", where)
            if depth >= MAX_INCLUDE_DEPTH:
                raise NetlistError(".include files are nested too deep", where)
            name = include_name(content, where)
            read_lines(loader(name, where).splitlines(), 1, name, lines, loader, depth + 1)
            continue
        lines.append(Line(where, tokens))


def tokenize(text, loader=None):
    physical = text.splitlines()
    if not physical or not physical[0].strip():
        raise NetlistError("netlist is empty or first line (the title) is blank", 1)
    lines = []
    read_lines(physical[1:], 2, None, lines, loader, 0)
    return physical[0].strip(), lines
