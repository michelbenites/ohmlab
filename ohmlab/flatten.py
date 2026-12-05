from .expressions import evaluate, expression_text, number_text
from .subckt import expand


def token_text(token, card, keep_expressions):
    if token.kind != "expr":
        return token.text
    if not keep_expressions:
        return number_text(evaluate(token.text, card.scope))
    return "{" + token.text + "}"


def render_tokens(card, keep_expressions=False):
    # spaces between words, but no space around '=' and inside brackets
    out = card.name
    glue = False
    for token in card.tokens:
        text = token_text(token, card, keep_expressions)
        if token.kind in ("equals", "rparen"):
            out += text
            glue = token.kind == "equals"
        elif token.kind == "lparen":
            # sin(...) and v(...) keep the bracket on the name, a .model list does not
            out += " " + text if card.name == ".model" else text
            glue = True
        else:
            out += text if glue else " " + text
            glue = False
    return out


def function_line(name, params, body):
    return f".func {name}({' '.join(params)}) {{{expression_text(body)}}}"


def element_line(card, circuit):
    element = circuit.by_name[card.name]
    if card.kind == "b" and card.prefix is not None:
        # signals in the expression may need new names, print the parsed tree
        return f"{card.name} {' '.join(element.nodes)} {element.value_text()}"
    # top level cards keep {expr}, so .step can still change the param
    return render_tokens(card, keep_expressions=card.prefix is None)


def flat_netlist(prepared):
    netlist, circuit = prepared.netlist, prepared.circuit
    lines = [netlist.title, "* flat copy made by ohmlab flatten"]
    scope = netlist.scope
    if scope.params:
        pairs = " ".join(f"{name}={number_text(value)}" for name, value in scope.params.items())
        lines.append(f".param {pairs}")
    for name, (params, body) in scope.functions.items():
        lines.append(function_line(name, params, body))
    lines += [element_line(card, circuit) for card in expand(netlist)]
    # .model and the analyses stay as written, the .param line above keeps them valid
    lines += [render_tokens(card, keep_expressions=True) for card in netlist.directives]
    lines.append(".end")
    return "\n".join(lines)
