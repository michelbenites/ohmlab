import math
from dataclasses import dataclass

BJT_DEFAULTS = {
    "is": 1e-16, "bf": 100.0, "br": 1.0, "nf": 1.0, "nr": 1.0, "vaf": math.inf,
    "cje": 0.0, "vje": 0.75, "mje": 0.33, "cjc": 0.0, "vjc": 0.75, "mjc": 0.33,
    "fc": 0.5, "tf": 0.0, "xti": 3.0, "eg": 1.11,
}
MOS_DEFAULTS = {"kp": 2e-5, "lambda": 0.0, "gamma": 0.0, "phi": 0.6, "cgso": 0.0, "cgdo": 0.0}

JFET_DEFAULTS = {
    "beta": 1e-4, "lambda": 0.0, "is": 1e-14, "n": 1.0, "cgs": 0.0, "cgd": 0.0, "pb": 1.0,
    "fc": 0.5, "xti": 3.0, "eg": 1.11, "vtotc": 0.0, "bex": -1.5,
}

MODEL_DEFAULTS = {
    "d": {
        "is": 1e-14, "n": 1.0, "rs": 0.0, "bv": math.inf, "ibv": 1e-3,
        "cjo": 0.0, "vj": 1.0, "m": 0.5, "fc": 0.5, "tt": 0.0, "xti": 3.0, "eg": 1.11,
    },
    "sw": {"ron": 1.0, "roff": 1e6, "vt": 0.0, "vh": 0.0},
    "csw": {"ron": 1.0, "roff": 1e6, "it": 0.0, "ih": 0.0},
    "opamp": {
        "gain": 1e5, "rin": 1e9, "rout": 0.0, "gbw": 0.0,
        "vpos": math.inf, "vneg": -math.inf,
    },
    "npn": dict(BJT_DEFAULTS),
    "pnp": dict(BJT_DEFAULTS),
    "nmos": {**MOS_DEFAULTS, "vto": 0.7},
    "pmos": {**MOS_DEFAULTS, "vto": -0.7},
    "njf": {**JFET_DEFAULTS, "vto": -2.0},
    "pjf": {**JFET_DEFAULTS, "vto": 2.0},
}


MODEL_USERS = {
    "d": "diode d", "sw": "switch s", "csw": "current switch w", "opamp": "op-amp u",
    "npn": "bjt q", "pnp": "bjt q", "nmos": "mosfet m", "pmos": "mosfet m",
    "njf": "jfet j", "pjf": "jfet j",
}


def model_help(kind=None):
    kinds = [kind] if kind else list(MODEL_DEFAULTS)
    lines = []
    for name in kinds:
        params = ", ".join(f"{key}={value:g}" for key, value in MODEL_DEFAULTS[name].items())
        lines.append(f"{name} ({MODEL_USERS[name]}): {params}")
    return "\n".join(lines)


@dataclass
class Model:
    name: str
    kind: str
    params: dict
    line: int = None

    def __getitem__(self, key):
        return self.params[key]


def default_model(kind):
    return Model(f"default {kind}", kind, dict(MODEL_DEFAULTS[kind]))


def check_model(model, error):
    p = model.params
    positive = {
        "d": ("is", "n", "ibv", "bv", "vj", "eg"),
        "sw": ("ron", "roff"),
        "csw": ("ron", "roff"),
        "opamp": ("gain", "rin"),
        "npn": ("is", "bf", "br", "nf", "nr", "vaf", "vje", "vjc", "eg"),
        "pnp": ("is", "bf", "br", "nf", "nr", "vaf", "vje", "vjc", "eg"),
        "nmos": ("kp", "phi"),
        "pmos": ("kp", "phi"),
        "njf": ("beta", "is", "n", "pb", "eg"),
        "pjf": ("beta", "is", "n", "pb", "eg"),
    }[model.kind]
    for key in positive:
        if p[key] <= 0:
            raise error(f"model '{model.name}': {key} must be above zero")
    not_negative = (
        "rs", "cjo", "tt", "rout", "gbw", "vh", "ih", "lambda", "gamma", "cje", "cjc", "tf",
        "cgso", "cgdo", "cgs", "cgd",
    )
    for key in not_negative:
        if p.get(key, 0.0) < 0:
            raise error(f"model '{model.name}': {key} can not be negative")
    grading = [k for k in ("m", "mje", "mjc") if k in p]
    if any(not 0 <= p[k] < 1 for k in grading) or not 0 <= p.get("fc", 0.0) <= 0.95:
        raise error(f"model '{model.name}': grading (m) must be in [0, 1) and fc in [0, 0.95]")
    if model.kind == "opamp" and p["vpos"] <= p["vneg"]:
        raise error(f"model '{model.name}': vpos must be above vneg")


def parse_model(reader):
    name = reader.word("a model name")
    kind = reader.word("a model type")
    if kind not in MODEL_DEFAULTS:
        raise reader.error(f"unknown model type '{kind}', use {', '.join(MODEL_DEFAULTS)}")
    params = dict(MODEL_DEFAULTS[kind])
    closed = True
    token = reader.peek()
    if token is not None and token.kind == "lparen":
        reader.pos += 1
        closed = False
    while not reader.at_end():
        token = reader.peek()
        if token.kind == "rparen" and not closed:
            reader.pos += 1
            closed = True
            break
        key, value_token = reader.pair()
        if key not in params:
            raise reader.error(f"unknown parameter '{key}' for model type '{kind}'")
        params[key] = reader.token_value(value_token, f"parameter '{key}'")
    if not closed:
        raise reader.error(f"missing ')' in model '{name}'")
    reader.finish()
    model = Model(name, kind, params, reader.card.line)
    check_model(model, reader.error)
    return model
