import math

import pytest

from ohmlab.errors import NetlistError
from ohmlab.models import MODEL_DEFAULTS, default_model, model_help
from ohmlab.parser import parse_netlist


def model(line):
    return next(iter(parse_netlist(f"title\n{line}\n").models.values()))


def error_of(line):
    with pytest.raises(NetlistError) as info:
        parse_netlist(f"title\n{line}\n")
    return str(info.value)


def test_defaults_are_filled():
    m = model(".model dd d is=1e-12")
    assert m["is"] == 1e-12
    assert m["n"] == 1.0
    assert m["bv"] == math.inf
    assert m.kind == "d" and m.name == "dd" and m.line == 2


def test_default_model_is_a_copy():
    m = default_model("sw")
    m.params["ron"] = 5
    assert MODEL_DEFAULTS["sw"]["ron"] == 1.0
    assert m.name == "default sw"


def test_every_kind_parses():
    for kind in MODEL_DEFAULTS:
        assert model(f".model m1 {kind}").kind == kind


@pytest.mark.parametrize("line, message", [
    (".model m1 jfet", "unknown model type 'jfet'"),
    (".model m1 d xx=1", "unknown parameter 'xx' for model type 'd'"),
    (".model m1 d (is=1", "missing ')' in model 'm1'"),
    (".model m1 d is=0", "model 'm1': is must be above zero"),
    (".model m1 d rs=-1", "rs can not be negative"),
    (".model m1 d m=1", "grading (m) must be in [0, 1)"),
    (".model m1 npn fc=0.99", "fc in [0, 0.95]"),
    (".model m1 opamp vpos=1 vneg=2", "vpos must be above vneg"),
    (".model m1 nmos kp=0", "kp must be above zero"),
    (".model m1 sw ron=0", "ron must be above zero"),
])
def test_model_errors(line, message):
    assert message in error_of(line)


def test_model_help():
    text = model_help()
    assert len(text.splitlines()) == len(MODEL_DEFAULTS)
    assert model_help("sw") == "sw (switch s): ron=1, roff=1e+06, vt=0, vh=0"
