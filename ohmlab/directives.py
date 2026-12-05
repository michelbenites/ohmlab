import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

ANALYSIS_KINDS = ("op", "dc", "ac", "tran")
MEASURE_FUNCTIONS = ("max", "min", "avg", "rms", "pp", "integ", "find", "deriv", "when", "trig")
EDGE_WORDS = ("rise", "fall", "cross")
MAX_POINTS = 1_000_000
MAX_STEPS = 1000


def linear_points(start, stop, step):
    count = int(math.floor((stop - start) / step + 1e-9)) + 1
    return start + step * np.arange(count)


def sweep_frequencies(mode, count, fstart, fstop):
    if mode == "lin":
        return np.linspace(fstart, fstop, count)
    base = 10.0 if mode == "dec" else 2.0
    span = math.log(fstop / fstart, base)
    steps = int(math.floor(span * count + 1e-9))
    return fstart * base ** (np.arange(steps + 1) / count)


@dataclass
class OpAnalysis:
    line: int
    kind: ClassVar[str] = "op"


@dataclass
class Sweep:
    name: str
    mode: str
    values: np.ndarray

    def describe(self):
        return f"{self.name} {self.mode} from {self.values[0]:g} to {self.values[-1]:g}"


@dataclass
class DcAnalysis:
    sweep: Sweep
    line: int
    outer: Sweep = None
    kind: ClassVar[str] = "dc"

    @property
    def source(self):
        return self.sweep.name

    def points(self):
        return self.sweep.values

    def outer_points(self):
        return self.outer.values if self.outer else [None]


@dataclass
class AcAnalysis:
    sweep: Sweep
    line: int
    kind: ClassVar[str] = "ac"

    def frequencies(self):
        return self.sweep.values


@dataclass
class TfAnalysis:
    output: str
    source: str
    line: int
    kind: ClassVar[str] = "tf"


@dataclass
class PzAnalysis:
    output: str
    source: str
    line: int
    kind: ClassVar[str] = "pz"


@dataclass
class SensAnalysis:
    output: str
    line: int
    kind: ClassVar[str] = "sens"


@dataclass
class NoiseAnalysis:
    output: str
    source: str
    sweep: Sweep
    line: int
    kind: ClassVar[str] = "noise"

    def frequencies(self):
        return self.sweep.values


@dataclass
class FourierAnalysis:
    freq: float
    probes: list
    line: int
    harmonics: int = 9
    kind: ClassVar[str] = "four"


@dataclass
class StepSpec:
    target: str
    values: list
    line: int


@dataclass
class MonteCarloSpec:
    runs: int
    seed: int
    line: int
    distribution: str = "uniform"


@dataclass
class WorstCaseSpec:
    line: int


DISTRIBUTIONS = ("uniform", "gauss")


def parse_mc(reader):
    runs = reader.number("number of runs")
    seed = 1
    distribution = "uniform"
    while not reader.at_end():
        if not reader.next_is_pair():
            raise reader.error(f"expected name=value, found '{reader.peek().text}'")
        key, token = reader.pair()
        if key == "seed":
            seed = reader.token_value(token, "seed")
        elif key == "dist":
            distribution = token.text
            if distribution not in DISTRIBUTIONS:
                raise reader.error(f".mc dist must be {' or '.join(DISTRIBUTIONS)}, not '{distribution}'")
        else:
            raise reader.error(f"unknown parameter '{key}' for '.mc', use seed= or dist=")
    if runs < 1 or runs != int(runs) or runs > MAX_STEPS:
        raise reader.error(f".mc runs must be a whole number from 1 to {MAX_STEPS}")
    if seed != int(seed) or seed < 0:
        raise reader.error(".mc seed must be a whole number, zero or more")
    return MonteCarloSpec(int(runs), int(seed), reader.card.line, distribution)


def parse_wc(reader):
    reader.finish()
    return WorstCaseSpec(reader.card.line)


@dataclass
class TranAnalysis:
    tstep: float
    tstop: float
    tstart: float
    tmax: float
    uic: bool
    line: int
    kind: ClassVar[str] = "tran"


@dataclass
class PrintSpec:
    kind: str
    probes: list
    line: int


@dataclass
class MeasureSpec:
    kind: str
    name: str
    function: str
    probe: str
    line: int
    target: float = 0.0
    at: float = None
    start: float = -math.inf
    stop: float = math.inf
    edge: str = "cross"
    count: int = 1
    # second part of trig/targ: the target signal and its edge
    target_probe: str = None
    target_value: float = 0.0
    target_edge: str = "cross"
    target_count: int = 1
    # for param: an expression of other measures and parameters
    expression: str = None


def parse_op(reader):
    reader.finish()
    return OpAnalysis(reader.card.line)


def check_linear_sweep(reader, what, start, stop, step, limit=MAX_POINTS):
    if step == 0:
        raise reader.error(f"{what} step can not be zero")
    if (stop - start) * step < 0:
        raise reader.error(f"{what} step has the wrong sign for this start and stop")
    if abs((stop - start) / step) > limit:
        raise reader.error(f"{what} has too many points")


def read_list(reader, what):
    values = []
    while reader.next_is_number():
        values.append(reader.number(f"{what} list value"))
    if not values:
        raise reader.error(f"{what} list needs at least one value")
    if len(values) > MAX_POINTS:
        raise reader.error(f"{what} has too many points")
    return np.array(values, dtype=float)


def spaced_points(reader, what, mode, count, start, stop):
    # dec and oct give count points per decade or octave, lin gives count in total
    if count < 1 or count != int(count):
        raise reader.error(f"{what} number of points must be a whole number above zero")
    if start <= 0:
        raise reader.error(f"{what} {mode} sweep must start above zero")
    if stop < start:
        raise reader.error(f"{what} stop value is lower than start value")
    total = count if mode == "lin" else math.log(stop / start) * count
    if total > MAX_POINTS:
        raise reader.error(f"{what} has too many points")
    return sweep_frequencies(mode, int(count), start, stop)


def read_dc_sweep(reader):
    # .dc v1 0 5 0.1, .dc dec v1 1m 10 10 or .dc v1 list 1 2 5
    mode = reader.word("sweep mode") if reader.next_is_word("dec", "oct", "lin") else "lin"
    name = reader.word("a source name")
    if name != "temp" and name[0] not in "vir":
        raise reader.error(f".dc can sweep a v or i source, a resistor or temp, not '{name}'")
    if reader.next_is_word("list"):
        if mode != "lin":
            raise reader.error(f".dc list can not be used with {mode}")
        reader.pos += 1
        mode, values = "list", read_list(reader, ".dc")
    else:
        start = reader.number("start value")
        stop = reader.number("stop value")
        third = reader.number("step value" if mode == "lin" else "points per " + mode)
        if mode == "lin":
            check_linear_sweep(reader, ".dc", start, stop, third)
            values = linear_points(start, stop, third)
        else:
            values = spaced_points(reader, ".dc", mode, third, start, stop)
    if name[0] == "r" and name != "temp" and min(values) <= 0:
        raise reader.error(f".dc sweep of resistor '{name}' must stay above zero ohm")
    return Sweep(name, mode, values)


def parse_dc(reader):
    inner = read_dc_sweep(reader)
    outer = read_dc_sweep(reader) if not reader.at_end() else None
    reader.finish()
    if outer and outer.name == inner.name:
        raise reader.error(".dc can not sweep the same source two times")
    return DcAnalysis(inner, reader.card.line, outer)


def read_frequency_sweep(reader, what):
    mode = reader.word("dec, oct, lin or list")
    if mode == "list":
        values = read_list(reader, what)
        if min(values) <= 0:
            raise reader.error(f"{what} frequencies must be above zero")
    elif mode in ("dec", "oct", "lin"):
        count = reader.number("number of points")
        fstart = reader.number("start frequency")
        fstop = reader.number("stop frequency")
        values = spaced_points(reader, what, mode, count, fstart, fstop)
    else:
        raise reader.error(f"{what} mode must be dec, oct, lin or list, not '{mode}'")
    reader.finish()
    return Sweep("frequency", mode, values)


def parse_ac(reader):
    return AcAnalysis(read_frequency_sweep(reader, ".ac"), reader.card.line)


def read_output(reader, what):
    output = reader.probe()
    if not output.startswith("v("):
        raise reader.error(f"{what} output must be a voltage like v(out) or v(a,b)")
    return output


def read_source(reader, what):
    source = reader.word("an input source name")
    if source[0] not in "vi":
        raise reader.error(f"{what} input must be a v or i source, not '{source}'")
    return source


def parse_transfer(reader, cls):
    what = f".{cls.kind}"
    output = read_output(reader, what)
    source = read_source(reader, what)
    reader.finish()
    return cls(output, source, reader.card.line)


def parse_sens(reader):
    output = read_output(reader, ".sens")
    reader.finish()
    return SensAnalysis(output, reader.card.line)


def parse_noise(reader):
    output = read_output(reader, ".noise")
    source = read_source(reader, ".noise")
    sweep = read_frequency_sweep(reader, ".noise")
    return NoiseAnalysis(output, source, sweep, reader.card.line)


def parse_four(reader):
    freq = reader.number("fundamental frequency")
    if freq <= 0:
        raise reader.error(".four frequency must be above zero")
    probes = []
    while not reader.at_end():
        probes.append(reader.probe())
    if not probes:
        raise reader.error(".four needs at least one signal")
    return FourierAnalysis(freq, probes, reader.card.line)


def parse_step(reader):
    # .step param r 1k 5k 1k, .step dec param r 1k 1meg 3 or .step temp list 0 50
    mode = reader.word("sweep mode") if reader.next_is_word("dec", "oct", "lin") else "lin"
    word = reader.word("param or temp")
    if word == "param":
        target = reader.word("a parameter name")
    elif word == "temp":
        target = "temp"
    else:
        raise reader.error(f".step needs param or temp, not '{word}'")
    if reader.next_is_word("list"):
        if mode != "lin":
            raise reader.error(f".step list can not be used with {mode}")
        reader.pos += 1
        values = read_list(reader, ".step")
    else:
        start = reader.number("start value")
        stop = reader.number("stop value")
        third = reader.number("step value" if mode == "lin" else "points per " + mode)
        if mode == "lin":
            check_linear_sweep(reader, ".step", start, stop, third, MAX_STEPS)
            values = linear_points(start, stop, third)
        else:
            values = spaced_points(reader, ".step", mode, third, start, stop)
    reader.finish()
    if len(values) > MAX_STEPS:
        raise reader.error(f".step has more than {MAX_STEPS} values")
    return StepSpec(target, [float(v) for v in values], reader.card.line)


def parse_tran(reader):
    tstep = reader.number("time step")
    tstop = reader.number("stop time")
    tstart = 0.0
    tmax = 0.0
    if reader.next_is_number():
        tstart = reader.number("start time")
    if reader.next_is_number():
        tmax = reader.number("max step")
    uic = reader.next_is_word("uic")
    if uic:
        reader.pos += 1
    reader.finish()
    if tstep <= 0 or tstop <= 0:
        raise reader.error(".tran step and stop time must be above zero")
    if tstep > tstop:
        raise reader.error(".tran step is bigger than stop time")
    if not 0 <= tstart < tstop:
        raise reader.error(".tran start time must be between 0 and stop time")
    if tmax < 0:
        raise reader.error(".tran max step can not be negative")
    if tmax == 0:
        tmax = min(tstep, (tstop - tstart) / 50)
    return TranAnalysis(tstep, tstop, tstart, tmax, uic, reader.card.line)


def parse_print(reader):
    kind = reader.word("analysis type (op, dc, ac or tran)")
    if kind not in ANALYSIS_KINDS:
        raise reader.error(f".print needs op, dc, ac or tran, not '{kind}'")
    probes = []
    while not reader.at_end():
        probes.append(reader.probe())
    if not probes:
        raise reader.error(".print needs at least one signal")
    return PrintSpec(kind, probes, reader.card.line)


def parse_measure(reader):
    kind = reader.word("analysis type (op, dc, ac or tran)")
    if kind not in ANALYSIS_KINDS:
        raise reader.error(f".measure needs op, dc, ac or tran, not '{kind}'")
    name = reader.word("a measure name")
    if reader.next_is_word("param") and reader.next_is_pair():
        _, token = reader.pair()
        reader.finish()
        if token.kind not in ("word", "expr"):
            raise reader.error("param needs an expression like param={a/b}")
        return MeasureSpec(kind, name, "param", None, reader.card.line, expression=token.text)
    function = reader.word("a function")
    if function not in MEASURE_FUNCTIONS:
        raise reader.error(f"unknown measure function '{function}'")
    if kind == "op" and function != "find":
        raise reader.error(".measure op can only use find or param, an op has one point")
    spec = MeasureSpec(kind, name, function, reader.probe(), reader.card.line)
    if kind == "op":
        reader.finish()
        return spec
    if function == "when":
        token = reader.take("'=' and a value")
        if token.kind != "equals":
            raise reader.error(f"expected '=' after the signal, found '{token.text}'")
        spec.target = reader.number("target value")
    if function == "trig":
        spec.target, spec.edge, spec.count = read_edge(reader)
        if not reader.next_is_word("targ"):
            raise reader.error("trig needs a targ part after it")
        reader.pos += 1
        spec.target_probe = reader.probe()
        spec.target_value, spec.target_edge, spec.target_count = read_edge(reader)
        reader.finish()
        return spec
    allowed = {
        "find": ("at",),
        "deriv": ("at",),
        "when": EDGE_WORDS + ("from", "to"),
    }.get(function, ("from", "to"))
    for key, value in reader.numeric_pairs(allowed).items():
        if key == "at":
            spec.at = value
        elif key == "from":
            spec.start = value
        elif key == "to":
            spec.stop = value
        else:
            spec.edge, spec.count = key, edge_count(reader, key, value)
    if function in ("find", "deriv") and spec.at is None:
        raise reader.error(f"{function} needs at=value")
    if spec.start >= spec.stop:
        raise reader.error("measure 'from' must be lower than 'to'")
    return spec


def edge_count(reader, key, value):
    if value < 1 or value != int(value):
        raise reader.error(f"{key} count must be a whole number above zero")
    return int(value)


def read_edge(reader):
    # val=<level> [rise=n | fall=n | cross=n]
    if not reader.next_is_word("val") or not reader.next_is_pair():
        raise reader.error("trig and targ need val=<level>")
    _, token = reader.pair()
    level = reader.token_value(token, "val")
    edge, count = "cross", 1
    if reader.next_is_word(*EDGE_WORDS) and reader.next_is_pair():
        key, token = reader.pair()
        edge, count = key, edge_count(reader, key, reader.token_value(token, key))
    return level, edge, count


def parse_ic(reader):
    values = {}
    while not reader.at_end():
        probe = reader.probe()
        if not probe.startswith("v(") or "," in probe:
            raise reader.error(f".ic only accepts v(node)=value, not '{probe}'")
        token = reader.take("'=' and a value")
        if token.kind != "equals":
            raise reader.error(f"expected '=' after '{probe}'")
        values[probe[2:-1]] = reader.number(f"initial value of {probe}")
    if not values:
        raise reader.error(".ic needs at least one v(node)=value")
    return values


ANALYSIS_PARSERS = {
    ".op": parse_op,
    ".dc": parse_dc,
    ".ac": parse_ac,
    ".tran": parse_tran,
    ".tf": lambda reader: parse_transfer(reader, TfAnalysis),
    ".pz": lambda reader: parse_transfer(reader, PzAnalysis),
    ".sens": parse_sens,
    ".noise": parse_noise,
    ".four": parse_four,
}
