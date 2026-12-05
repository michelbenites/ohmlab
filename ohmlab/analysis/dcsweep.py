from ..errors import ConvergenceError
from ..results import Result
from .op import solve_operating_point


class SourceKnob:
    def __init__(self, source):
        self.source = source
        self.saved = (source.dc, source.has_dc)

    def set(self, value):
        self.source.dc = value
        self.source.has_dc = True

    def restore(self):
        self.source.dc, self.source.has_dc = self.saved


class ResistorKnob:
    # the swept value is at nominal temperature, tc1 and tc2 still work
    def __init__(self, resistor):
        self.resistor = resistor
        self.saved = resistor.nominal

    def set(self, value):
        self.resistor.scale_value(value / self.resistor.nominal)

    def restore(self):
        self.set(self.saved)


class TempKnob:
    def __init__(self, circuit, options):
        self.circuit = circuit
        self.options = options
        self.saved = options.temp

    def set(self, value):
        self.options.temp = value
        self.circuit.setup(self.options)

    def restore(self):
        self.set(self.saved)


def make_knob(circuit, name, options):
    if name == "temp":
        return TempKnob(circuit, options)
    element = circuit.by_name[name]
    return ResistorKnob(element) if element.kind == "r" else SourceKnob(element)


def sweep_once(circuit, analysis, options, knob):
    solutions = []
    guess = None
    for value in analysis.points():
        knob.set(value)
        try:
            guess = solve_operating_point(circuit, options, guess=guess)
        except ConvergenceError as exc:
            raise ConvergenceError(f"dc sweep at {analysis.source} = {value:g}: {exc}") from None
        solutions.append(guess)
    return solutions


def run_dc(circuit, analysis, options):
    inner = make_knob(circuit, analysis.source, options)
    outer = make_knob(circuit, analysis.outer.name, options) if analysis.outer else None
    results = []
    try:
        for outer_value in analysis.outer_points():
            label = ""
            if outer is not None:
                outer.set(outer_value)
                label = f"{analysis.outer.name} = {outer_value:g}"
            solutions = sweep_once(circuit, analysis, options, inner)
            results.append(Result("dc", circuit, analysis.points(), solutions, analysis.source, label))
    finally:
        inner.restore()
        if outer is not None:
            outer.restore()
    return results
