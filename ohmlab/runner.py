import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .analysis import run_analysis
from .circuit import build_circuit
from .directives import StepSpec
from .errors import NetlistError, OhmlabError
from .measure import check_measures, run_measures
from .options import build_options
from .parser import parse_netlist
from .probes import check_probe, expand_wildcards, parse_probe
from .results import Result, TableResult
from .units import format_eng
from .validate import unused_definitions, validate

MAX_CORNER_PARTS = 8


@dataclass
class Prepared:
    netlist: object
    circuit: object
    options: object
    warnings: list = field(default_factory=list)


@dataclass
class Run:
    label: str
    results: list
    measures: list
    stats: dict = field(default_factory=dict)


@dataclass
class RunOutput:
    title: str
    circuit: object
    runs: list
    warnings: list
    step: object = None

    @property
    def results(self):
        return self.runs[0].results

    @property
    def measures(self):
        return self.runs[0].measures

    def step_summary(self):
        # one row per .step value or .mc run with all measures, or None
        if self.step is None or not self.runs[0].measures:
            return None
        names = [m.name for m in self.runs[0].measures]
        rows = [[value] + [m.value if m.value is not None else math.nan for m in run.measures]
                for value, run in zip(self.step.values, self.runs)]
        notes = []
        for k, name in enumerate(names, start=1):
            values = np.array([row[k] for row in rows], dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                notes.append(
                    f"{name}: mean {values.mean():.6g}, std {values.std():.6g}, "
                    f"min {values.min():.6g}, max {values.max():.6g}"
                )
        return TableResult("step", [self.step.target] + names, rows, notes, "measures for each run")


def selected_signals(netlist, circuit):
    chosen = {}
    for spec in netlist.prints:
        names = chosen.setdefault(spec.kind, [])
        for text in spec.probes:
            probe = parse_probe(text, spec.line)
            check_probe(probe, circuit, spec.line)
            if probe.text not in names:
                names.append(probe.text)
    return chosen


def check_node_values(values, line, what, circuit):
    for node in values:
        if node == "0" or not circuit.layout.has_node(node):
            raise NetlistError(f"{what} node '{node}' is not in the circuit", line)


def check_initial(netlist, circuit, warnings):
    check_node_values(netlist.initial, netlist.initial_line, ".ic", circuit)
    check_node_values(netlist.nodeset, netlist.nodeset_line, ".nodeset", circuit)
    circuit.nodeset = dict(netlist.nodeset)
    uses_uic = any(a.kind == "tran" and a.uic for a in netlist.analyses)
    if netlist.initial and not uses_uic:
        warnings.append(f"line {netlist.initial_line}: .ic is only used by .tran with uic")


def prepare(text, overrides=None, fixed_params=None, loader=None):
    netlist = parse_netlist(text, fixed_params, loader)
    if not netlist.analyses:
        raise NetlistError("no analysis found, add .op, .dc, .ac or .tran")
    circuit = build_circuit(netlist)
    warnings = validate(circuit, netlist.analyses) + unused_definitions(netlist, circuit)
    options = build_options(netlist.options, overrides)
    circuit.setup(options)
    check_measures(netlist.measures, circuit)
    check_initial(netlist, circuit, warnings)
    return Prepared(netlist, circuit, options, warnings)


def on_grid(results, analyses):
    steps = [a.tstep for a in analyses if a.kind == "tran"]
    out = []
    for result in results:
        if isinstance(result, Result) and result.kind == "tran":
            result = result.resampled(steps.pop(0))
        out.append(result)
    return out


def run_prepared(prepared, signals=None, label="", grid=False):
    netlist, circuit = prepared.netlist, prepared.circuit
    chosen = selected_signals(netlist, circuit)
    signals = expand_wildcards(signals or [], circuit)
    for name in signals:
        check_probe(parse_probe(name), circuit)
    results = []
    for analysis in netlist.analyses:
        for result in run_analysis(circuit, analysis, prepared.options, netlist.initial, results):
            if isinstance(result, Result):
                result.selected = signals or chosen.get(result.kind)
            results.append(result)
    measures = run_measures(netlist.measures, results, netlist.scope.params)
    if grid:
        results = on_grid(results, netlist.analyses)
    return Run(label, results, measures, dict(circuit.stats))


def step_label(step, value):
    if step.target == "temp":
        return f"temp = {value:g} C"
    return f"{step.target} = {format_eng(value)}"


def step_runs(text, step, overrides, signals, loader, grid):
    runs = []
    for value in step.values:
        if step.target == "temp":
            prepared = prepare(text, {**(overrides or {}), "temp": value}, loader=loader)
        else:
            prepared = prepare(text, overrides, {step.target: value}, loader)
        runs.append(run_prepared(prepared, signals, step_label(step, value), grid))
    return runs


def monte_carlo_runs(text, mc, overrides, signals, loader, grid):
    # run 1 uses the nominal values, the others move every part inside its tol
    rng = np.random.default_rng(mc.seed)
    runs = []
    for number in range(1, mc.runs + 1):
        prepared = prepare(text, overrides, loader=loader)
        if number > 1:
            prepared.circuit.vary(rng, mc.distribution)
        runs.append(run_prepared(prepared, signals, f"run {number}", grid))
    return runs


def worst_case_runs(text, first, overrides, signals, loader, grid):
    # every part with a tol goes to its low and high end, all mixes
    names = [e.name for e in first.circuit.toleranced()]
    if not names:
        raise NetlistError(".wc needs parts with a tol, like r1 a b 1k tol=0.05", first.netlist.wc.line)
    if len(names) > MAX_CORNER_PARTS:
        raise NetlistError(
            f".wc can use up to {MAX_CORNER_PARTS} parts with tol, this netlist has {len(names)}",
            first.netlist.wc.line,
        )
    runs = []
    for number, signs in enumerate(itertools.product((-1, 1), repeat=len(names)), start=1):
        prepared = prepare(text, overrides, loader=loader)
        for name, sign in zip(names, signs):
            prepared.circuit.by_name[name].move(sign)
        corner = " ".join(f"{n}{'+' if s > 0 else '-'}" for n, s in zip(names, signs))
        runs.append(run_prepared(prepared, signals, f"corner {number}: {corner}", grid))
    return runs


def run_all(text, overrides=None, signals=None, first=None, loader=None, grid=False):
    first = first or prepare(text, overrides, loader=loader)
    netlist = first.netlist
    step, mc, wc = netlist.step, netlist.mc, netlist.wc
    used = [spec for spec in (step, mc, wc) if spec is not None]
    if len(used) > 1:
        raise NetlistError("use only one of .step, .mc and .wc", max(s.line for s in used))
    if mc is not None:
        runs = monte_carlo_runs(text, mc, overrides, signals, loader, grid)
        sweep = StepSpec("run", list(range(1, mc.runs + 1)), mc.line)
        return RunOutput(netlist.title, first.circuit, runs, first.warnings, sweep)
    if wc is not None:
        runs = worst_case_runs(text, first, overrides, signals, loader, grid)
        sweep = StepSpec("corner", list(range(1, len(runs) + 1)), wc.line)
        return RunOutput(netlist.title, first.circuit, runs, first.warnings, sweep)
    if step is None:
        return RunOutput(netlist.title, first.circuit, [run_prepared(first, signals, grid=grid)], first.warnings)
    if step.target != "temp" and step.target not in netlist.scope.params:
        raise NetlistError(f".step parameter '{step.target}' is not defined with .param", step.line)
    runs = step_runs(text, step, overrides, signals, loader, grid)
    return RunOutput(netlist.title, first.circuit, runs, first.warnings, step)


def read_text(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        raise OhmlabError(f"can not read '{path}': {exc.strerror}") from None
    except UnicodeDecodeError:
        raise OhmlabError(f"'{path}' is not a text file") from None


def include_loader(netlist_path):
    # .include names are relative to the folder of the netlist
    folder = Path(netlist_path).resolve().parent

    def load(name, line):
        try:
            return read_text(folder / name)
        except OhmlabError as exc:
            raise NetlistError(str(exc), line) from None

    return load


def read_netlist(path):
    return read_text(path), include_loader(path)
