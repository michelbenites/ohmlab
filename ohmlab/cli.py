import argparse
import sys

import numpy as np

from . import __version__
from .compare import check_rows, verify
from .analysis.op import solve_operating_point
from .errors import NetlistError, OhmlabError, SolverError
from .mna import Context, MnaSystem
from .flatten import flat_netlist
from .models import MODEL_DEFAULTS, model_help
from .newton import build_matrix
from .output import (
    csv_paths, format_measures, format_result, format_table, write_csv, write_json, write_nodeset,
)
from .plot import histogram, plot_result
from .raw import write_raw
from .report import device_tables, power_table
from .results import Result
from .runner import prepare, read_netlist, read_text, run_all
from .units import format_eng

EXIT_OK = 0
EXIT_NETLIST = 1
EXIT_SOLVER = 3
EXIT_MISMATCH = 4
MIN_HISTOGRAM_RUNS = 10


def describe_analysis(analysis):
    kind = analysis.kind
    if kind == "op":
        return ".op  dc operating point"
    if kind == "dc":
        text = f".dc  sweep {analysis.sweep.describe()} ({len(analysis.points())} points)"
        if analysis.outer:
            text += f", for each {analysis.outer.describe()}"
        return text
    if kind in ("ac", "noise"):
        head = ".ac " if kind == "ac" else f".noise  {analysis.output} from {analysis.source},"
        freqs = analysis.frequencies()
        return (
            f"{head} {analysis.sweep.mode} from {format_eng(freqs[0], 'Hz')}"
            f" to {format_eng(freqs[-1], 'Hz')} ({len(freqs)} points)"
        )
    if kind in ("tf", "pz"):
        return f".{kind}  {analysis.output} from {analysis.source}"
    if kind == "sens":
        return f".sens  {analysis.output}"
    if kind == "four":
        return f".four  {format_eng(analysis.freq, 'Hz')} of {' '.join(analysis.probes)}"
    uic = ", uic" if analysis.uic else ""
    return (
        f".tran  step {format_eng(analysis.tstep, 's')} stop {format_eng(analysis.tstop, 's')}"
        f" max step {format_eng(analysis.tmax, 's')}{uic}"
    )


def check_report(prepared):
    circuit = prepared.circuit
    nodes = circuit.external_nodes()
    lines = [
        f"Title: {circuit.title}",
        f"Nodes ({len(nodes)}): {', '.join(nodes)}",
        f"Unknowns in the matrix: {circuit.layout.size}",
        f"Elements ({len(circuit.elements)}):",
    ]
    lines += [f"  {e.describe()}" for e in circuit.elements]
    lines.append("Analyses:")
    lines += [f"  {describe_analysis(a)}" for a in prepared.netlist.analyses]
    netlist = prepared.netlist
    if netlist.step is not None:
        lines.append(f"Step: {netlist.step.target} over {len(netlist.step.values)} values")
    if netlist.scope.params:
        pairs = ", ".join(f"{k}={format_eng(v)}" for k, v in netlist.scope.params.items())
        lines.append(f"Parameters: {pairs}")
    if netlist.models:
        lines.append(f"Models: {', '.join(netlist.models)}")
    if netlist.subckts:
        lines.append(f"Subcircuits: {', '.join(netlist.subckts)}")
    if netlist.globals:
        lines.append(f"Global nodes: {', '.join(sorted(netlist.globals))}")
    parts = [e.name for e in circuit.toleranced()]
    if netlist.mc is not None:
        lines.append(f"Monte Carlo: {netlist.mc.runs} runs, {netlist.mc.distribution}, seed {netlist.mc.seed}")
    if netlist.wc is not None:
        lines.append(f"Worst case: {2 ** len(parts)} corners")
    if parts:
        lines.append(f"Parts with tol: {', '.join(parts)}")
    lines.append("Netlist is OK.")
    return "\n".join(lines)


def matrix_report(prepared, precision):
    circuit, options = prepared.circuit, prepared.options
    x = solve_operating_point(circuit, options)
    layout = circuit.layout
    system = MnaSystem(layout.size)
    build_matrix(circuit, system, Context(options, x=x))
    names = layout.unknown_names
    rows = [[name] + list(system.matrix[i]) + [system.rhs[i]] for i, name in enumerate(names)]
    table = format_table(["row"] + names + ["rhs"], rows, precision)
    answer = format_table(["unknown", "value"], [[n, v] for n, v in zip(names, x)], precision)
    # a big condition number means the answer is sensitive to small errors
    condition = f"Condition number: {np.linalg.cond(system.matrix):.{precision}g}"
    return f"MNA matrix at the operating point\n\n{table}\n\n{condition}\n\nSolution\n\n{answer}"


def build_parser():
    parser = argparse.ArgumentParser(
        prog="ohmlab",
        description="Circuit simulator for SPICE style netlists.",
    )
    parser.add_argument("--version", action="version", version=f"ohmlab {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run all analyses in a netlist")
    run.add_argument("netlist", help="netlist file (.cir)")
    run.add_argument("--csv", metavar="PATH", help="write results to csv file(s)")
    run.add_argument("--json", metavar="PATH", help="write all results to one json file")
    run.add_argument("--raw", metavar="PATH", help="write a spice ascii raw file for waveform viewers")
    run.add_argument("--save-op", metavar="PATH", help="write the .op node voltages as .nodeset lines")
    run.add_argument("--signals", nargs="+", metavar="SIGNAL", help="signals to show, like v(out) i(v1)")
    run.add_argument("--plot", nargs="+", metavar="SIGNAL", help="draw these signals as text plots")
    run.add_argument("--method", choices=["trap", "euler", "gear"], help="integration method for .tran")
    run.add_argument("--timestep", choices=["adaptive", "fixed"], help="time step mode for .tran")
    run.add_argument("--precision", type=int, default=6, help="digits in the table (default 6)")
    run.add_argument("--max-rows", type=int, default=50, help="rows in the table, 0 means all (default 50)")
    run.add_argument("--quiet", action="store_true", help="do not print tables")
    run.add_argument("--power", action="store_true", help="show power of each element after .op")
    run.add_argument("--devices", action="store_true", help="show diode and transistor values after .op")
    run.add_argument("--stats", action="store_true", help="show newton and time step counts")
    run.add_argument("--grid", action="store_true", help="give .tran results only at each tstep")

    check = commands.add_parser("check", help="parse and check a netlist, do not simulate")
    check.add_argument("netlist", help="netlist file (.cir)")

    matrix = commands.add_parser("matrix", help="print the MNA matrix at the operating point")
    matrix.add_argument("netlist", help="netlist file (.cir)")
    matrix.add_argument("--precision", type=int, default=4, help="digits in the table (default 4)")

    check_answer = commands.add_parser("verify", help="compare results with an expected file")
    check_answer.add_argument("netlist", help="netlist file (.cir)")
    check_answer.add_argument("expected", nargs="?", help="expected file, default is the netlist name with .expected")

    models = commands.add_parser("models", help="list model types and their default values")
    models.add_argument("kind", nargs="?", choices=list(MODEL_DEFAULTS), help="show only this model type")

    flat = commands.add_parser("flatten", help="print the netlist with subcircuits and params expanded")
    flat.add_argument("netlist", help="netlist file (.cir)")
    return parser


def print_warnings(path, warnings):
    for warning in warnings:
        print(f"warning: {path}: {warning}", file=sys.stderr)


def print_run(run, args):
    if run.label:
        print(f"\n=== {run.label} ===")
    for result in run.results:
        print()
        print(format_result(result, precision=args.precision, max_rows=args.max_rows))
        if args.plot and isinstance(result, Result) and result.kind != "op":
            print()
            print(plot_result(result, args.plot))
        for extra in op_reports(result, args):
            print()
            print(format_result(extra, precision=args.precision))
    if run.measures:
        print()
        print(format_measures(run.measures, args.precision))
    if args.stats:
        print()
        print(format_stats(run.stats))


def op_reports(result, args):
    if result.kind != "op" or not isinstance(result, Result):
        return []
    extra = [power_table(result)] if args.power else []
    return extra + (device_tables(result) if args.devices else [])


def format_stats(stats):
    width = max((len(k) for k in stats), default=0)
    lines = ["Solver statistics", ""]
    lines += [f"{key.ljust(width)}  {value}" for key, value in sorted(stats.items())]
    return "\n".join(lines)


def save_files(output, args):
    if args.csv:
        tables = []
        for index, run in enumerate(output.runs, start=1):
            prefix = f"step{index}_" if output.step else ""
            tables += [(f"{prefix}{r.kind}", r) for r in run.results]
        summary = output.step_summary()
        if summary is not None:
            tables.append(("measures", summary))
        for path, (_, result) in zip(csv_paths(args.csv, [t for t, _ in tables]), tables):
            write_file(write_csv, path, *result.table())
    if args.json:
        write_file(write_json, args.json, output)
    if args.raw:
        write_file(write_raw, args.raw, output)
    if args.save_op:
        write_file(write_nodeset, args.save_op, output)


def write_file(writer, path, *data):
    try:
        writer(path, *data)
    except OSError as exc:
        raise OhmlabError(f"can not write '{path}': {exc.strerror}") from None
    print(f"wrote {path}", file=sys.stderr)


def print_histograms(output, summary):
    # monte carlo with enough runs: show the spread of each measure
    if output.step.target != "run" or len(summary.rows) < MIN_HISTOGRAM_RUNS:
        return
    for k, name in enumerate(summary.headers[1:], start=1):
        print()
        print(histogram([row[k] for row in summary.rows], name))


def command_run(args):
    if args.precision < 1:
        raise OhmlabError("--precision must be 1 or more")
    if args.max_rows < 0:
        raise OhmlabError("--max-rows can not be negative")
    text, loader = read_netlist(args.netlist)
    overrides = {"method": args.method, "step": args.timestep}
    first = prepare(text, overrides, loader=loader)
    print_warnings(args.netlist, first.warnings)
    output = run_all(text, overrides, args.signals, first, loader, args.grid)
    if not args.quiet:
        print(output.title)
        for run in output.runs:
            print_run(run, args)
        summary = output.step_summary()
        if summary is not None:
            print()
            print(format_result(summary, precision=args.precision, max_rows=args.max_rows))
            print_histograms(output, summary)
    save_files(output, args)
    return EXIT_OK


def prepare_file(path):
    text, loader = read_netlist(path)
    return prepare(text, loader=loader)


def command_check(args):
    prepared = prepare_file(args.netlist)
    print_warnings(args.netlist, prepared.warnings)
    print(check_report(prepared))
    return EXIT_OK


def command_matrix(args):
    prepared = prepare_file(args.netlist)
    print(matrix_report(prepared, args.precision))
    return EXIT_OK


def expected_path(args):
    if args.expected:
        return args.expected
    stem = args.netlist[:-4] if args.netlist.lower().endswith(".cir") else args.netlist
    return stem + ".expected"


def command_verify(args):
    text, loader = read_netlist(args.netlist)
    expected = read_text(expected_path(args))
    checks, problems = verify(text, expected, loader)
    if checks:
        print(format_table(*check_rows(checks)))
    for problem in problems:
        print(f"FAIL {problem}")
    if problems:
        return EXIT_MISMATCH
    print(f"ok, {len(checks)} values match" if checks else "ok, netlist gives the expected error")
    return EXIT_OK


def command_models(args):
    print(model_help(args.kind))
    return EXIT_OK


def command_flatten(args):
    prepared = prepare_file(args.netlist)
    print(flat_netlist(prepared))
    return EXIT_OK


COMMANDS = {
    "run": command_run,
    "check": command_check,
    "matrix": command_matrix,
    "verify": command_verify,
    "flatten": command_flatten,
    "models": command_models,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except SolverError as exc:
        print(f"error: {args.netlist}: {exc}", file=sys.stderr)
        return EXIT_SOLVER
    except (NetlistError, OhmlabError) as exc:
        print(f"error: {args.netlist}: {exc}", file=sys.stderr)
        return EXIT_NETLIST
