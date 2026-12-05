import csv
import io
import math
from dataclasses import dataclass

from .errors import OhmlabError
from .runner import run_all

HEADER = ["analysis", "point", "signal", "value", "tol"]


@dataclass
class Check:
    analysis: str
    point: str
    signal: str
    want: float
    tol: float
    got: float = None
    problem: str = ""

    @property
    def ok(self):
        return not self.problem and self.got is not None and abs(self.got - self.want) <= self.tol

    def where(self):
        if self.analysis == "measure":
            return f"measure {self.signal}"
        at = f" at {self.point}" if self.point else ""
        return f"{self.analysis} {self.signal}{at}"


def is_table(text):
    # an expected file is a csv table, or else the error message the netlist must give
    first = text.strip().splitlines()[0] if text.strip() else ""
    return first.replace(" ", "").lower().split(",") == HEADER


def read_expected(text, source="expected file"):
    checks = []
    reader = csv.reader(io.StringIO(text))
    next(reader)
    for number, row in enumerate(reader, start=2):
        if not row or not "".join(row).strip():
            continue
        if len(row) != len(HEADER):
            raise OhmlabError(f"{source} line {number}: need {len(HEADER)} columns, found {len(row)}")
        analysis, point, signal, value, tol = (cell.strip() for cell in row)
        try:
            want, tolerance = float(value), float(tol)
        except ValueError:
            raise OhmlabError(f"{source} line {number}: value and tol must be numbers") from None
        if tolerance < 0:
            raise OhmlabError(f"{source} line {number}: tol can not be negative")
        checks.append(Check(analysis, point, signal, want, tolerance))
    if not checks:
        raise OhmlabError(f"{source} has no rows to check")
    return checks


def find_result(output, analysis):
    for result in output.results:
        if result.kind == analysis and hasattr(result, "value_at"):
            return result
    return None


def fill(check, output):
    if check.analysis == "measure":
        found = {m.name: m for m in output.measures}
        if check.signal not in found:
            check.problem = "no such measure"
        else:
            check.got = found[check.signal].value
            if check.got is None:
                check.problem = found[check.signal].problem or "measure has no value"
        return
    result = find_result(output, check.analysis)
    if result is None:
        check.problem = f"netlist has no .{check.analysis} result"
        return
    try:
        point = float(check.point) if check.point else None
        if point is None and check.analysis != "op":
            raise ValueError(f"{check.analysis} needs a point")
        check.got = result.value_at(check.signal, point)
    except (ValueError, OhmlabError) as exc:
        check.problem = str(exc)


def verify(text, expected, loader=None):
    # gives the checks and a list of problems, empty when everything matches
    if not is_table(expected):
        message = expected.strip()
        try:
            run_all(text, loader=loader)
        except OhmlabError as exc:
            if str(exc) == message:
                return [], []
            return [], [f"error was '{exc}', expected '{message}'"]
        return [], [f"netlist runs fine, but expected error '{message}'"]
    checks = read_expected(expected)
    output = run_all(text, loader=loader)
    problems = []
    for check in checks:
        fill(check, output)
        if check.ok:
            continue
        if check.problem:
            problems.append(f"{check.where()}: {check.problem}")
        else:
            off = check.got - check.want
            problems.append(
                f"{check.where()}: got {check.got:.6g}, expected {check.want:.6g} "
                f"+- {check.tol:g} (off by {off:.3g})"
            )
    return checks, problems


def check_rows(checks):
    rows = []
    for check in checks:
        got = check.got if check.got is not None else math.nan
        rows.append([check.where(), check.want, got, check.tol, "ok" if check.ok else "FAIL"])
    return ["check", "expected", "got", "tol", "status"], rows
