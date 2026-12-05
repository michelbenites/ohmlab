import csv
import json
import math

import pytest

from helpers import result_of, simulate
from ohmlab.errors import OhmlabError
from ohmlab.measure import Measurement
from ohmlab.output import (
    csv_paths, format_measures, format_number, format_result, format_table, nodeset_text,
    output_data, pick_rows, plain, unit_of, write_csv, write_json, write_nodeset,
)
from ohmlab.results import TableResult

DIVIDER = ("V1 a 0 10", "R1 a b 1k", "R2 b 0 1k", ".op")


def test_format_number_and_plain():
    assert format_number(1234567.0, 3) == "1.23e+06"
    assert format_number("text", 3) == "text"
    assert plain(math.inf) is None
    assert plain("x") == "x"
    assert plain(2) == 2.0


def test_pick_rows_keeps_ends():
    assert pick_rows(5, 0) == [0, 1, 2, 3, 4]
    rows = pick_rows(100, 5)
    assert rows[0] == 0 and rows[-1] == 99 and len(rows) == 5


def test_format_table():
    text = format_table(["x", "value"], [[1, 2.5], [10, 3]])
    assert text.splitlines() == [" x  value", "--  -----", " 1    2.5", "10      3"]
    short = format_table(["x"], [[k] for k in range(10)], max_rows=3)
    assert short.splitlines()[-1] == "(3 of 10 rows shown, use --max-rows 0 to see all)"


@pytest.mark.parametrize("name, unit", [
    ("v(a)", "V"), ("i(v1)", "A"), ("p(r1)", "W"), ("vdb(a)", "dB"), ("vp(a)", "deg"),
    ("vg(a)", "s"), ("{v(a)*2}", ""),
])
def test_unit_of(name, unit):
    assert unit_of(name) == unit


def test_format_op_and_titles():
    result = result_of(simulate(*DIVIDER), "op")
    text = format_result(result)
    assert text.splitlines()[0] == "DC operating point"
    assert "v(b)   5 V" in text
    assert "i(v1)  -5 mA" in text
    tran = result_of(simulate(*DIVIDER[:-1], ".tran 1m 2m"), "tran")
    assert format_result(tran, max_rows=2).startswith("Transient analysis (")


def test_format_table_result_with_notes():
    table = TableResult("tf", ["name", "value"], [["gain", 0.5]], ["a note"], "for v1")
    assert format_result(table).splitlines() == [
        "Transfer function: for v1", "", "name  value", "----  -----", "gain    0.5", "a note",
    ]


def test_format_measures():
    text = format_measures([Measurement("rise", "tran", 1.5e-6), Measurement("x", "tran", problem="oops")])
    assert text.splitlines() == ["Measurements", "", "rise  1.5e-06", "x     failed: oops"]


def test_csv_paths():
    assert [p.name for p in csv_paths("out.csv", ["tran"])] == ["out.csv"]
    names = [p.name for p in csv_paths("out.csv", ["op", "dc", "dc"])]
    assert names == ["out_op.csv", "out_dc.csv", "out_dc2.csv"]
    assert csv_paths("res", ["a", "b"])[0].name == "res_a.csv"


def test_write_csv(workdir):
    path = workdir / "t.csv"
    write_csv(path, ["x", "y"], [[1, 0.1], ["note", 2]])
    with open(path, newline="") as handle:
        assert list(csv.reader(handle)) == [["x", "y"], ["1.0", "0.1"], ["note", "2.0"]]


def test_json(workdir):
    output = simulate(*DIVIDER, ".measure op vb find v(b)")
    data = output_data(output)
    assert data["title"] == "test circuit"
    assert data["runs"][0]["results"][0]["headers"] == ["v(a)", "v(b)", "i(v1)"]
    assert data["runs"][0]["measures"] == [{"name": "vb", "value": 5.0, "problem": ""}]
    path = workdir / "o.json"
    write_json(path, output)
    assert json.loads(path.read_text())["runs"][0]["results"][0]["rows"][0][1] == 5.0


def test_nodeset(workdir):
    output = simulate(*DIVIDER)
    assert nodeset_text(output).splitlines() == [
        "* operating point of: test circuit", ".nodeset v(a)=10 v(b)=5",
    ]
    path = workdir / "op.cir"
    write_nodeset(path, output)
    assert path.read_text().startswith("* operating point")
    with pytest.raises(OhmlabError, match="--save-op needs an .op analysis"):
        nodeset_text(simulate("V1 a 0 1", "R1 a 0 1", ".dc v1 0 1 1"))
