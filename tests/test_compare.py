import math

import pytest

from helpers import netlist
from ohmlab.compare import Check, check_rows, is_table, read_expected, verify
from ohmlab.errors import OhmlabError

DIVIDER = netlist("V1 a 0 10", "R1 a b 1k", "R2 b 0 1k", ".op", ".dc v1 0 10 5",
                  ".measure op vb find v(b)")
HEADER = "analysis,point,signal,value,tol\n"


def test_is_table():
    assert is_table(HEADER + "op,,v(b),5,0.1\n")
    assert is_table("Analysis, Point, Signal, Value, Tol\n")
    assert not is_table("line 3: some error\n")
    assert not is_table("")


def test_read_expected():
    checks = read_expected(HEADER + "op,,v(b),5,0.1\n\ndc,5,v(b),2.5,1e-3\n")
    assert len(checks) == 2
    assert checks[1] == Check("dc", "5", "v(b)", 2.5, 1e-3)


@pytest.mark.parametrize("body, message", [
    ("op,,v(b),5\n", "line 2: need 5 columns, found 4"),
    ("op,,v(b),five,0.1\n", "value and tol must be numbers"),
    ("op,,v(b),5,-1\n", "tol can not be negative"),
    ("", "has no rows to check"),
])
def test_read_expected_errors(body, message):
    with pytest.raises(OhmlabError, match=message):
        read_expected(HEADER + body)


def test_verify_passes():
    checks, problems = verify(DIVIDER, HEADER + "op,,v(b),5,1e-9\ndc,5,v(b),2.5,1e-9\nmeasure,,vb,5,1e-9\n")
    assert problems == []
    assert all(c.ok for c in checks)
    headers, rows = check_rows(checks)
    assert headers[-1] == "status" and rows[0][0] == "op v(b)" and rows[1][0] == "dc v(b) at 5"


def test_verify_reports_problems():
    expected = HEADER + "\n".join([
        "op,,v(b),4,0.1",
        "measure,,nope,1,0.1",
        "ac,1,v(b),1,0.1",
        "dc,,v(b),1,0.1",
        "dc,50,v(b),1,0.1",
    ])
    checks, problems = verify(DIVIDER, expected)
    assert problems[0] == "op v(b): got 5, expected 4 +- 0.1 (off by 1)"
    assert problems[1] == "measure nope: no such measure"
    assert problems[2] == "ac v(b) at 1: netlist has no .ac result"
    assert problems[3] == "dc v(b): dc needs a point"
    assert "outside the dc sweep" in problems[4]
    assert math.isnan(check_rows(checks)[1][1][2])


def test_verify_failed_measure():
    text = netlist("V1 a 0 1", "R1 a 0 1", ".tran 1m 2m", ".measure tran t when v(a)=5")
    _, problems = verify(text, HEADER + "measure,,t,1,0.1\n")
    assert "never reaches 5" in problems[0]


def test_verify_expected_error():
    bad = netlist("V1 a 0 1", "R1 a 0 1", "R1 a 0 2", ".op")
    assert verify(bad, "line 4: duplicate name 'r1', first used on line 3\n") == ([], [])
    _, problems = verify(bad, "line 9: other\n")
    assert problems == ["error was 'line 4: duplicate name 'r1', first used on line 3', expected 'line 9: other'"]
    _, problems = verify(DIVIDER, "some error\n")
    assert problems == ["netlist runs fine, but expected error 'some error'"]
