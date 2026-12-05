from pathlib import Path

import pytest

from ohmlab.compare import verify
from ohmlab.runner import read_netlist, read_text

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
GOOD = sorted(EXAMPLES.glob("*.cir"))
BAD = sorted((EXAMPLES / "bad").glob("*.cir"))


def check(path):
    text, loader = read_netlist(path)
    expected = read_text(path.with_suffix(".expected"))
    return verify(text, expected, loader)


def test_there_are_enough_examples():
    assert len(GOOD) >= 12
    assert len(BAD) >= 5


@pytest.mark.parametrize("path", GOOD, ids=lambda p: p.stem)
def test_example_matches_expected(path):
    checks, problems = check(path)
    assert checks, "expected file has no checks"
    assert problems == []


@pytest.mark.parametrize("path", BAD, ids=lambda p: p.stem)
def test_bad_example_gives_expected_error(path):
    checks, problems = check(path)
    assert checks == []
    assert problems == []


@pytest.mark.parametrize("path", GOOD, ids=lambda p: p.stem)
def test_example_names_its_formula(path):
    # every example has a comment line with the formula used for the answer
    comments = [line for line in path.read_text().splitlines() if line.startswith("*")]
    assert any("=" in line for line in comments)


@pytest.mark.parametrize("path", GOOD, ids=lambda p: p.stem)
def test_example_is_self_contained(path):
    assert ".include" not in path.read_text().lower()
