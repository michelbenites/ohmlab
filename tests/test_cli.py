import json

import pytest

from helpers import netlist
from ohmlab.cli import EXIT_MISMATCH, EXIT_NETLIST, EXIT_OK, EXIT_SOLVER, main

DIVIDER = netlist("V1 a 0 10", "R1 a b 1k", "R2 b 0 1k", ".op", ".dc v1 0 10 5",
                  ".measure op vb find v(b)")


@pytest.fixture
def divider(workdir):
    path = workdir / "divider.cir"
    path.write_text(DIVIDER)
    return path


def run_cli(capsys, *args):
    code = main([str(a) for a in args])
    out, err = capsys.readouterr()
    return code, out, err


def test_run_prints_tables(capsys, divider):
    code, out, _ = run_cli(capsys, "run", divider)
    assert code == EXIT_OK
    assert out.startswith("test circuit\n")
    assert "DC operating point" in out and "DC sweep (3 points)" in out
    assert "vb  5" in out


def test_run_files(capsys, divider, workdir):
    base = workdir / "res.csv"
    code, _, err = run_cli(capsys, "run", divider, "--quiet", "--csv", base, "--json", workdir / "r.json",
                           "--raw", workdir / "r.raw", "--save-op", workdir / "op.cir")
    assert code == EXIT_OK
    assert (workdir / "res_op.csv").read_text().splitlines()[0] == "v(a),v(b),i(v1)"
    assert (workdir / "res_dc.csv").exists()
    assert json.loads((workdir / "r.json").read_text())["title"] == "test circuit"
    assert (workdir / "r.raw").read_text().startswith("Title: test circuit")
    assert ".nodeset v(a)=10 v(b)=5" in (workdir / "op.cir").read_text()
    assert f"wrote {base.with_name('res_op.csv')}" in err


def test_run_step_csv_has_summary(capsys, workdir):
    path = workdir / "step.cir"
    path.write_text(netlist("V1 a 0 1", "R1 a 0 1", ".op", ".measure op i find i(v1)", ".temp 0 50"))
    code, out, _ = run_cli(capsys, "run", path, "--csv", workdir / "s.csv")
    assert code == EXIT_OK
    assert "=== temp = 0 C ===" in out and "Step summary: measures for each run" in out
    names = sorted(p.name for p in workdir.glob("s_*.csv"))
    assert names == ["s_measures.csv", "s_step1_op.csv", "s_step2_op.csv"]


def test_run_extras(capsys, workdir):
    path = workdir / "dev.cir"
    path.write_text(netlist("V1 a 0 5", "R1 a b 1k", "D1 b 0 dd", ".model dd d", ".op", ".dc v1 0 5 1"))
    code, out, _ = run_cli(capsys, "run", path, "--power", "--devices", "--stats", "--plot", "v(b)",
                           "--signals", "v(b)", "--precision", "3", "--max-rows", "2")
    assert code == EXIT_OK
    assert "Power report" in out and "Device operating points: Diodes" in out
    assert "Solver statistics" in out and "newton iterations" in out
    assert "* v(b)" in out
    assert "(2 of 6 rows shown" in out


def test_run_histogram(capsys, workdir):
    path = workdir / "mc.cir"
    path.write_text(netlist("V1 a 0 1", "R1 a 0 1k tol=0.1", ".op", ".measure op i find i(v1)", ".mc 12"))
    _, out, _ = run_cli(capsys, "run", path, "--max-rows", "3")
    assert "Histogram of i (12 values)" in out


def test_run_options(capsys, divider):
    assert run_cli(capsys, "run", divider, "--precision", "0")[2] == f"error: {divider}: --precision must be 1 or more\n"
    assert "--max-rows can not be negative" in run_cli(capsys, "run", divider, "--max-rows", "-1")[2]


def test_netlist_error_exit_code(capsys, workdir):
    path = workdir / "bad.cir"
    path.write_text(netlist("V1 a 0 1", "R1 a 0 1", "R1 a 0 2", ".op"))
    code, _, err = run_cli(capsys, "run", path)
    assert code == EXIT_NETLIST
    assert err == f"error: {path}: line 4: duplicate name 'r1', first used on line 3\n"


def test_solver_error_exit_code(capsys, workdir):
    path = workdir / "hard.cir"
    path.write_text(netlist("I1 0 a 1", "D1 a 0 dd", ".model dd d", ".options maxiter=1", ".op"))
    code, _, err = run_cli(capsys, "run", path)
    assert code == EXIT_SOLVER
    assert "converge" in err


def test_warnings_go_to_stderr(capsys, workdir):
    path = workdir / "warn.cir"
    path.write_text(netlist("V1 a 0 1", "R1 a 0 1", "R2 a b 1", ".op"))
    _, _, err = run_cli(capsys, "run", path, "--quiet")
    assert err == f"warning: {path}: line 4: node 'b' has only one connection\n"


def test_write_error(capsys, divider, workdir):
    code, _, err = run_cli(capsys, "run", divider, "--quiet", "--json", workdir / "no" / "dir" / "x.json")
    assert code == EXIT_NETLIST
    assert "can not write" in err


def test_check(capsys, workdir):
    path = workdir / "c.cir"
    path.write_text(netlist(
        "V1 a 0 ac 1", "R1 a b 1k tol=0.05", "C1 b 0 1u", ".op", ".dc v1 0 1 0.5 r1 1k 2k 1k",
        ".ac dec 10 1 1k", ".tran 1u 1m uic", ".tf v(b) v1", ".sens v(b)", ".noise v(b) v1 dec 1 1 10",
        ".four 1k v(b)", ".pz v(b) v1", ".mc 5", ".measure op x find v(b)",
    ))
    code, out, _ = run_cli(capsys, "check", path)
    assert code == EXIT_OK
    assert "Nodes (2): a, b" in out
    assert "  r1 a b 1 kOhm" in out
    assert ".dc  sweep v1 lin from 0 to 1 (3 points), for each r1 lin from 1000 to 2000" in out
    assert ".ac  dec from 1 Hz to 1 kHz (31 points)" in out
    assert ".tran  step 1 us stop 1 ms max step 1 us, uic" in out
    assert ".tf  v(b) from v1" in out and ".sens  v(b)" in out and ".pz  v(b) from v1" in out
    assert ".noise  v(b) from v1, dec from 1 Hz to 10 Hz (2 points)" in out
    assert ".four  1 kHz of v(b)" in out
    assert "Monte Carlo: 5 runs, uniform, seed 1" in out
    assert "Parts with tol: r1" in out
    assert "Parameters:" not in out
    assert out.rstrip().endswith("Netlist is OK.")


def test_check_step_and_wc(capsys, workdir):
    path = workdir / "w.cir"
    path.write_text(netlist("V1 a 0 1", "R1 a 0 1k tol=0.1", ".op", ".wc"))
    assert "Worst case: 2 corners" in run_cli(capsys, "check", path)[1]
    path.write_text(netlist("V1 a 0 1", "R1 a 0 1k", ".op", ".step temp 0 50 25"))
    assert "Step: temp over 3 values" in run_cli(capsys, "check", path)[1]


def test_matrix(capsys, divider):
    code, out, _ = run_cli(capsys, "matrix", divider)
    assert code == EXIT_OK
    assert "MNA matrix at the operating point" in out
    assert "Condition number:" in out
    assert "i(v1)       1       0      0   10" in out


def test_verify(capsys, divider, workdir):
    expected = divider.with_suffix(".expected")
    expected.write_text("analysis,point,signal,value,tol\nop,,v(b),5,1e-6\n")
    code, out, _ = run_cli(capsys, "verify", divider)
    assert code == EXIT_OK and out.rstrip().endswith("ok, 1 values match")
    other = workdir / "other.txt"
    other.write_text("analysis,point,signal,value,tol\nop,,v(b),4,1e-6\n")
    code, out, _ = run_cli(capsys, "verify", divider, other)
    assert code == EXIT_MISMATCH
    assert "FAIL op v(b): got 5, expected 4" in out


def test_verify_error_netlist(capsys, workdir):
    path = workdir / "bad.cir"
    path.write_text(netlist("V1 a 0 1", ".op"))
    path.with_suffix(".expected").write_text("line 2: node 'a' has only one connection\n")
    code, out, _ = run_cli(capsys, "verify", path)
    assert code == EXIT_MISMATCH
    assert out.startswith("FAIL netlist runs fine")


def test_models_and_flatten(capsys, divider):
    code, out, _ = run_cli(capsys, "models", "csw")
    assert code == EXIT_OK and out.startswith("csw (current switch w)")
    code, out, _ = run_cli(capsys, "flatten", divider)
    assert code == EXIT_OK
    assert out.splitlines()[0] == "test circuit"
    assert "r1 a b 1k" in out


def test_missing_file(capsys, workdir):
    code, _, err = run_cli(capsys, "check", workdir / "none.cir")
    assert code == EXIT_NETLIST
    assert "can not read" in err


def test_help_and_version(capsys):
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    assert capsys.readouterr().out.startswith("ohmlab 0.1.0")


def test_check_lists_definitions(capsys, workdir):
    path = workdir / "defs.cir"
    path.write_text(netlist(
        ".param gain=2k", ".global vdd", ".model dd d", ".subckt part a", "R1 a vdd 1k", ".ends",
        "V1 vdd 0 5", "X1 n part", "D1 n 0 dd", ".op",
    ))
    out = run_cli(capsys, "check", path)[1]
    assert "Parameters: gain=2 k" in out
    assert "Models: dd" in out and "Subcircuits: part" in out and "Global nodes: vdd" in out
