from helpers import simulate
from ohmlab.raw import raw_text, sweep_type, write_raw


def test_transient_raw():
    text = raw_text(simulate("V1 a 0 1", "R1 a 0 1k", ".tran 1m 2m"))
    lines = text.splitlines()
    assert lines[:4] == ["Title: test circuit", "Plotname: Transient Analysis", "Flags: real", "No. Variables: 3"]
    assert lines[5:8] == ["Variables:", "\t0\ttime\ttime", "\t1\tv(a)\tvoltage"]
    assert lines[8] == "\t2\ti(v1)\tcurrent"
    assert lines[9] == "Values:"
    assert lines[10] == " 0\t0.0"
    assert lines[11] == "\t1.0"


def test_ac_raw_is_complex():
    text = raw_text(simulate("V1 a 0 ac 1", "R1 a 0 1", ".ac list 50"))
    assert "Flags: complex" in text
    assert " 0\t50.0,0.0" in text
    assert "\t1.0,0.0" in text


def test_op_and_dc_with_labels(workdir):
    output = simulate("V1 a 0 1", "R1 a 0 1", ".op", ".dc v1 0 1 1 r1 1 2 1")
    text = raw_text(output)
    assert "Plotname: Operating Point" in text
    assert "Plotname: DC transfer characteristic (r1 = 2)" in text
    assert "\t0\tv1\tvoltage" in text
    path = workdir / "out.raw"
    write_raw(path, output)
    assert path.read_text() == text


def test_sweep_types():
    assert sweep_type("temp") == "temperature"
    assert sweep_type("i1") == "current"
    assert sweep_type("r5") == "impedance"
    assert sweep_type("frequency") == "frequency"
