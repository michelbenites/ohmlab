import math

import numpy as np
import pytest

from ohmlab.errors import NetlistError
from ohmlab.parser import parse_netlist


def analysis(line):
    return parse_netlist(f"title\n{line}\n").analyses[0]


def netlist_of(*lines):
    return parse_netlist("title\n" + "\n".join(lines) + "\n")


def error_of(line):
    with pytest.raises(NetlistError) as info:
        parse_netlist(f"title\n{line}\n")
    return str(info.value)


def test_op():
    assert analysis(".op").kind == "op"
    assert error_of(".op now") == "line 2: unexpected 'now' at end of '.op'"


def test_dc_linear_and_nested():
    dc = analysis(".dc v1 0 1 0.25 v2 0 2 1")
    assert list(dc.points()) == [0, 0.25, 0.5, 0.75, 1.0]
    assert dc.outer.name == "v2"
    assert list(dc.outer_points()) == [0, 1, 2]
    assert dc.source == "v1"
    assert analysis(".dc v1 0 1 0.5").outer_points() == [None]


def test_dc_dec_and_list():
    dc = analysis(".dc dec i1 1u 1m 1")
    assert np.allclose(dc.points(), [1e-6, 1e-5, 1e-4, 1e-3])
    assert list(analysis(".dc v1 list 3 1 2").points()) == [3, 1, 2]
    assert len(analysis(".dc oct v1 1 8 1").points()) == 4
    assert list(analysis(".dc temp 0 50 25").points()) == [0, 25, 50]
    assert list(analysis(".dc r1 1k 2k 1k").points()) == [1000, 2000]


@pytest.mark.parametrize("line, message", [
    (".dc c1 0 1 0.1", "can sweep a v or i source, a resistor or temp, not 'c1'"),
    (".dc v1 0 1 0", "step can not be zero"),
    (".dc v1 0 1 -0.1", "wrong sign"),
    (".dc v1 0 1 1e-9", "too many points"),
    (".dc v1 0 1 0.1 v1 0 1 1", "same source two times"),
    (".dc r1 0 1k 100", "must stay above zero ohm"),
    (".dc dec v1 0 1 1", "dec sweep must start above zero"),
    (".dc dec v1 1 10 0.5", "whole number above zero"),
    (".dc dec v1 10 1 1", "stop value is lower"),
    (".dc dec v1 list 1 2", "list can not be used with dec"),
    (".dc v1 list", "list needs at least one value"),
])
def test_dc_errors(line, message):
    assert message in error_of(line)


def test_ac_modes():
    ac = analysis(".ac dec 10 1 1k")
    freqs = ac.frequencies()
    assert len(freqs) == 31
    assert freqs[0] == 1 and freqs[-1] == pytest.approx(1000)
    assert len(analysis(".ac lin 5 1 5").frequencies()) == 5
    assert len(analysis(".ac oct 1 1 16").frequencies()) == 5
    assert list(analysis(".ac list 10 100").frequencies()) == [10, 100]
    assert ac.sweep.describe() == "frequency dec from 1 to 1000"


@pytest.mark.parametrize("line, message", [
    (".ac log 10 1 1k", "mode must be dec, oct, lin or list, not 'log'"),
    (".ac dec 0 1 1k", "whole number above zero"),
    (".ac dec 10 0 1k", "must start above zero"),
    (".ac dec 10 1k 1", "stop value is lower"),
    (".ac list 0 10", "frequencies must be above zero"),
])
def test_ac_errors(line, message):
    assert message in error_of(line)


def test_tran():
    tran = analysis(".tran 1u 1m")
    assert (tran.tstep, tran.tstop, tran.tstart, tran.uic) == (1e-6, 1e-3, 0.0, False)
    assert tran.tmax == pytest.approx(1e-6)
    tran = analysis(".tran 1u 1m 0.5m 10u uic")
    assert tran.uic
    assert (tran.tstart, tran.tmax) == pytest.approx((0.5e-3, 10e-6))
    assert analysis(".tran 10u 100u").tmax == pytest.approx(2e-6)


@pytest.mark.parametrize("line, message", [
    (".tran 0 1m", "must be above zero"),
    (".tran 1m 1u", "step is bigger than stop time"),
    (".tran 1u 1m 2m", "start time must be between 0 and stop time"),
    (".tran 1u 1m 0 -1", "max step can not be negative"),
])
def test_tran_errors(line, message):
    assert message in error_of(line)


def test_small_signal_directives():
    tf = analysis(".tf v(out) v1")
    assert (tf.kind, tf.output, tf.source) == ("tf", "v(out)", "v1")
    assert analysis(".pz v(out) i1").kind == "pz"
    assert analysis(".sens v(out,0)").output == "v(out,0)"
    noise = analysis(".noise v(out) v1 dec 1 1 100")
    assert len(noise.frequencies()) == 3
    four = analysis(".four 1k v(a) v(b)")
    assert four.probes == ["v(a)", "v(b)"] and four.harmonics == 9


@pytest.mark.parametrize("line, message", [
    (".tf i(v1) v1", "output must be a voltage"),
    (".tf v(out) r1", "input must be a v or i source, not 'r1'"),
    (".four 0 v(a)", "frequency must be above zero"),
    (".four 1k", "needs at least one signal"),
])
def test_small_signal_errors(line, message):
    assert message in error_of(line)


def test_step():
    step = netlist_of(".step param r 1k 3k 1k").step
    assert (step.target, step.values) == ("r", [1000.0, 2000.0, 3000.0])
    assert netlist_of(".step temp list 0 50").step.values == [0.0, 50.0]
    assert netlist_of(".step dec param r 1 100 1").step.values == pytest.approx([1, 10, 100])
    assert "param or temp" in error_of(".step volt r 1 2 1")
    assert "too many points" in error_of(".step param r 1 2000 1")
    assert "more than 1000 values" in error_of(".step dec param r 1 1e9 200")
    assert "list can not be used with oct" in error_of(".step oct param r list 1 2")


def test_mc_and_wc():
    mc = netlist_of(".mc 20 seed=4 dist=gauss").mc
    assert (mc.runs, mc.seed, mc.distribution) == (20, 4, "gauss")
    assert netlist_of(".mc 3").mc.distribution == "uniform"
    assert netlist_of(".wc").wc.line == 2
    assert "dist must be uniform or gauss" in error_of(".mc 5 dist=flat")
    assert "use seed= or dist=" in error_of(".mc 5 runs=3")
    assert "whole number from 1 to 1000" in error_of(".mc 0")
    assert "seed must be a whole number" in error_of(".mc 5 seed=1.5")
    assert "unexpected 'x'" in error_of(".wc x")


def test_print():
    spec = netlist_of(".print tran v(a) i(v1)").prints[0]
    assert (spec.kind, spec.probes) == ("tran", ["v(a)", "i(v1)"])
    assert "needs op, dc, ac or tran, not 'foo'" in error_of(".print foo v(a)")
    assert "needs at least one signal" in error_of(".print dc")


def test_measure_kinds():
    specs = netlist_of(
        ".measure tran top max v(a) from=1m to=2m",
        ".measure tran t1 when v(a)=0.5 rise=2",
        ".measure tran dt trig v(a) val=0.1 rise=1 targ v(a) val=0.9 fall=1",
        ".measure ac gain find vdb(out) at=1k",
        ".measure dc ratio param={top/2}",
        ".measure op vo find v(out)",
    ).measures
    top, t1, dt, gain, ratio, vo = specs
    assert (top.function, top.start, top.stop) == ("max", 1e-3, 2e-3)
    assert (t1.target, t1.edge, t1.count) == (0.5, "rise", 2)
    assert (dt.target, dt.target_probe, dt.target_value, dt.target_edge) == (0.1, "v(a)", 0.9, "fall")
    assert (gain.at, gain.probe) == (1000.0, "vdb(out)")
    assert ratio.expression == "top/2"
    assert (vo.kind, vo.at) == ("op", None)
    assert top.stop > top.start and t1.stop == math.inf


@pytest.mark.parametrize("line, message", [
    (".measure foo a max v(x)", "needs op, dc, ac or tran"),
    (".measure tran a big v(x)", "unknown measure function 'big'"),
    (".measure tran a find v(x)", "find needs at=value"),
    (".measure tran a max v(x) from=2 to=1", "'from' must be lower than 'to'"),
    (".measure tran a when v(x) 1", "expected '=' after the signal"),
    (".measure tran a when v(x)=1 rise=0", "rise count must be a whole number"),
    (".measure tran a trig v(x) val=1", "trig needs a targ part"),
    (".measure tran a trig v(x) 1", "trig and targ need val=<level>"),
    (".measure op a max v(x)", "op can only use find or param"),
    (".measure tran a max v(x) at=1", "unknown parameter 'at'"),
])
def test_measure_errors(line, message):
    assert message in error_of(line)


def test_ic_and_nodeset():
    netlist = netlist_of(".ic v(a)=1 v(b)=2", ".nodeset v(c)=0.5")
    assert netlist.initial == {"a": 1.0, "b": 2.0}
    assert netlist.nodeset == {"c": 0.5}
    assert "only accepts v(node)=value" in error_of(".ic i(v1)=1")
    assert "expected '=' after 'v(a)'" in error_of(".ic v(a) 1")
    assert "needs" in error_of(".ic")
