import math

import pytest

from helpers import op_values, prepared, result_of, simulate
from ohmlab.errors import NetlistError
from ohmlab.options import BOLTZMANN, CELSIUS_ZERO, CHARGE
from ohmlab.report import device_tables, power_table

MODEL = ".model jm njf vto=-2 beta=1m"
PMODEL = ".model jp pjf vto=2 beta=1m"


def bias(vd, vg, model=MODEL, extra=""):
    # drain and gate come from sources, the source pin is ground
    return ("V1 d 0 " + str(vd), "V2 g 0 " + str(vg), "J1 d g 0 jm" + extra, model, ".op")


def drain_current(*lines):
    # i(v1) is minus the current into the drain pin
    return -op_values(*lines)("i(v1)")


def op_of(*lines):
    return result_of(simulate(*lines), "op")


def test_linear_and_saturation_current():
    # beta (vgs - vto)^2 above pinch-off voltage, beta vds (2 (vgs - vto) - vds) below it
    assert drain_current(*bias(0.5, -1)) == pytest.approx(1e-3 * 0.5 * (2 - 0.5), rel=1e-6)
    assert drain_current(*bias(3, -1)) == pytest.approx(1e-3, rel=1e-6)
    assert drain_current(*bias(3, 0)) == pytest.approx(4e-3, rel=1e-6)


def test_cutoff_below_pinch_off():
    assert drain_current(*bias(5, -2.5)) == pytest.approx(0, abs=1e-9)


def test_channel_length_modulation():
    model = ".model jm njf vto=-2 beta=1m lambda=0.02"
    assert drain_current(*bias(4, -1, model)) == pytest.approx(1e-3 * (1 + 0.02 * 4), rel=1e-6)
    linear = drain_current(*bias(0.5, -1, model))
    assert linear == pytest.approx(1e-3 * 0.5 * 1.5 * (1 + 0.02 * 0.5), rel=1e-6)


def test_p_channel_is_the_mirror_image():
    n_channel = drain_current(*bias(3, -1))
    lines = ("V1 d 0 -3", "V2 g 0 1", "J1 d g 0 jp", PMODEL, ".op")
    # a p-channel part takes current out of the drain pin
    assert -drain_current(*lines) == pytest.approx(n_channel, rel=1e-9)
    assert op_values(*lines)("i(v1)") > 0


def test_drain_and_source_swap():
    # drain at -0.5 V: the source pin is now the drain, vgs = -1 + 0.5 = -0.5, vds = 0.5
    expected = 1e-3 * 0.5 * (2 * 1.5 - 0.5)
    assert op_values(*bias(-0.5, -1))("i(v1)") == pytest.approx(expected, rel=1e-6)


def test_gate_junctions_conduct_forward():
    lines = ("V1 d 0 0", "V2 g 0 0.55", "J1 d g 0 jm", MODEL, ".op")
    vt = BOLTZMANN * (27 + CELSIUS_ZERO) / CHARGE
    # both gate-source and gate-drain junctions are forward biased and carry the same current
    expected = 2 * 1e-14 * (math.exp(0.55 / vt) - 1)
    assert -op_values(*lines)("i(v2)") == pytest.approx(expected, rel=1e-3)


def test_area_scales_current_and_gate_junction():
    assert drain_current(*bias(3, -1, extra=" area=2")) == pytest.approx(2e-3, rel=1e-6)
    junction = ("V1 d 0 0", "V2 g 0 0.5", "J1 d g 0 jm area=3", MODEL, ".op")
    single = ("V1 d 0 0", "V2 g 0 0.5", "J1 d g 0 jm", MODEL, ".op")
    assert op_values(*junction)("i(v2)") == pytest.approx(3 * op_values(*single)("i(v2)"), rel=1e-3)


def test_temperature_changes_beta_and_threshold():
    model = ".model jm njf vto=-2 beta=1m vtotc=2m bex=-1.5"
    lines = (*bias(3, -1, model)[:-1], ".temp 127", ".op")
    beta = 1e-3 * ((127 + CELSIUS_ZERO) / (27 + CELSIUS_ZERO)) ** -1.5
    # vto moves by 2 mV for each degree: -2 + 0.2
    # the reverse gate junction leaks about 0.1 nA at 127 C, that is why rel is not smaller
    assert drain_current(*lines) == pytest.approx(beta * (-1 + 1.8) ** 2, rel=1e-4)
    # with tnom at 127 C nothing moves
    assert drain_current(*lines[:-1], ".options tnom=127", ".op") == pytest.approx(1e-3, rel=1e-6)


def test_temperature_step_runs_the_setup_again():
    model = ".model jm njf vto=-2 beta=1m vtotc=2m"
    lines = (*bias(3, -1, model), ".measure op id find i(v1)", ".step temp list 27 127")
    first, second = (run.measures[0].value for run in simulate(*lines).runs)
    assert first == pytest.approx(-1e-3, rel=1e-6)
    assert second == pytest.approx(-1e-3 * (0.8 / 1) ** 2 * (400.15 / 300.15) ** -1.5, rel=1e-4)


def test_operating_regions_and_power():
    regions = []
    for vd, vg in ((5, -3), (0.5, -1), (5, -1)):
        info = device_tables(op_of(*bias(vd, vg)))[0]
        regions.append(dict(zip(info.headers, info.rows[0]))["region"])
    assert regions == ["cutoff", "linear", "saturation"]
    row = dict(zip(info.headers, info.rows[0]))
    assert (row["vgs"], row["vds"], row["vto"]) == (-1, 5, -2)
    assert row["gm"] == pytest.approx(2e-3) and row["id"] == pytest.approx(1e-3)
    assert device_tables(op_of(*bias(5, -1)))[0].label == "JFETs"
    assert sum(p for _, p in power_table(op_of(*bias(5, -1))).rows) == pytest.approx(0, abs=1e-9)


def test_p_channel_region_and_pinch_off_are_reported_with_sign():
    info = device_tables(op_of("V1 d 0 -5", "V2 g 0 1", "J1 d g 0 jp", PMODEL, ".op"))[0]
    row = dict(zip(info.headers, info.rows[0]))
    assert (row["vgs"], row["vds"], row["vto"], row["region"]) == (1, -5, 2, "saturation")
    assert row["id"] == pytest.approx(-1e-3)


def test_self_bias_for_both_polarities():
    n = op_values("V1 dd 0 12", "RD dd d 4.7k", "RS s 0 1k", "RG g 0 1meg", "J1 d g s jm", MODEL, ".op")
    p = op_values("V1 dd 0 -12", "RD dd d 4.7k", "RS s 0 1k", "RG g 0 1meg", "J1 d g s jp", PMODEL, ".op")
    # id (2 - 1000 id)^2 = 1 mA / 1m is solved by 1 mA, so the source is at 1 V
    assert n("v(s)") == pytest.approx(1.0, abs=1e-4)
    assert p("v(s)") == pytest.approx(-1.0, abs=1e-4)


def test_transconductance_and_output_conductance():
    model = ".model jm njf vto=-2 beta=1m lambda=0.05"
    lines = ("V1 d 0 6 ac 0", "V2 g 0 -1 ac 1", "J1 d g 0 jm", model, ".ac list 1k")
    gm = abs(result_of(simulate(*lines), "ac").value_at("i(v1)", 1000))
    # gm = 2 beta (vgs - vto) (1 + lambda vds)
    assert gm == pytest.approx(2e-3 * 1 * (1 + 0.05 * 6), rel=1e-6)
    lines = ("V1 d 0 6 ac 1", "V2 g 0 -1 ac 0", "J1 d g 0 jm", model, ".ac list 1k")
    gds = abs(result_of(simulate(*lines), "ac").value_at("i(v1)", 1000))
    # gds = beta (vgs - vto)^2 lambda
    assert gds == pytest.approx(1e-3 * 0.05, rel=1e-4)


def test_voltage_gain_with_the_transfer_function():
    lines = ("V1 dd 0 12", "RD dd d 4.7k", "V2 g 0 -1", "J1 d g 0 jm", MODEL, ".tf v(d) v2")
    table = dict((row[0], row[1]) for row in result_of(simulate(*lines), "tf").rows)
    assert table["v(d)/v2"] == pytest.approx(-2e-3 * 4700, rel=1e-6)
    assert table["output resistance at v(d)"] == pytest.approx(4700, rel=1e-4)


def test_gate_capacitance_makes_a_low_pass():
    model = ".model jm njf vto=-2 beta=1m cgs=2p cgd=1p pb=1"
    lines = ("V1 in 0 -1 ac 1", "R1 in g 10k", "V2 d 0 5", "J1 d g 0 jm", model, ".ac list 10meg")
    # depletion capacitance c0 / sqrt(1 - v / pb) at vgs = -1 V and vgd = -6 V
    c_total = 2e-12 / math.sqrt(2) + 1e-12 / math.sqrt(7)
    expected = 1 / math.sqrt(1 + (2 * math.pi * 10e6 * 10e3 * c_total) ** 2)
    assert result_of(simulate(*lines), "ac").value_at("vm(g)", 10e6) == pytest.approx(expected, rel=2e-3)


def test_gate_capacitance_slows_the_transient():
    base = ("V1 in 0 pulse(-1 0 0 1n 1n 1 2)", "R1 in g 10k", "V2 d 0 5", "J1 d g 0 jm")
    plain = result_of(simulate(*base, MODEL, ".tran 1n 400n"), "tran")
    slow = result_of(simulate(*base, ".model jm njf vto=-2 beta=1m cgs=5p cgd=5p", ".tran 1n 400n"), "tran")
    assert slow.value_at("v(g)", 20e-9) < plain.value_at("v(g)", 20e-9) - 0.1
    assert slow.value_at("v(g)", 400e-9) == pytest.approx(0, abs=1e-2)


def test_noise_of_the_channel():
    lines = ("V1 dd 0 12", "RD dd d 4.7k", "V2 g 0 -1", "J1 d g 0 jm", MODEL, ".noise v(d) v2 dec 1 1k 1k")
    table, contributions = [r for r in simulate(*lines).results if r.kind == "noise"]
    rows = {row[0]: row[1] for row in contributions.rows}
    kt = BOLTZMANN * (27 + CELSIUS_ZERO)
    # channel current noise 8 k t gm / 3 flows in the drain resistor
    assert rows["j1 channel"] == pytest.approx(math.sqrt(8 * kt * 2e-3 / 3) * 4700, rel=1e-6)
    assert "j1 gate-source shot" in rows and "j1 gate-drain shot" in rows
    # the drain resistor alone: a current noise 4 k t / rd over the output resistance rd
    assert rows["rd thermal"] == pytest.approx(math.sqrt(4 * kt * 4700), rel=1e-6)


def test_current_is_not_available_in_ac():
    ac = result_of(simulate("V1 d 0 5 ac 1", "V2 g 0 -1", "J1 d g 0 jm", MODEL, ".ac list 1k"), "ac")
    with pytest.raises(NetlistError, match="current of 'j1' is not available"):
        ac.signal("i(j1)")


def test_text_and_floating_check():
    p = prepared(*bias(5, -1))
    assert p.circuit.by_name["j1"].describe() == "j1 d g 0 njf model jm"
    # a gate with nothing else on it has a path to the source through its junctions
    assert prepared("V1 d 0 1", "J1 d g 0 jm", MODEL, ".op").warnings == [
        "line 3: node 'g' has only one connection"
    ]


@pytest.mark.parametrize("lines, message", [
    (("J1 d g 0 zz", MODEL), "jfet model 'zz' is not defined"),
    (("J1 d g 0 jmm", MODEL), "jfet model 'jmm' is not defined, did you mean 'jm'?"),
    (("J1 d g 0 dd", ".model dd d"), "jfet model 'dd' is not defined"),
    (("J1 d g 0 jm area=0", MODEL), "jfet area must be above zero"),
    (("J1 d g 0 jm size=2", MODEL), "unknown parameter 'size' for 'j1'"),
    (("J1 d g jm", MODEL), "'j1' needs a jfet model name"),
    (("J1 d g 0 jm", ".model jm njf beta=0"), "model 'jm': beta must be above zero"),
    (("J1 d g 0 jm", ".model jm njf cgs=-1p"), "model 'jm': cgs can not be negative"),
    (("J1 d g 0 jm", ".model jm njf fc=0.99"), "fc in [0, 0.95]"),
    (("J1 d g 0 jm", ".model jm njf kp=1"), "unknown parameter 'kp' for model type 'njf'"),
])
def test_jfet_errors(lines, message):
    with pytest.raises(NetlistError) as info:
        simulate("V1 d 0 1", "V2 g 0 0", *lines, ".op")
    assert message in str(info.value)


def test_models_list_has_the_jfet_types():
    from ohmlab.models import model_help
    assert model_help("njf").startswith("njf (jfet j): beta=0.0001")
    assert "vto=-2" in model_help("njf") and "vto=2" in model_help("pjf")
