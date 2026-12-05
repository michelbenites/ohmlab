import pytest

from ohmlab.units import format_eng, parse_value, suffix_scale


@pytest.mark.parametrize("text, value", [
    ("1", 1.0),
    ("2.5", 2.5),
    ("-3", -3.0),
    (".5", 0.5),
    ("1e3", 1000.0),
    ("1.5e-3", 1.5e-3),
    ("10k", 10e3),
    ("1meg", 1e6),
    ("1MEG", 1e6),
    ("2m", 2e-3),
    ("4.7u", 4.7e-6),
    ("100n", 100e-9),
    ("10p", 10e-12),
    ("3f", 3e-15),
    ("1g", 1e9),
    ("2t", 2e12),
    ("1mil", 25.4e-6),
    ("5v", 5.0),
    ("10ohm", 10.0),
    ("1khz", 1e3),
    ("4u7", 4.7e-6),
    ("2r2", 2.2),
    ("1k5", 1500.0),
    ("-4u7", -4.7e-6),
])
def test_parse_value(text, value):
    assert parse_value(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "abc", "1..2", "k10", "--1"])
def test_parse_value_rejects_bad_text(text):
    with pytest.raises(ValueError):
        parse_value(text)


def test_meg_is_not_milli():
    assert suffix_scale("meg") == 1e6
    assert suffix_scale("m") == 1e-3
    assert suffix_scale("volt") == 1.0


@pytest.mark.parametrize("value, unit, text", [
    (0, "V", "0 V"),
    (1500, "Ohm", "1.5 kOhm"),
    (2.2e6, "Ohm", "2.2 MegOhm"),
    (1e-3, "A", "1 mA"),
    (4.7e-6, "F", "4.7 uF"),
    (-0.5, "V", "-500 mV"),
    (999.99, "", "1 k"),
    (12, "", "12"),
])
def test_format_eng(value, unit, text):
    assert format_eng(value, unit) == text


def test_format_eng_keeps_inf():
    assert format_eng(float("inf"), "V") == "inf V"


def test_format_eng_digits():
    assert format_eng(1234.5678, "", digits=6) == "1.23457 k"
