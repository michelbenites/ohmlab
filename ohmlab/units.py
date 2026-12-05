import math
import re

SCALE = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "mil": 25.4e-6,
    "m": 1e-3,
    "u": 1e-6,
    "µ": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}
# "meg" and "mil" must be tried before "m"
SUFFIX_ORDER = ("meg", "mil", "t", "g", "k", "m", "u", "µ", "n", "p", "f")

# 4u7 means 4.7u, 2r2 means 2.2
EMBEDDED = re.compile(r"^([+-]?\d+)(meg|[tgkmunpfrµ])(\d+)([a-z]*)$")
PLAIN = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-zµ]*)$")

ENG_PREFIX = {
    12: "T", 9: "G", 6: "Meg", 3: "k", 0: "",
    -3: "m", -6: "u", -9: "n", -12: "p", -15: "f",
}


def suffix_scale(letters):
    for suffix in SUFFIX_ORDER:
        if letters.startswith(suffix):
            return SCALE[suffix]
    # letters like "v", "ohm" or "hz" are only a unit name
    return 1.0


def parse_value(text):
    clean = text.strip().lower()
    match = EMBEDDED.match(clean)
    if match:
        whole, suffix, fraction, _unit = match.groups()
        sign = -1.0 if whole.startswith("-") else 1.0
        number = float(whole.lstrip("+-") + "." + fraction)
        return sign * number * suffix_scale(suffix)
    match = PLAIN.match(clean)
    if not match:
        raise ValueError(f"bad number '{text}'")
    return float(match.group(1)) * suffix_scale(match.group(2))


def format_eng(value, unit="", digits=4):
    if value == 0 or not math.isfinite(value):
        return f"{value:g} {unit}".strip()
    exponent = int(math.floor(math.log10(abs(value)) / 3) * 3)
    exponent = max(-15, min(12, exponent))
    scaled = value / 10.0 ** exponent
    text = f"{scaled:.{digits}g}"
    # rounding can give 1000, then move to next prefix
    if abs(float(text)) >= 1000 and exponent < 12:
        exponent += 3
        text = f"{value / 10.0 ** exponent:.{digits}g}"
    return f"{text} {ENG_PREFIX[exponent]}{unit}".strip()
