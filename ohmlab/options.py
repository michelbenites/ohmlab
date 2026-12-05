from dataclasses import dataclass, fields

from .errors import NetlistError, suggest

BOLTZMANN = 1.380649e-23
CHARGE = 1.602176634e-19
CELSIUS_ZERO = 273.15
NOMINAL_TEMP = 27.0

CHOICES = {
    "method": ("trap", "euler", "gear"),
    "step": ("adaptive", "fixed"),
}
# numbers that must be above zero
POSITIVE = ("reltol", "abstol", "vntol", "trtol", "maxiter")


@dataclass
class SimOptions:
    reltol: float = 1e-3
    abstol: float = 1e-12
    vntol: float = 1e-6
    gmin: float = 1e-12
    maxiter: int = 100
    trtol: float = 1.0
    temp: float = NOMINAL_TEMP
    # temperature where the part values are given, tc and model values are for this one
    tnom: float = NOMINAL_TEMP
    method: str = "trap"
    step: str = "adaptive"

    @property
    def kt(self):
        return BOLTZMANN * (self.temp + CELSIUS_ZERO)

    @property
    def thermal_voltage(self):
        return self.kt / CHARGE

    def set(self, key, value, line=None):
        names = {f.name: f for f in fields(self)}
        if key not in names:
            raise NetlistError(f"unknown option '{key}'{suggest(key, names)}", line)
        if key in CHOICES:
            if value not in CHOICES[key]:
                allowed = " or ".join(CHOICES[key])
                raise NetlistError(f"option '{key}' must be {allowed}, not '{value}'", line)
            setattr(self, key, value)
            return
        if isinstance(value, str):
            raise NetlistError(f"option '{key}' needs a number, not '{value}'", line)
        if key in POSITIVE and value <= 0:
            raise NetlistError(f"option '{key}' must be above zero", line)
        if key == "gmin" and value < 0:
            raise NetlistError("option 'gmin' can not be negative", line)
        if key == "maxiter":
            if value != int(value):
                raise NetlistError("option 'maxiter' must be a whole number", line)
            value = int(value)
        setattr(self, key, value)


def build_options(netlist_options, overrides=None):
    options = SimOptions()
    for key, (value, line) in netlist_options.items():
        options.set(key, value, line)
    for key, value in (overrides or {}).items():
        if value is not None:
            options.set(key, value)
    return options
