from .base import Element
from .behavioral import Behavioral
from .bjt import Bjt
from .controlled import Cccs, Ccvs, Vccs, Vcvs
from .diode import Diode
from .jfet import Jfet
from .mosfet import Mosfet
from .mutual import MutualInductance
from .opamp import OpAmp
from .passive import Capacitor, Inductor, Resistor
from .sources import CurrentSource, VoltageSource
from .switch import CurrentSwitch, Switch
from .tline import TransmissionLine

ELEMENT_TYPES = {
    cls.kind: cls
    for cls in (
        Resistor, Capacitor, Inductor, MutualInductance, VoltageSource, CurrentSource,
        Vcvs, Vccs, Cccs, Ccvs, Behavioral, Diode, Bjt, Mosfet, Jfet, Switch,
        CurrentSwitch, OpAmp, TransmissionLine,
    )
}

__all__ = ["ELEMENT_TYPES", "Element"]
