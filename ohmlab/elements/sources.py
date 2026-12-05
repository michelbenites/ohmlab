import cmath
import math

from ..units import format_eng, parse_value
from ..waveforms import WAVEFORMS
from .base import Element, node_value


def pwl_values(text, name):
    # two numbers on each line: time and value, comma or space between them
    values = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].replace(",", " ").strip()
        if not line:
            continue
        parts = line.split()
        try:
            pair = [parse_value(p) for p in parts]
        except ValueError:
            if not values:
                # first line can be a header like time,value
                continue
            raise ValueError(f"'{name}' line {number}: bad number in '{raw.strip()}'") from None
        if len(pair) != 2:
            raise ValueError(f"'{name}' line {number}: need time and value, found {len(pair)} numbers")
        values += pair
    if not values:
        raise ValueError(f"'{name}' has no time and value pairs")
    return values


def read_pwl_file(reader):
    key, token = reader.pair()
    if key != "file":
        raise reader.error(f"pwl needs (t1 v1 t2 v2 ...) or file=name, not '{key}'")
    try:
        return pwl_values(reader.load(token.text), token.text)
    except ValueError as exc:
        raise reader.error(str(exc)) from None


class Source(Element):
    unit = ""

    def __init__(self, name, nodes, line, dc=0.0, ac_mag=0.0, ac_phase=0.0, wave=None, has_dc=True):
        super().__init__(name, nodes, line)
        self.dc = dc
        self.has_dc = has_dc
        self.ac_mag = ac_mag
        self.ac_phase = ac_phase
        self.wave = wave

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(2)
        source = cls(reader.card.name, nodes, reader.card.line, has_dc=False)
        while not reader.at_end():
            if reader.next_is_word("dc"):
                reader.pos += 1
                source.dc = reader.number("dc value")
                source.has_dc = True
            elif reader.next_is_number():
                source.dc = reader.number("dc value")
                source.has_dc = True
            elif reader.next_is_word("ac"):
                reader.pos += 1
                source.ac_mag = reader.number("ac magnitude")
                if reader.next_is_number():
                    source.ac_phase = reader.number("ac phase")
            elif reader.next_is_word(*WAVEFORMS):
                if source.wave is not None:
                    raise reader.error(f"source '{source.name}' has more than one waveform")
                name = reader.word("waveform")
                args = read_pwl_file(reader) if name == "pwl" and reader.next_is_pair() else reader.group(name)
                try:
                    source.wave = WAVEFORMS[name](args)
                except ValueError as exc:
                    raise reader.error(str(exc)) from None
            else:
                raise reader.error(f"unexpected '{reader.peek().text}' in source '{source.name}'")
        return source

    def level(self, time):
        # time None means a pure dc analysis, it uses the dc value
        if time is None or self.wave is None:
            if self.has_dc or self.wave is None:
                return self.dc
            return self.wave.value(0.0)
        return self.wave.value(time)

    def value(self, ctx):
        return self.level(ctx.time) * ctx.scale

    def phasor(self):
        return cmath.rect(self.ac_mag, math.radians(self.ac_phase))

    def breakpoints(self, tstop):
        return self.wave.breakpoints(tstop) if self.wave else []

    def value_text(self):
        parts = []
        if self.has_dc or self.wave is None:
            parts.append(f"dc {format_eng(self.dc, self.unit)}")
        if self.ac_mag:
            parts.append(f"ac {format_eng(self.ac_mag, self.unit)} {self.ac_phase:g} deg")
        if self.wave is not None:
            parts.append(self.wave.name)
        return ", ".join(parts)


class VoltageSource(Source):
    kind = "v"
    branch_count = 1
    unit = "V"

    def stamp(self, system, ctx):
        system.voltage_branch(self.index[0], self.index[1], self.branch)
        system.add_rhs(self.branch, self.value(ctx))

    def stamp_ac(self, system, omega):
        system.voltage_branch(self.index[0], self.index[1], self.branch)
        system.add_rhs(self.branch, self.phasor())

    def excite(self, rhs):
        rhs[self.branch] += 1.0

    def sensitivity(self, adjoint, x):
        return self.dc, adjoint[self.branch]

    def voltage_links(self):
        return [(self.nodes[0], self.nodes[1])]


class CurrentSource(Source):
    kind = "i"
    unit = "A"

    def stamp(self, system, ctx):
        system.current(self.index[0], self.index[1], self.value(ctx))

    def stamp_ac(self, system, omega):
        system.current(self.index[0], self.index[1], self.phasor())

    def excite(self, rhs):
        # one ampere from the + node through the source to the - node
        a, b = self.index
        if a >= 0:
            rhs[a] -= 1.0
        if b >= 0:
            rhs[b] += 1.0

    def sensitivity(self, adjoint, x):
        a, b = self.index
        return self.dc, node_value(adjoint, b) - node_value(adjoint, a)

    def power(self, x):
        drop = node_value(x, self.index[0]) - node_value(x, self.index[1])
        return drop * self.level(None)

    def dc_links(self):
        return []
