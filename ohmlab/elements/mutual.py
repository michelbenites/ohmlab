import math

from .base import Element


class MutualInductance(Element):
    kind = "k"
    node_count = 0
    ref_count = 2

    def __init__(self, name, line, first, second, coupling):
        super().__init__(name, [], line)
        self.first = first
        self.second = second
        self.coupling = coupling
        self.coils = ()

    @classmethod
    def parse(cls, reader, models):
        first = reader.word("first inductor name")
        second = reader.word("second inductor name")
        coupling = reader.number("coupling factor")
        reader.finish()
        if first == second:
            raise reader.error(f"'{reader.card.name}' couples '{first}' with itself")
        if not 0 < coupling <= 1:
            raise reader.error("coupling factor must be above 0 and not more than 1")
        return cls(reader.card.name, reader.card.line, first, second, coupling)

    def bind(self, layout):
        coils = []
        for name in (self.first, self.second):
            coil = layout.find_element(name, self)
            if coil.kind != "l":
                raise layout.error(f"'{self.name}' can only couple inductors, '{name}' is not one", self)
            coils.append(coil)
        self.coils = tuple(coils)

    @property
    def mutual(self):
        first, second = self.coils
        return self.coupling * math.sqrt(first.inductance * second.inductance)

    def stamp(self, system, ctx):
        # in dc the coils are shorts, coupling does nothing
        if ctx.integrator is None:
            return
        for coil, other in (self.coils, self.coils[::-1]):
            a0, rest = other.state.companion(ctx.integrator)
            system.add(coil.branch, other.branch, -self.mutual * a0)
            system.add_rhs(coil.branch, self.mutual * rest)

    def stamp_ac(self, system, omega):
        first, second = self.coils
        system.add(first.branch, second.branch, -1j * omega * self.mutual)
        system.add(second.branch, first.branch, -1j * omega * self.mutual)

    def links(self):
        return []

    def power(self, x):
        return 0.0

    def describe(self):
        return f"{self.name} {self.first} {self.second} k={self.coupling:g}"
