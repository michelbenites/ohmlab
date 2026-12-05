from .base import Element, node_value


class Vcvs(Element):
    kind = "e"
    node_count = 4
    branch_count = 1

    def __init__(self, name, nodes, line, gain):
        super().__init__(name, nodes, line)
        self.gain = gain

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(4)
        gain = reader.number("voltage gain")
        reader.finish()
        return cls(reader.card.name, nodes, reader.card.line, gain)

    def stamp(self, system, ctx):
        a, b, c, d = self.index
        k = self.branch
        system.voltage_branch(a, b, k)
        system.add(k, c, -self.gain)
        system.add(k, d, self.gain)

    def voltage_links(self):
        return [(self.nodes[0], self.nodes[1])]

    def sensitivity(self, adjoint, x):
        control = node_value(x, self.index[2]) - node_value(x, self.index[3])
        return self.gain, adjoint[self.branch] * control

    def value_text(self):
        return f"gain {self.gain:g}"


class Vccs(Element):
    kind = "g"
    node_count = 4

    def __init__(self, name, nodes, line, transconductance):
        super().__init__(name, nodes, line)
        self.transconductance = transconductance

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(4)
        gm = reader.number("transconductance")
        reader.finish()
        return cls(reader.card.name, nodes, reader.card.line, gm)

    def stamp(self, system, ctx):
        a, b, c, d = self.index
        system.transconductance(a, b, c, d, self.transconductance)

    def dc_links(self):
        return []

    def control(self, x):
        return node_value(x, self.index[2]) - node_value(x, self.index[3])

    def current(self, x):
        return self.transconductance * self.control(x)

    def sensitivity(self, adjoint, x):
        drop = node_value(adjoint, self.index[0]) - node_value(adjoint, self.index[1])
        return self.transconductance, -drop * self.control(x)

    def value_text(self):
        return f"gm {self.transconductance:g} S"


class CurrentControlled(Element):
    ref_count = 1

    def __init__(self, name, nodes, line, sense, gain):
        super().__init__(name, nodes, line)
        self.sense = sense
        self.gain = gain
        self.sense_branch = -1

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(2)
        sense = reader.word("name of the sense element")
        gain = reader.number("gain")
        reader.finish()
        return cls(reader.card.name, nodes, reader.card.line, sense, gain)

    def bind(self, layout):
        super().bind(layout)
        self.sense_branch = layout.branch_of(self.sense, self)

    def value_text(self):
        return f"{self.gain:g} x i({self.sense})"


class Cccs(CurrentControlled):
    kind = "f"

    def stamp(self, system, ctx):
        a, b = self.index
        system.add(a, self.sense_branch, self.gain)
        system.add(b, self.sense_branch, -self.gain)

    def dc_links(self):
        return []

    def current(self, x):
        return self.gain * x[self.sense_branch]


class Ccvs(CurrentControlled):
    kind = "h"
    branch_count = 1

    def stamp(self, system, ctx):
        a, b = self.index
        system.voltage_branch(a, b, self.branch)
        system.add(self.branch, self.sense_branch, -self.gain)

    def voltage_links(self):
        return [(self.nodes[0], self.nodes[1])]
