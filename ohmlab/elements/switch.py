from ..models import default_model
from .base import Element, node_value, read_model


class Switch(Element):
    kind = "s"
    node_count = 4
    nonlinear = True
    model_kind = "sw"

    def __init__(self, name, nodes, line, model, closed=False):
        super().__init__(name, nodes, line)
        self.model = model
        self.closed = closed
        self.trial = closed
        key, band = ("vt", "vh") if model.kind == "sw" else ("it", "ih")
        self.threshold = model[key]
        self.band = model[band]

    @classmethod
    def read_rest(cls, reader, models):
        model = default_model(cls.model_kind)
        if not reader.at_end() and not reader.next_is_word("on", "off"):
            model = read_model(reader, models, (cls.model_kind,), "switch")
        closed = False
        if not reader.at_end():
            closed = reader.word("on or off") == "on"
        reader.finish()
        return model, closed

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(4)
        model, closed = cls.read_rest(reader, models)
        return cls(reader.card.name, nodes, reader.card.line, model, closed)

    def control(self, x):
        return node_value(x, self.index[2]) - node_value(x, self.index[3])

    def decide(self, control):
        # inside the hysteresis band the switch keeps its last state
        if control > self.threshold + self.band:
            return True
        if control < self.threshold - self.band:
            return False
        return self.closed

    def conductance(self, closed):
        return 1.0 / (self.model["ron"] if closed else self.model["roff"])

    def stamp(self, system, ctx):
        wanted = self.decide(self.control(ctx.x))
        # after many iterations stop to flip, so newton can finish
        if wanted != self.trial and ctx.iteration < ctx.options.maxiter // 2:
            self.trial = wanted
            ctx.limited = True
        system.conductance(self.index[0], self.index[1], self.conductance(self.trial))

    def stamp_ac(self, system, omega):
        system.conductance(self.index[0], self.index[1], self.conductance(self.closed))

    def accept(self, x, ctx):
        self.closed = self.trial

    def changed_state(self):
        return self.trial != self.closed

    def power(self, x):
        drop = node_value(x, self.index[0]) - node_value(x, self.index[1])
        return drop * drop * self.conductance(self.closed)

    def value_text(self):
        return f"model {self.model.name}, {'on' if self.closed else 'off'}"


class CurrentSwitch(Switch):
    kind = "w"
    node_count = 2
    ref_count = 1
    model_kind = "csw"

    def __init__(self, name, nodes, line, model, sense, closed=False):
        super().__init__(name, nodes, line, model, closed)
        self.sense = sense
        self.sense_branch = -1

    @classmethod
    def parse(cls, reader, models):
        nodes = reader.nodes(2)
        sense = reader.word("name of the sense element")
        model, closed = cls.read_rest(reader, models)
        return cls(reader.card.name, nodes, reader.card.line, model, sense, closed)

    def bind(self, layout):
        super().bind(layout)
        self.sense_branch = layout.branch_of(self.sense, self)

    def control(self, x):
        return x[self.sense_branch]

    def value_text(self):
        return f"{super().value_text()}, sense i({self.sense})"
