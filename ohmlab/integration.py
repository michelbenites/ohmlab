class Integrator:
    def __init__(self, method):
        self.method = method
        self.step = 0.0
        self.last_step = 0.0
        self.use_euler = method == "euler"

    def set_step(self, step, first_order=False):
        self.step = step
        self.use_euler = self.method == "euler" or first_order

    def commit(self):
        self.last_step = self.step

    @property
    def active(self):
        return "euler" if self.use_euler else self.method

    @property
    def order(self):
        return 1 if self.use_euler else 2

    def coefficients(self, state):
        # derivative at new point = a0 * new_value + rest
        h = self.step
        if self.use_euler:
            return 1.0 / h, -state.value / h
        if self.method == "trap":
            a0 = 2.0 / h
            return a0, -a0 * state.value - state.deriv
        # gear 2 (bdf2) with a different size for the last step
        ratio = h / self.last_step
        a0 = (1 + 2 * ratio) / ((1 + ratio) * h)
        rest = (-(1 + ratio) * state.value + ratio * ratio / (1 + ratio) * state.older) / h
        return a0, rest


class StateVar:
    def __init__(self, value=0.0):
        self.value = value
        self.deriv = 0.0
        self.older = value

    def reset(self, value):
        self.value = value
        self.deriv = 0.0
        self.older = value

    def companion(self, integrator):
        return integrator.coefficients(self)

    def update(self, new_value, integrator):
        a0, rest = self.companion(integrator)
        self.deriv = a0 * new_value + rest
        self.older = self.value
        self.value = new_value
