from dataclasses import dataclass

import numpy as np


class MnaSystem:
    def __init__(self, size, dtype=float):
        self.size = size
        self.matrix = np.zeros((size, size), dtype=dtype)
        self.rhs = np.zeros(size, dtype=dtype)

    def clear(self):
        self.matrix.fill(0)
        self.rhs.fill(0)

    def add(self, row, col, value):
        # index -1 is ground, it has no row
        if row >= 0 and col >= 0:
            self.matrix[row, col] += value

    def add_rhs(self, row, value):
        if row >= 0:
            self.rhs[row] += value

    def conductance(self, a, b, g):
        self.add(a, a, g)
        self.add(b, b, g)
        self.add(a, b, -g)
        self.add(b, a, -g)

    def current(self, a, b, value):
        # current flows from node a to node b inside the element
        self.add_rhs(a, -value)
        self.add_rhs(b, value)

    def transconductance(self, a, b, c, d, gm):
        # current gm * (v_c - v_d) flows from a to b inside the element
        self.add(a, c, gm)
        self.add(a, d, -gm)
        self.add(b, c, -gm)
        self.add(b, d, gm)

    def voltage_branch(self, a, b, k):
        # branch current k leaves node a, enters node b; row k gets v_a - v_b
        self.add(a, k, 1.0)
        self.add(b, k, -1.0)
        self.add(k, a, 1.0)
        self.add(k, b, -1.0)

    def node_gmin(self, node_count, g):
        for i in range(node_count):
            self.matrix[i, i] += g


@dataclass
class Context:
    options: object
    time: float = None
    integrator: object = None
    scale: float = 1.0
    gmin_diag: float = 0.0
    x: np.ndarray = None
    iteration: int = 0
    limited: bool = False

    def voltage(self, index):
        return self.x[index] if index >= 0 else 0.0
