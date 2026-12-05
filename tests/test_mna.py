import numpy as np

from ohmlab.mna import Context, MnaSystem
from ohmlab.options import SimOptions


def test_conductance_to_ground_skips_ground_row():
    system = MnaSystem(2)
    system.conductance(0, -1, 2.0)
    system.conductance(0, 1, 1.0)
    assert np.array_equal(system.matrix, [[3.0, -1.0], [-1.0, 1.0]])


def test_current_source_rhs():
    system = MnaSystem(2)
    system.current(0, 1, 1.5)
    assert np.array_equal(system.rhs, [-1.5, 1.5])


def test_transconductance():
    system = MnaSystem(4)
    system.transconductance(0, 1, 2, 3, 0.5)
    assert system.matrix[0, 2] == 0.5 and system.matrix[0, 3] == -0.5
    assert system.matrix[1, 2] == -0.5 and system.matrix[1, 3] == 0.5


def test_voltage_branch_and_solution():
    # 10 V source on node 0, 1k to ground
    system = MnaSystem(2)
    system.voltage_branch(0, -1, 1)
    system.add_rhs(1, 10.0)
    system.conductance(0, -1, 1e-3)
    x = np.linalg.solve(system.matrix, system.rhs)
    assert np.allclose(x, [10.0, -0.01])


def test_gmin_and_clear():
    system = MnaSystem(3, dtype=complex)
    system.node_gmin(2, 1e-9)
    assert system.matrix[1, 1] == 1e-9 and system.matrix[2, 2] == 0
    system.clear()
    assert not system.matrix.any()


def test_context_voltage():
    ctx = Context(SimOptions(), x=np.array([1.0, 2.0]))
    assert ctx.voltage(1) == 2.0
    assert ctx.voltage(-1) == 0.0
    assert ctx.scale == 1.0 and not ctx.limited
