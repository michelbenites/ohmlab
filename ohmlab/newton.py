import numpy as np

from .errors import ConvergenceError
from .linsolve import solve
from .mna import MnaSystem


def tolerance_vector(layout, options):
    tol = np.full(layout.size, options.abstol)
    tol[:layout.node_count] = options.vntol
    return tol


def build_matrix(circuit, system, ctx):
    system.clear()
    for element in circuit.elements:
        element.stamp(system, ctx)
    if ctx.gmin_diag:
        system.node_gmin(circuit.layout.node_count, ctx.gmin_diag)


def worst_unknown(layout, x_new, x_old, tol):
    ratio = np.abs(x_new - x_old) / tol
    index = int(np.argmax(ratio))
    return layout.unknown_names[index], float(abs(x_new[index] - x_old[index]))


def newton_solve(circuit, ctx, x0):
    layout = circuit.layout
    options = ctx.options
    system = MnaSystem(layout.size)
    tol = tolerance_vector(layout, options)
    linear = not circuit.nonlinear
    x = np.array(x0, dtype=float)
    x_new = x
    for iteration in range(1, options.maxiter + 1):
        ctx.x = x
        ctx.iteration = iteration
        ctx.limited = False
        build_matrix(circuit, system, ctx)
        x_new = solve(system.matrix, system.rhs, layout.unknown_names)
        circuit.stats["newton iterations"] += 1
        if linear:
            return x_new
        limit = options.reltol * np.maximum(np.abs(x_new), np.abs(x)) + tol
        if not ctx.limited and np.all(np.abs(x_new - x) <= limit):
            return x_new
        x = x_new
    name, change = worst_unknown(layout, x_new, ctx.x, tol)
    raise ConvergenceError(
        f"newton did not converge in {options.maxiter} iterations, "
        f"{name} still changes by {change:.3g}"
    )
