from ..errors import ConvergenceError
from ..mna import Context, MnaSystem
from ..newton import build_matrix, newton_solve
from ..results import Result

GMIN_START = 1e-2
SOURCE_STEP_MIN = 1e-4


def gmin_stepping(circuit, ctx, x):
    gmin = GMIN_START
    while gmin > ctx.options.gmin:
        ctx.gmin_diag = gmin
        x = newton_solve(circuit, ctx, x)
        gmin /= 10
    ctx.gmin_diag = 0.0
    return newton_solve(circuit, ctx, x)


def source_stepping(circuit, ctx, x):
    scale, step = 0.0, 0.1
    while scale < 1.0:
        ctx.scale = min(1.0, scale + step)
        try:
            x = newton_solve(circuit, ctx, x)
        except ConvergenceError:
            step /= 4
            if step < SOURCE_STEP_MIN:
                raise
            continue
        scale = ctx.scale
        step *= 1.5
    return x


STRATEGY_NAMES = {
    newton_solve: "operating points",
    gmin_stepping: "gmin stepping runs",
    source_stepping: "source stepping runs",
}


def linearize(circuit, ctx, x):
    # one more stamp at the answer, so nonlinear parts keep slope for ac
    ctx.x = x
    build_matrix(circuit, MnaSystem(circuit.layout.size), ctx)
    for element in circuit.elements:
        element.accept(x, ctx)


def solve_operating_point(circuit, options, time=None, guess=None):
    ctx = Context(options, time=time)
    x0 = circuit.first_guess() if guess is None else guess
    strategies = (newton_solve, gmin_stepping, source_stepping)
    for strategy in strategies:
        ctx.gmin_diag, ctx.scale = 0.0, 1.0
        circuit.stats[STRATEGY_NAMES[strategy]] += 1
        try:
            x = strategy(circuit, ctx, x0)
            break
        except ConvergenceError as exc:
            last_error = exc
    else:
        raise ConvergenceError(f"dc operating point failed: {last_error}")
    ctx.scale = 1.0
    linearize(circuit, ctx, x)
    return x


def run_op(circuit, analysis, options):
    x = solve_operating_point(circuit, options)
    return [Result("op", circuit, [0.0], [x])]
