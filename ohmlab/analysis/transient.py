import math

import numpy as np

from ..errors import ConvergenceError, SolverError
from ..integration import Integrator
from ..mna import Context
from ..newton import newton_solve
from ..results import Result
from .op import solve_operating_point
from .stepcontrol import StepControl

MAX_STEPS = 2_000_000


def initial_solution(circuit, analysis, options, initial):
    layout = circuit.layout
    if not analysis.uic:
        return solve_operating_point(circuit, options, time=0.0)
    x = np.zeros(layout.size)
    for node, value in initial.items():
        x[layout.node_index(node)] = value
    return x


def solve_step(circuit, ctx, time, x):
    ctx.time = time
    try:
        return newton_solve(circuit, ctx, x)
    except ConvergenceError as exc:
        raise ConvergenceError(f"at time {time:.6g} s: {exc}") from None


def accept(circuit, ctx, x):
    for element in circuit.elements:
        element.accept(x, ctx)
    ctx.integrator.commit()
    circuit.stats["time steps"] += 1


def element_step_limit(circuit):
    # a transmission line can not take a step longer than its delay
    return min(e.max_step() for e in circuit.elements)


def fixed_steps(circuit, analysis, ctx, x, record):
    step = min(analysis.tstep, analysis.tmax, element_step_limit(circuit))
    count = int(math.ceil(analysis.tstop / step - 1e-9))
    t = 0.0
    for k in range(1, count + 1):
        t_new = min(k * step, analysis.tstop)
        ctx.integrator.set_step(t_new - t, first_order=k == 1)
        x = solve_step(circuit, ctx, t_new, x)
        accept(circuit, ctx, x)
        t = t_new
        record(t, x)


def adaptive_steps(circuit, analysis, ctx, x, record):
    breakpoints = [b for e in circuit.elements for b in e.breakpoints(analysis.tstop)]
    limit = min(analysis.tmax, element_step_limit(circuit))
    control = StepControl(analysis, ctx.options, breakpoints, circuit.layout.node_count, limit)
    control.remember(0.0, x)
    t, step_wanted, first_order, count = 0.0, control.first_step, True, 0
    while t < analysis.tstop - control.min_step:
        step, on_breakpoint = control.clip(t, step_wanted)
        ctx.integrator.set_step(step, first_order)
        try:
            x_new = solve_step(circuit, ctx, t + step, x)
        except ConvergenceError:
            circuit.stats["rejected time steps"] += 1
            step_wanted = step / 8
            if step_wanted < control.min_step:
                raise
            continue
        order = ctx.integrator.order
        event = any(e.changed_state() for e in circuit.elements)
        if event and step > control.first_step:
            # a switch flips in this step: go back and find the moment closer
            circuit.stats["rejected time steps"] += 1
            step_wanted = step / 4
            continue
        ratio = 0.0 if event else control.error_ratio(t + step, x_new, ctx.integrator.active)
        if ratio > 1:
            circuit.stats["rejected time steps"] += 1
            step_wanted = control.new_step(step, ratio, order)
            if step_wanted < control.min_step:
                raise ConvergenceError(f"at time {t:.6g} s: time step is too small")
            continue
        t, x = t + step, x_new
        accept(circuit, ctx, x)
        record(t, x)
        control.remember(t, x)
        step_wanted = control.new_step(step, ratio, order)
        first_order = on_breakpoint or event
        if first_order:
            # slope can jump here, so old points are no good to predict
            control.forget()
            control.remember(t, x)
            step_wanted = min(step_wanted, control.first_step)
        count += 1
        if count > MAX_STEPS:
            raise SolverError("transient needs too many time steps, try a bigger reltol")


def run_tran(circuit, analysis, options, initial):
    x = initial_solution(circuit, analysis, options, initial)
    for element in circuit.elements:
        element.start_transient(x, analysis.uic)
    ctx = Context(options, time=0.0, integrator=Integrator(options.method))
    times, solutions = [0.0], [x]

    def record(t, x_new):
        times.append(t)
        solutions.append(x_new)

    if options.step == "fixed":
        fixed_steps(circuit, analysis, ctx, x, record)
    else:
        adaptive_steps(circuit, analysis, ctx, x, record)
    times = np.array(times)
    keep = times >= analysis.tstart - 1e-15
    return Result("tran", circuit, times[keep], np.array(solutions)[keep])
