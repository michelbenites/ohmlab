import pytest

from ohmlab.integration import Integrator, StateVar


def test_euler_coefficients():
    integrator = Integrator("euler")
    integrator.set_step(0.5)
    state = StateVar(2.0)
    assert integrator.coefficients(state) == (2.0, -4.0)
    assert integrator.order == 1 and integrator.active == "euler"


def test_trap_uses_old_derivative():
    integrator = Integrator("trap")
    integrator.set_step(0.5)
    state = StateVar(1.0)
    state.deriv = 3.0
    assert integrator.coefficients(state) == (4.0, -7.0)
    assert integrator.order == 2


def test_first_order_step():
    integrator = Integrator("gear")
    integrator.set_step(1.0, first_order=True)
    assert integrator.active == "euler"
    integrator.set_step(1.0)
    assert integrator.active == "gear"


def test_gear_with_equal_steps_is_bdf2():
    integrator = Integrator("gear")
    integrator.set_step(1.0)
    integrator.commit()
    state = StateVar(0.0)
    state.value, state.older = 1.0, 0.0
    a0, rest = integrator.coefficients(state)
    # bdf2: x' = (3 x_new - 4 x + x_old) / (2 h)
    assert a0 == pytest.approx(1.5)
    assert rest == pytest.approx(-2.0)


def test_update_integrates_a_ramp_exactly():
    # x' = 1 from x = 0 gives x = t with every method
    for method in ("euler", "trap", "gear"):
        integrator = Integrator(method)
        state = StateVar(0.0)
        time = 0.0
        for k, step in enumerate((0.1, 0.1, 0.2, 0.05)):
            integrator.set_step(step, first_order=k == 0)
            a0, rest = state.companion(integrator)
            new_value = (1.0 - rest) / a0
            state.update(new_value, integrator)
            integrator.commit()
            time += step
            assert state.value == pytest.approx(time)
            assert state.deriv == pytest.approx(1.0)


def test_reset():
    state = StateVar(1.0)
    state.deriv = 5.0
    state.reset(2.0)
    assert (state.value, state.deriv, state.older) == (2.0, 0.0, 2.0)
