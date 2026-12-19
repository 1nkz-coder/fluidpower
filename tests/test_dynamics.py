"""Actuator dynamics, linear model, nonlinear simulation and water hammer."""

import math

import numpy as np
import pytest

from fluidpower import dynamics, waterhammer
from fluidpower.units import L_min, bar, mm


def test_cylinder_stiffness_minimum_position():
    A1 = math.pi / 4 * (63 * mm) ** 2
    A2 = A1 - math.pi / 4 * (36 * mm) ** 2
    cs = dynamics.CylinderStiffness(A1, A2, 0.8, 1.6e9, V01=0.2e-3, V02=0.3e-3)
    xs = np.linspace(0, 0.8, 20001)
    k = [cs.stiffness(x) for x in xs]
    x_num = xs[int(np.argmin(k))]
    assert cs.position_of_minimum() == pytest.approx(x_num, abs=1e-4)
    # for a symmetric cylinder with equal dead volumes the minimum is mid-stroke
    sym = dynamics.CylinderStiffness(A2, A2, 0.8, 1.6e9, V01=1e-4, V02=1e-4)
    assert sym.position_of_minimum() == pytest.approx(0.4)


def test_symmetric_natural_frequency_matches_merritt():
    A, S, beta, M = 2e-3, 0.5, 1.4e9, 400.0
    cs = dynamics.CylinderStiffness(A, A, S, beta)
    Vt = A * S
    assert cs.natural_frequency(S / 2, M) == pytest.approx(
        dynamics.symmetric_cylinder_natural_frequency(A, Vt, beta, M)
    )


def test_motor_natural_frequency_formula():
    w = dynamics.motor_natural_frequency(2 * math.pi * 1e-5, 1e-4, 1.5e9, 0.05)
    assert w == pytest.approx(math.sqrt(4 * 1.5e9 * 1e-10 / (1e-4 * 0.05)))


def _model(**kw):
    base = dict(Kq=1.2, Kc=2e-11, A=1.5e-3, Vt=4e-4, beta=1.4e9, M=250.0, Bp=2000.0,
                K=0.0, Ctp=1e-12)
    base.update(kw)
    return dynamics.ValveActuatorLinear(**base)


def test_linear_model_denominator_matches_merritt_closed_form():
    m = _model(K=5e5)
    A, Vt, b, M, Bp, K, Kce = m.A, m.Vt, m.beta, m.M, m.Bp, m.K, m.Kce
    merritt = np.array([
        Vt * M / (4 * b * A**2),
        Kce * M / A**2 + Bp * Vt / (4 * b * A**2),
        1 + Bp * Kce / A**2 + K * Vt / (4 * b * A**2),
        K * Kce / A**2,
    ])
    assert np.allclose(m.denominator(), merritt, rtol=1e-12)


def test_transfer_function_matches_state_space():
    m = _model(K=2e5)
    Am, Bm, _, _ = m.state_space()
    w = np.logspace(0, 4, 50)
    num, den = m.tf_position()
    numF, denF = m.tf_load()
    for wi in w:
        s = 1j * wi
        X = np.linalg.solve(s * np.eye(3) - Am, Bm)
        assert X[0, 0] == pytest.approx(np.polyval(num, s) / np.polyval(den, s), rel=1e-9)
        assert X[0, 1] == pytest.approx(np.polyval(numF, s) / np.polyval(denF, s), rel=1e-9)


def test_hydraulic_resonance_appears_at_omega_h():
    m = _model(Bp=0.0, Kc=1e-13, Ctp=0.0)
    wh = m.natural_frequency
    w = np.linspace(0.5 * wh, 1.5 * wh, 20001)
    mag = np.abs(m.frequency_response(w) * 1j * w)  # velocity response peaks at wh
    assert w[int(np.argmax(mag))] == pytest.approx(wh, rel=1e-3)
    assert m.damping_ratio == pytest.approx(1e-13 / m.A * math.sqrt(m.beta * m.M / m.Vt))


def test_nonlinear_simulation_reaches_analytical_steady_velocity():
    A1 = math.pi / 4 * (50 * mm) ** 2
    A2 = A1 - math.pi / 4 * (28 * mm) ** 2
    ps, w, xv, rho = 150 * bar, 4 * mm, 0.3 * mm, 870.0
    res = dynamics.simulate_valve_cylinder(
        A1=A1, A2=A2, stroke=1.0, mass=50.0, ps=ps, w=w, rho=rho, beta=1.5e9,
        spool=lambda t: xv, t_end=0.4, x0=0.05, B=0.0,
    )
    v_ss = dynamics.steady_extend_velocity(A1, A2, ps, w, xv, rho)
    assert res.v[-1] == pytest.approx(v_ss, rel=2e-3)
    # force balance at steady state
    assert A1 * res.p1[-1] - A2 * res.p2[-1] == pytest.approx(0.0, abs=50.0)


def test_nonlinear_oscillation_frequency_matches_stiffness():
    # small spool step on a light-damped system: ringing at sqrt(k/m)
    A = 1.2e-3
    stroke, beta, M = 0.6, 1.5e9, 800.0
    V0 = 1e-4
    res = dynamics.simulate_valve_cylinder(
        A1=A, A2=A, stroke=stroke, mass=M, ps=100 * bar, w=2 * mm, rho=870.0, beta=beta,
        spool=lambda t: 0.02 * mm if t < 0.002 else 0.0, t_end=0.25, x0=0.3,
        V01=V0, V02=V0, n_out=25001, max_step=1e-5,
    )
    cs = dynamics.CylinderStiffness(A, A, stroke, beta, V0, V0)
    wn = cs.natural_frequency(res.x[-1], M)
    sel = res.t > 0.01
    v = res.v[sel] - res.v[sel].mean()
    crossings = np.where(np.diff(np.sign(v)) != 0)[0]
    period = 2 * np.mean(np.diff(res.t[sel][crossings]))
    assert 2 * math.pi / period == pytest.approx(wn, rel=0.02)


# --- water hammer -------------------------------------------------------------------


def test_wave_speed_limits():
    K, rho = 2.2e9, 1000.0
    assert waterhammer.wave_speed(K, rho) == pytest.approx(math.sqrt(2.2e6))
    a = waterhammer.wave_speed(K, rho, 0.1, 0.005, 200e9)
    assert a == pytest.approx(math.sqrt(2.2e6 / (1 + 2.2e9 * 0.1 / (200e9 * 0.005))))
    assert a < math.sqrt(2.2e6)


def test_moc_instantaneous_closure_gives_joukowsky_and_period():
    L, D, a, rho = 100.0, 0.05, 1200.0, 870.0
    Q0 = 60 * L_min
    v0 = Q0 / (math.pi * D**2 / 4)
    res = waterhammer.moc_reservoir_pipe_valve(
        length=L, diameter=D, a=a, rho=rho, p_reservoir=50 * bar, Q0=Q0, t_end=0.8,
        tau=lambda t: 0.0, friction_factor=0.0, p_out=0.0, n_reaches=40,
    )
    dp = res.p_valve.max() - 50 * bar
    assert dp == pytest.approx(waterhammer.joukowsky(rho, a, v0), rel=1e-9)
    # pressure at the valve alternates every 2L/a: high for 0..2L/a, low for 2L/a..4L/a
    T = 4 * L / a
    t_hi = res.t[(res.t > 0.05 * T) & (res.t < 0.45 * T)]
    assert np.allclose(res.p_valve[np.isin(res.t, t_hi)], 50 * bar + dp)
    lo = res.p_valve[(res.t > 0.55 * T) & (res.t < 0.95 * T)]
    assert np.allclose(lo, 50 * bar - dp)


def test_moc_steady_state_holds_with_friction():
    res = waterhammer.moc_reservoir_pipe_valve(
        length=50.0, diameter=0.02, a=1300.0, rho=870.0, p_reservoir=100 * bar, Q0=20 * L_min,
        t_end=0.2, tau=lambda t: 1.0, friction_factor=0.03, n_reaches=20,
    )
    assert np.allclose(res.Q_valve, 20 * L_min, rtol=1e-9)
    assert np.allclose(res.p_valve, res.p_valve[0], rtol=1e-9)


def test_slow_closure_smaller_than_joukowsky():
    rho, a, L, dv = 870.0, 1200.0, 100.0, 3.0
    tc = waterhammer.critical_time(L, a)
    assert waterhammer.surge_pressure(rho, a, L, dv, tc / 2) == pytest.approx(rho * a * dv)
    slow = waterhammer.surge_pressure(rho, a, L, dv, 5 * tc)
    assert slow == pytest.approx(rho * a * dv / 5)
    # MOC with a slow linear closure stays well below Joukowsky
    D = 0.05
    Q0 = dv * math.pi * D**2 / 4
    res = waterhammer.moc_reservoir_pipe_valve(
        length=L, diameter=D, a=a, rho=rho, p_reservoir=50 * bar, Q0=Q0, t_end=3.0,
        tau=lambda t: max(1 - t / (5 * tc), 0.0), n_reaches=40,
    )
    rise = res.p_valve.max() - 50 * bar
    assert rise < 0.5 * rho * a * dv
