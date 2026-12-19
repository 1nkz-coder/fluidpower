"""Pumps, motors, cylinders and valves, with Esposito worked examples (Ch. 5-9)."""

import math

import pytest

from fluidpower import cylinders, pumps, valves
from fluidpower.units import (
    L_min,
    L_s,
    bar,
    cc,
    ft,
    ft_s,
    gpm,
    hp,
    in_s,
    inch,
    inch2,
    inch3,
    kW,
    lbf,
    lbf_in,
    lbm,
    mm,
    psi,
    rpm,
)

# --- pump displacement and efficiency (Esposito Ch. 5) ------------------------


def test_esposito_5_1_gear_pump_volumetric_efficiency():
    V = pumps.gear_pump_displacement(3 * inch, 2 * inch, 1 * inch)
    Qt = pumps.theoretical_flow(V, 1800 * rpm)
    assert 28 * gpm / Qt == pytest.approx(0.915, abs=0.001)


def test_esposito_5_2_gear_pump_actual_flow():
    V = pumps.gear_pump_displacement(75 * mm, 50 * mm, 25 * mm)
    Q = pumps.Pump(V, volumetric_efficiency=0.90).flow(1000 * rpm)
    # book: 0.0553 m^3/min after rounding V to 0.0000614 m^3; unrounded 55.2 L/min
    assert Q / L_min == pytest.approx(55.3, abs=0.1)


def test_esposito_5_3_and_5_4_vane_pump():
    e = pumps.vane_pump_eccentricity(5 * inch3, 3 * inch, 2 * inch, 2 * inch)
    assert e / inch == pytest.approx(0.318, abs=0.001)
    V = pumps.vane_pump_displacement(75 * mm, 50 * mm, 8 * mm, 50 * mm)
    assert V / 1e-3 == pytest.approx(0.0785, abs=0.0001)


def test_esposito_5_5_power_saved_by_pressure_compensation():
    fixed = pumps.hydraulic_power(1200 * psi, 20 * gpm)
    compensated = pumps.hydraulic_power(1200 * psi, 0.7 * gpm)
    assert (fixed - compensated) / hp == pytest.approx(13.5, abs=0.05)


def test_esposito_5_6_axial_piston_angle():
    V = pumps.displacement_for_flow(16 * gpm, 3000 * rpm, 0.95)
    theta = pumps.axial_piston_angle(V, 9, 0.5 * inch, 5 * inch)
    assert math.tan(theta) == pytest.approx(0.147, abs=0.001)
    assert math.degrees(theta) == pytest.approx(8.36, abs=0.02)


def test_esposito_5_7_axial_piston_flow():
    V = pumps.axial_piston_displacement(9, 15 * mm, 125 * mm, math.radians(10))
    Q = pumps.Pump(V, 0.94).flow(1000 * rpm)
    assert Q / L_s == pytest.approx(0.55, abs=0.005)


def test_esposito_5_8_overall_efficiency():
    # Vd 5 in^3, 20 gpm, 1000 rpm, 1000 psi, 900 lb in -> eta_o 81.6 %, Tt 793 lb in
    # (book rounds Qt to 21.6 gpm; unrounded eta_o is 81.7 %, Tt 795.8 lb in)
    e = pumps.pump_efficiencies(5 * inch3, 1000 * rpm, 1000 * psi, 20 * gpm, 900 * lbf_in)
    assert e.overall == pytest.approx(0.816, abs=0.002)
    assert pumps.theoretical_torque(5 * inch3, 1000 * psi) / lbf_in == pytest.approx(793, rel=0.004)


def test_overall_efficiency_equals_power_ratio():
    # Esposito 5-9 data: 100 cm^3, 0.0015 m^3/s, 1000 rpm, 70 bar, 120 N m
    e = pumps.pump_efficiencies(100 * cc, 1000 * rpm, 70 * bar, 0.0015, 120.0)
    assert e.volumetric == pytest.approx(0.90)
    assert e.overall == pytest.approx(70e5 * 0.0015 / (120 * 1000 * rpm))
    assert pumps.theoretical_torque(100 * cc, 70 * bar) == pytest.approx(111.4, abs=0.05)


# --- motors (Esposito Ch. 7) ---------------------------------------------------


def test_esposito_7_1_limited_rotation_motor():
    V = math.pi * ((1.5 * inch) ** 2 - (0.5 * inch) ** 2) * 1 * inch
    p = 1000 * lbf_in * 2 * math.pi / V
    assert p / psi == pytest.approx(1000.0, rel=1e-6)


def test_esposito_7_2_motor_speed_torque_power():
    w = pumps.speed_from_flow(5 * inch3, 10 * gpm)
    T = pumps.theoretical_torque(5 * inch3, 1000 * psi)
    assert w / rpm == pytest.approx(462, abs=0.5)
    assert T / lbf_in == pytest.approx(795.8, abs=0.1)
    assert T * w / hp == pytest.approx(5.83, abs=0.01)


def test_esposito_7_3_motor_efficiencies():
    e = pumps.motor_efficiencies(10 * inch3, 2000 * rpm, 1000 * psi, 95 * gpm, 1500 * lbf_in)
    assert e.volumetric == pytest.approx(0.911, abs=0.001)
    assert e.mechanical == pytest.approx(0.9425, abs=0.0005)
    assert e.overall == pytest.approx(0.858, abs=0.002)
    assert 1500 * lbf_in * 2000 * rpm / hp == pytest.approx(47.6, abs=0.05)


def test_esposito_7_4_and_7_7_hydrostatic_transmission():
    # US: pump 5 in^3, 500 rpm, eta_v .82, eta_m .88; motor 400 rpm, .92/.90; 1000 psi
    pump = pumps.Pump(5 * inch3, 0.82, 0.88)
    Vm = pumps.displacement_for_flow(pump.flow(500 * rpm), 400 * rpm, 1 / 0.92)
    assert Vm / inch3 == pytest.approx(4.71, abs=0.01)
    motor = pumps.Motor(Vm, 0.92, 0.90)
    res = pumps.hydrostatic_transmission(pump, motor, 500 * rpm, 1000 * psi)
    assert res.motor_speed / rpm == pytest.approx(400.0, rel=1e-9)
    assert res.motor_torque / lbf_in == pytest.approx(674, rel=0.003)
    # SI version: 82 cm^3, 70 bar -> 77.3 cm^3, 77.5 N m
    pump = pumps.Pump(82 * cc, 0.82, 0.88)
    Vm = pumps.displacement_for_flow(pump.flow(500 * rpm), 400 * rpm, 1 / 0.92)
    assert Vm / cc == pytest.approx(77.3, abs=0.05)
    assert pumps.Motor(Vm, 0.92, 0.90).torque(70 * bar) == pytest.approx(77.5, abs=0.1)


def test_esposito_7_5_and_7_6_si_motor():
    w = pumps.speed_from_flow(0.082e-3, 0.0006)
    T = pumps.theoretical_torque(0.082e-3, 70 * bar)
    assert w / rpm == pytest.approx(439, abs=0.5)
    assert T == pytest.approx(91.4, abs=0.05)
    assert T * w / kW == pytest.approx(4.2, abs=0.05)
    e = pumps.motor_efficiencies(164 * cc, 2000 * rpm, 70 * bar, 0.006, 170.0)
    assert e.volumetric == pytest.approx(0.911, abs=0.002)
    assert e.mechanical == pytest.approx(0.930, abs=0.001)
    assert e.overall == pytest.approx(0.848, abs=0.002)
    assert 170 * 2000 * rpm / kW == pytest.approx(35.6, abs=0.05)


# --- Wilson loss model ---------------------------------------------------------


def test_wilson_model_efficiencies_and_best_point():
    m = pumps.WilsonLossModel(50 * cc, Cs=2e-9, Cv=1.5e5, Cf=0.02)
    mu, dp = 0.03, 200 * bar
    e = m.pump_efficiencies(1500 * rpm, dp, mu)
    w = 1500 * rpm
    assert e.volumetric == pytest.approx(1 - 2e-9 * dp / (mu * w))
    w_star = m.pump_best_efficiency_point(dp, mu)
    eta = lambda w: m.pump_efficiencies(w, dp, mu).overall
    assert eta(w_star) >= eta(w_star * 1.01)
    assert eta(w_star) >= eta(w_star * 0.99)
    # motor and pump losses are mirror images
    em = m.motor_efficiencies(w, dp, mu)
    assert em.volumetric == pytest.approx(1 / (1 + 2e-9 * dp / (mu * w)))


def test_wilson_fit_recovers_coefficients():
    true = pumps.WilsonLossModel(28 * cc, Cs=3e-9, Cv=2e5, Cf=0.03, Tc=1.5)
    pts = []
    for n in (600, 1200, 1800, 2400):
        for p in (50, 150, 250):
            w, dp, mu = n * rpm, p * bar, 0.025
            pts.append((w, dp, mu, true.pump_flow(w, dp, mu), true.pump_torque(w, dp, mu)))
    fit = pumps.WilsonLossModel.fit(28 * cc, pts)
    assert fit.Cs == pytest.approx(3e-9, rel=1e-6)
    assert fit.Cv == pytest.approx(2e5, rel=1e-6)
    assert fit.Cf == pytest.approx(0.03, rel=1e-6)
    assert fit.Tc == pytest.approx(1.5, rel=1e-6)


# --- cylinders (Esposito Ch. 6 and 9) -------------------------------------------


def test_esposito_6_1_cylinder_extend_retract():
    c = cylinders.Cylinder(2 * inch, 1 * inch)
    F = 1000 * lbf
    Q = 20 * gpm
    assert c.extend_pressure(F) / psi == pytest.approx(318.0, abs=0.5)
    assert c.extend_speed(Q) / ft_s == pytest.approx(2.05, abs=0.01)
    assert F * c.extend_speed(Q) / hp == pytest.approx(3.72, abs=0.01)
    assert c.retract_pressure(F) / psi == pytest.approx(425.0, abs=1.0)
    assert c.retract_speed(Q) / ft_s == pytest.approx(2.73, abs=0.01)
    assert F * c.retract_speed(Q) / hp == pytest.approx(4.96, abs=0.01)


def test_esposito_6_2_to_6_4_loads():
    m = 6000 * lbm
    g = 32.2 * ft
    F1 = cylinders.load_force(m, friction_coefficient=0.14, g=g)
    assert F1 / lbf == pytest.approx(840, rel=1e-3)
    F2 = cylinders.load_force(m, incline=math.radians(30), g=g)
    assert F2 / lbf == pytest.approx(3000, rel=1e-3)
    F = cylinders.load_force(m, acceleration=8 * ft_s / 0.5, incline=math.pi / 2, g=g)
    assert F / lbf == pytest.approx(8981, rel=1e-3)


def test_esposito_6_5_lever_classes():
    L = 10 * inch
    F = 1000 * lbf
    assert cylinders.lever_cylinder_force(F, L, L) / lbf == pytest.approx(1000)
    assert cylinders.lever_cylinder_force(F, L, 2 * L) / lbf == pytest.approx(500)
    assert cylinders.lever_cylinder_force(F, 2 * L, L) / lbf == pytest.approx(2000)


def test_esposito_6_6_cushion_pressure():
    c = cylinders.Cylinder(3 * inch, 1 * inch)
    v = c.extend_speed(18.2 * gpm)
    p = cylinders.cushion_pressure(1500 * lbm, v, 0.75 * inch, c.cap_area,
                                   math.pi / 4 * inch2, 750 * psi,
                                   friction_force=0.12 * 1500 * lbf)
    assert p / psi == pytest.approx(856, abs=1.0)


def test_esposito_9_1_regenerative_circuit():
    Ap, Ar = 25 * inch2, 7 * inch2
    c = cylinders.Cylinder(math.sqrt(4 * Ap / math.pi), math.sqrt(4 * Ar / math.pi))
    Q, p = 20 * gpm, 1000 * psi
    assert c.regen_extend_speed(Q) / in_s == pytest.approx(11.0, abs=0.05)
    assert c.regen_extend_force(p) / lbf == pytest.approx(7000, rel=1e-9)
    assert c.retract_speed(Q) / in_s == pytest.approx(4.28, abs=0.01)
    assert c.retract_force(p) / lbf == pytest.approx(18000, rel=1e-9)


def test_esposito_9_2_punching_circuit_settings():
    c = cylinders.Cylinder(1.5 * inch, 0.5 * inch)
    p_back = c.extend_pressure(0.0, p_rod=50 * psi)
    assert 1.5 * (p_back + 100 * psi) / psi == pytest.approx(217, abs=0.5)
    p_punch = c.extend_pressure(2000 * lbf)
    assert 1.5 * p_punch / psi == pytest.approx(1698, abs=0.5)


def test_esposito_8_6_valve_cv_for_cylinder_speed():
    from fluidpower.orifices import cv_from_flow

    A1, Ar = 3.14 * inch2, 0.79 * inch2
    A2 = A1 - Ar
    p_rod = (500 * psi * A1 - 1000 * lbf) / A2
    Q = A2 * 10 * in_s
    assert cv_from_flow(Q, p_rod, 0.9) == pytest.approx(0.37, abs=0.005)


def test_intensifier_esposito_11_1():
    p, Q = cylinders.intensifier(500 * psi, 20 * gpm, 5.0)
    assert p / psi == pytest.approx(2500)
    assert Q / gpm == pytest.approx(4.0)


def test_cylinder_flow_continuity():
    c = cylinders.Cylinder(80 * mm, 45 * mm, stroke=0.5)
    Q = 40 * L_min
    assert c.extend_return_flow(Q) == pytest.approx(c.extend_speed(Q) * c.annulus_area)
    assert c.retract_return_flow(Q) == pytest.approx(c.retract_speed(Q) * c.cap_area)
    assert c.stroke_time(Q) == pytest.approx(0.5 / c.extend_speed(Q))
    # regeneration: speed is flow over rod area, force is p times rod area
    assert c.regen_extend_speed(Q) * c.rod_area == pytest.approx(Q)
    assert cylinders.bore_for_force(c.extend_force(100 * bar), 100 * bar) == pytest.approx(80 * mm)


# --- buckling --------------------------------------------------------------------


def test_euler_buckling_and_johnson_transition():
    d, L, E, Sy = 40 * mm, 1.5, 205e9, 500e6
    r = cylinders.rod_buckling(d, L, E)
    I = math.pi * d**4 / 64
    assert r.critical_load == pytest.approx(math.pi**2 * E * I / L**2)
    # fixed-free has a quarter of the pinned-pinned load
    r2 = cylinders.rod_buckling(d, L, E, end_condition="fixed-free")
    assert r2.critical_load == pytest.approx(r.critical_load / 4)
    # Johnson and Euler meet at the transition slenderness
    sl_t = math.sqrt(2 * math.pi**2 * E / Sy)
    L_t = sl_t * (d / 4)
    a = cylinders.rod_buckling(d, L_t * 0.9999, E, Sy)
    b = cylinders.rod_buckling(d, L_t * 1.0001, E, Sy)
    assert a.method == "johnson" and b.method == "euler"
    assert a.critical_load == pytest.approx(b.critical_load, rel=1e-3)
    assert a.critical_load == pytest.approx(math.pi * d**2 / 4 * Sy / 2, rel=1e-3)


def test_rod_diameter_for_buckling_inverts_euler():
    d = cylinders.rod_diameter_for_buckling(50e3, 1.2, 205e9, safety_factor=4.0)
    r = cylinders.rod_buckling(d, 1.2, 205e9)
    assert r.safety_factor(50e3) == pytest.approx(4.0)


# --- valves ----------------------------------------------------------------------


def test_esposito_8_1_relief_valve_pressures():
    v = valves.ReliefValve(0.75 * inch2, 2500 * lbf / inch, 0.20 * inch, 0.10 * inch)
    assert v.cracking_pressure / psi == pytest.approx(666.7, abs=0.1)
    assert v.full_flow_pressure / psi == pytest.approx(1000.0, rel=1e-9)


def test_esposito_8_2_8_3_relief_power_loss():
    assert valves.relief_power_loss(1000 * psi, 20 * gpm) / hp == pytest.approx(11.7, abs=0.05)
    assert valves.relief_power_loss(25 * psi, 20 * gpm) / hp == pytest.approx(0.29, abs=0.005)


def test_esposito_9_3_relief_spring_design():
    v = valves.ReliefValve.design(0.75 * inch2, 1.1 * 1132 * psi, 1698 * psi, 0.10 * inch)
    assert v.k / (lbf / inch) == pytest.approx(3400, rel=0.002)
    assert v.preload_compression / inch == pytest.approx(0.275, abs=0.001)
    assert v.full_flow_pressure / psi == pytest.approx(1698, rel=1e-9)


def test_spool_valve_coefficients_match_numerical_derivatives():
    sv = valves.SpoolValve(w=8 * mm, ps=210 * bar, rho=870.0)
    x, pL, h, hp_ = 0.2 * mm, 60 * bar, 1e-9, 1.0
    c = sv.coefficients(x, pL)
    Kq = (sv.load_flow(x + h, pL) - sv.load_flow(x - h, pL)) / (2 * h)
    Kc = -(sv.load_flow(x, pL + hp_) - sv.load_flow(x, pL - hp_)) / (2 * hp_)
    assert c.Kq == pytest.approx(Kq, rel=1e-6)
    assert c.Kc == pytest.approx(Kc, rel=1e-5)
    assert c.Kp == pytest.approx(c.Kq / c.Kc)


def test_open_centre_null_coefficients():
    U = 20e-6
    sv = valves.SpoolValve(w=6 * mm, ps=140 * bar, rho=870.0, underlap=U)
    analytic = sv.null_coefficients()
    numeric = sv.coefficients(0.0, 0.0)
    assert numeric.Kq == pytest.approx(analytic.Kq, rel=1e-5)
    assert numeric.Kc == pytest.approx(analytic.Kc, rel=1e-5)
    assert analytic.Kp == pytest.approx(2 * 140 * bar / U)
    # no flow at null
    assert sv.load_flow(0.0, 0.0) == pytest.approx(0.0, abs=1e-15)


def test_critically_centred_max_power_at_two_thirds_supply():
    sv = valves.SpoolValve(w=8 * mm, ps=210 * bar, rho=870.0)
    x = 0.5 * mm
    power = lambda pL: pL * sv.load_flow(x, pL)
    p_star = sv.max_load_power_point()
    assert power(p_star) > power(p_star * 1.01)
    assert power(p_star) > power(p_star * 0.99)


def test_flow_force_equals_jet_momentum():
    Cd, Cv, w, x, dp, rho = 0.61, 0.98, 6 * mm, 0.3 * mm, 70 * bar, 870.0
    Q = Cd * w * x * math.sqrt(2 * dp / rho)
    vjet = Cv * math.sqrt(2 * dp / rho)
    assert valves.steady_flow_force(Cd, w, x, dp, Cv) == pytest.approx(
        valves.jet_momentum_force(rho, Q, vjet)
    )
    assert valves.flow_force_stiffness(Cd, w, dp, Cv) * x == pytest.approx(
        valves.steady_flow_force(Cd, w, x, dp, Cv)
    )


def test_compensated_flow_constant_above_setting():
    A, rho = 3 * mm**2, 870.0
    q1 = valves.compensated_flow(A, rho, 8 * bar, 150 * bar, 20 * bar)
    q2 = valves.compensated_flow(A, rho, 8 * bar, 150 * bar, 100 * bar)
    q3 = valves.compensated_flow(A, rho, 8 * bar, 150 * bar, 146 * bar)
    assert q1 == pytest.approx(q2)
    assert q3 < q1
