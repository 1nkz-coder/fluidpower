"""Orifices, leakage and lines, including Esposito worked examples.

Esposito, *Fluid Power with Applications* (6th/7th ed.), example numbers as in
the book. US examples take SG relative to water of 62.4 lb/ft^3 (999.5 kg/m^3).
"""

import math

import pytest

from fluidpower import leakage, lines, orifices
from fluidpower.units import L_min, bar, cSt, ft, ft_s, gpm, inch, kPa, m3_h, mm, psi

RHO_W_US = 62.4 * 0.45359237 / 0.3048**3  # 999.5 kg/m^3
G = 9.80665

# --- orifices ------------------------------------------------------------------


def test_esposito_8_4_orifice_flow():
    # Q = 38.1 C A sqrt(dp/SG): C 0.80, D 1 in, dp 100 psi, SG 0.9 -> 252 gpm
    A = math.pi / 4 * inch**2
    Q = orifices.orifice_flow(0.80, A, 100 * psi, 0.9 * RHO_W_US)
    assert Q / gpm == pytest.approx(252.0, rel=0.005)


def test_esposito_8_5_cv():
    # 25 gpm at 100 psi, SG 0.9 -> Cv 2.37
    assert orifices.cv_from_flow(25 * gpm, 100 * psi, 0.9) == pytest.approx(2.37, abs=0.005)


def test_cv_kv_definitions():
    assert orifices.cv_to_kv(1.0) == pytest.approx(0.865, abs=0.0005)
    Q = orifices.flow_from_kv(10.0, 4 * bar)
    assert Q / m3_h == pytest.approx(20.0)
    assert orifices.kv_from_flow(Q, 4 * bar) == pytest.approx(10.0)
    # Cv and Kv describe the same valve
    Kv = orifices.cv_to_kv(3.0)
    assert orifices.flow_from_kv(Kv, 50 * psi, 0.87) == pytest.approx(
        orifices.flow_from_cv(3.0, 50 * psi, 0.87), rel=1e-12
    )
    assert orifices.pressure_drop_from_cv(3.0, orifices.flow_from_cv(3.0, 7e5, 0.9), 0.9) == (
        pytest.approx(7e5)
    )


def test_orifice_inverse_functions():
    A, rho, Cd = 12 * mm**2, 870.0, 0.62
    Q = orifices.orifice_flow(Cd, A, 50 * bar, rho)
    assert orifices.orifice_pressure_drop(Cd, A, Q, rho) == pytest.approx(50 * bar)
    assert orifices.orifice_area(Cd, Q, 50 * bar, rho) == pytest.approx(A)
    assert orifices.orifice_flow(Cd, A, -50 * bar, rho) == pytest.approx(-Q)


def test_laminar_turbulent_orifice_continuity():
    A, rho, nu = 1 * mm**2, 870.0, 40 * cSt
    Dh = math.sqrt(4 * A / math.pi)
    Ret = orifices.orifice_transition_reynolds()
    assert Ret == pytest.approx((0.61 / 0.2) ** 2)
    # find dp at transition: turbulent Re = Ret
    v = Ret * nu / Dh
    dp_t = rho / 2 * (v / 0.61) ** 2
    ql = orifices.orifice_flow_laminar_turbulent(A, dp_t * 0.999999, rho, nu)
    qt = orifices.orifice_flow_laminar_turbulent(A, dp_t * 1.000001, rho, nu)
    assert ql == pytest.approx(qt, rel=1e-5)
    # laminar branch is linear in dp
    q1 = orifices.orifice_flow_laminar_turbulent(A, dp_t / 10, rho, nu)
    q2 = orifices.orifice_flow_laminar_turbulent(A, dp_t / 5, rho, nu)
    assert q2 / q1 == pytest.approx(2.0)


# --- leakage -------------------------------------------------------------------


def test_narrow_annulus_matches_exact_solution():
    mu, L, dp = 0.04, 20 * mm, 100 * bar
    ri = 10 * mm
    for c in (2e-6, 10e-6, 50e-6):
        exact = leakage.annulus_flow_exact(ri, ri + c, L, dp, mu)
        approx = leakage.annulus_flow(2 * ri + c, c, L, dp, mu)
        assert approx == pytest.approx(exact, rel=1e-3)


def test_eccentric_annulus_factor_and_couette():
    base = leakage.annulus_flow(20 * mm, 10e-6, 20 * mm, 100 * bar, 0.04)
    full = leakage.annulus_flow(20 * mm, 10e-6, 20 * mm, 100 * bar, 0.04, eccentricity=1.0)
    assert full / base == pytest.approx(2.5)
    shear = leakage.annulus_flow(20 * mm, 10e-6, 20 * mm, 0.0, 0.04, U=1.0)
    assert shear == pytest.approx(math.pi * 20 * mm * 10e-6 / 2)


def test_plates_and_capillary_reduce_to_known_forms():
    # plates of width pi D equal the narrow annulus
    assert leakage.plates_flow(math.pi * 0.02, 1e-5, 0.02, 1e7, 0.04) == pytest.approx(
        leakage.annulus_flow(0.02, 1e-5, 0.02, 1e7, 0.04)
    )
    # Hagen-Poiseuille vs Darcy with f = 64/Re
    d, L, mu, rho, Q = 2 * mm, 1.0, 0.04, 870.0, 0.1 * L_min
    dp_hp = Q * 128 * mu * L / (math.pi * d**4)
    assert leakage.capillary_flow(d, L, dp_hp, mu) == pytest.approx(Q)
    dp_darcy = lines.line_pressure_drop(Q, d, L, rho, mu / rho)
    assert dp_darcy == pytest.approx(dp_hp, rel=1e-9)


def test_radial_disc_flow_numerical():
    # integrate dp/dr = -6 mu Q / (pi r h^3)
    ri, ro, h, mu = 5e-3, 15e-3, 20e-6, 0.03
    Q = 1e-6
    dp = 6 * mu * Q / (math.pi * h**3) * math.log(ro / ri)
    assert leakage.radial_disc_flow(ri, ro, h, dp, mu) == pytest.approx(Q)


# --- lines: Esposito chapter 4 --------------------------------------------------


def test_esposito_4_1_and_4_2_reynolds():
    assert lines.reynolds(10 * ft_s, 1 * inch, 100 * cSt) == pytest.approx(774.0, rel=0.001)
    assert lines.reynolds(5.0, 50 * mm, 0.001) == pytest.approx(250.0)


def test_esposito_4_3_laminar_head_loss_us():
    # nu 100 cSt, v 10 ft/s, D 1 in, L 100 ft, SG 0.9 -> H_L 154 ft, dp 60 psi
    rho = 0.9 * RHO_W_US
    dp = lines.line_pressure_drop(10 * ft_s * math.pi / 4 * inch**2, inch, 100 * ft, rho, 100 * cSt)
    assert lines.head(dp, rho) / ft == pytest.approx(154.0, rel=0.005)
    assert dp / psi == pytest.approx(60.0, rel=0.005)


def test_esposito_4_4_laminar_head_loss_si():
    # nu 0.001 m^2/s, v 5 m/s, D 50 mm, L 50 m, gamma 8800 N/m^3 -> H_L 326.5 m, 28.7 bar
    gamma = 8800.0
    rho = gamma / 9.80
    Q = 5.0 * math.pi / 4 * (50 * mm) ** 2
    dp = lines.line_pressure_drop(Q, 50 * mm, 50.0, rho, 0.001)
    assert dp / gamma == pytest.approx(326.5, rel=0.001)
    assert dp / bar == pytest.approx(28.7, rel=0.002)


def test_esposito_4_5_friction_factors():
    # nu 50 cSt, D 1 in, commercial steel; 10 ft/s -> 0.042 ; 40 ft/s -> 0.036 (Moody chart)
    rel = 0.0018  # 0.0018 in roughness / 1 in
    Re1 = lines.reynolds(10 * ft_s, inch, 50 * cSt)
    Re2 = lines.reynolds(40 * ft_s, inch, 50 * cSt)
    assert lines.friction_factor(Re1, rel) == pytest.approx(0.042, rel=0.03)
    assert lines.friction_factor(Re2, rel) == pytest.approx(0.036, rel=0.05)


def test_esposito_4_6_and_4_7_valve_losses():
    # 4.6: globe valve K=10, 30 gpm in 1 in pipe -> 23.1 ft (book rounds v to 12.2 ft/s)
    v = lines.velocity(30 * gpm, inch)
    assert v / ft_s == pytest.approx(12.25, abs=0.01)
    hl = lines.head(lines.fitting_pressure_drop(lines.K_FITTINGS["globe valve, open"], v, 1.0), 1.0)
    assert hl / ft == pytest.approx(23.1, rel=0.015)
    # 4.7: gate valve K=0.19, 0.02 m^3/s in 50 mm -> 1.01 m
    v2 = lines.velocity(0.02, 50 * mm)
    hl2 = lines.fitting_pressure_drop(lines.K_FITTINGS["gate valve, open"], v2, 1.0) / 9.80
    assert hl2 == pytest.approx(1.01, rel=0.01)


def test_esposito_4_8_equivalent_length():
    v = lines.velocity(30 * gpm, inch)
    Re = lines.reynolds(v, inch, 100 * cSt)
    f = lines.friction_factor(Re)
    assert lines.equivalent_length(10.0, inch, f) / ft == pytest.approx(12.3, rel=0.01)


def test_esposito_4_9_motor_inlet_pressure():
    # 5 hp to the oil, 30 gpm, 1 in pipe, SG 0.9, 100 cSt, motor 20 ft above
    # the oil level, 21 ft of pipe plus one standard elbow -> about 260 psi
    rho = 0.9 * RHO_W_US
    Q = 30 * gpm
    D = inch
    v = lines.velocity(Q, D)
    Re = lines.reynolds(v, D, 100 * cSt)
    f = lines.friction_factor(Re)
    Le = 21 * ft + lines.equivalent_length(0.9, D, f)
    hl = lines.darcy_pressure_drop(f, Le, D, v, rho)
    pump_head = 5 * 550 * ft * 4.4482216152605 / (Q * rho * G)
    p2 = rho * G * (pump_head - 20 * ft) - hl - rho * v**2 / 2
    assert p2 / psi == pytest.approx(260.0, rel=0.01)


# --- line sizing and tubes: Esposito chapter 10 -----------------------------------


def test_esposito_10_1_and_10_2_line_sizing():
    assert lines.diameter_for_velocity(30 * gpm, 20 * ft_s) / inch == pytest.approx(0.783, abs=1e-3)
    assert lines.diameter_for_velocity(0.002, 6.1) / mm == pytest.approx(20.4, abs=0.05)


def test_esposito_10_3_tube_working_pressure():
    # Do 1.250, Di 1.060 in, S 55 000 psi, FS 8 -> 1232 psi
    t = (1.250 - 1.060) / 2 * inch
    wp = lines.working_pressure(t, 55000 * psi, 1.060 * inch, safety_factor=8)
    assert wp / psi == pytest.approx(1232.0, rel=0.001)


def test_esposito_10_5_metric_tubing():
    # t 1 mm, D 20 mm -> 47.4 bar; t 2 mm, D 24 mm -> 79.0 bar (S 379 MPa, FS 8)
    assert lines.working_pressure(1 * mm, 379e6, 20 * mm, 8) / bar == pytest.approx(47.4, abs=0.05)
    assert lines.working_pressure(2 * mm, 379e6, 24 * mm, 8) / bar == pytest.approx(79.0, abs=0.05)
    t = lines.wall_thickness_for_pressure(47.375 * bar, 379e6, 20 * mm, 8)
    assert t == pytest.approx(1 * mm, rel=1e-3)


def test_lame_tends_to_barlow_for_thin_walls():
    di, t, S = 100 * mm, 0.5 * mm, 300e6
    assert lines.lame_burst_pressure(di, di + 2 * t, S) == pytest.approx(
        lines.burst_pressure(t, S, di + t), rel=0.01
    )


# --- friction factor correlations ----------------------------------------------


@pytest.mark.parametrize("Re,rel", [(1e4, 0.0), (1e5, 1e-4), (1e6, 1e-3), (5e4, 0.01)])
def test_explicit_friction_factors_agree_with_colebrook(Re, rel):
    f = lines.colebrook(Re, rel)
    assert lines.haaland(Re, rel) == pytest.approx(f, rel=0.03)
    assert lines.swamee_jain(Re, rel) == pytest.approx(f, rel=0.03)


def test_colebrook_smooth_matches_known_value():
    # smooth pipe, Re = 1e5: f = 0.01799 (Prandtl-Karman / Colebrook)
    assert lines.colebrook(1e5, 0.0) == pytest.approx(0.01799, rel=0.002)
    assert lines.blasius(1e5) == pytest.approx(0.01779, rel=0.002)


def test_transition_region_is_continuous():
    assert lines.friction_factor(2000.0) == pytest.approx(0.032)
    assert lines.friction_factor(2000.0001) == pytest.approx(0.032, rel=1e-5)
    assert lines.friction_factor(3999.999) == pytest.approx(lines.colebrook(4000.0), rel=1e-5)


def test_expansion_and_contraction_coefficients():
    assert lines.sudden_expansion_K(1.0, 2.0) == pytest.approx(0.5625)
    assert lines.sudden_contraction_K(0.5, 1.0) == pytest.approx(0.36)
    assert lines.sudden_contraction_K(1.0, 1.0) == 0.0


def test_velocity_limits_are_esposito_ranges():
    lo, hi = lines.VELOCITY_LIMITS["pressure"]
    assert lo / ft_s == pytest.approx(7.0, abs=0.01)
    assert hi / ft_s == pytest.approx(20.0, abs=0.01)
    assert kPa == 1e3
