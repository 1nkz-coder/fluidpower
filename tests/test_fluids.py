import math

import pytest

from fluidpower import fluids
from fluidpower.fluids import (
    HydraulicFluid,
    Walther,
    effective_bulk_modulus,
    iso_vg_grade,
    iso_vg_limits,
    merritt_effective_bulk_modulus,
    nu40_from_vi,
    nu100_from_vi,
    tube_bulk_modulus,
    vi_reference_LH,
    viscosity_index,
)
from fluidpower.units import GPa, MPa, cSt, mm

# --- ISO 3448 -----------------------------------------------------------------


def test_iso_vg_limits_are_plus_minus_ten_percent():
    lo, hi = iso_vg_limits(46)
    assert lo == pytest.approx(41.4 * cSt)
    assert hi == pytest.approx(50.6 * cSt)
    assert iso_vg_grade(32.0 * cSt) == 32
    assert iso_vg_grade(40.0 * cSt) is None  # between VG 32 (max 35.2) and VG 46 (min 41.4)
    with pytest.raises(ValueError):
        iso_vg_limits(40)


# --- Walther / ASTM D341 -------------------------------------------------------


def test_walther_passes_through_both_points_and_inverts():
    w = Walther.from_points(313.15, 68 * cSt, 373.15, 8.7 * cSt)
    assert w.nu(313.15) == pytest.approx(68 * cSt, rel=1e-10)
    assert w.nu(373.15) == pytest.approx(8.7 * cSt, rel=1e-10)
    T = w.temperature(20 * cSt)
    assert w.nu(T) == pytest.approx(20 * cSt, rel=1e-10)
    # viscosity falls monotonically with temperature
    assert w.nu(300) > w.nu(330) > w.nu(360)


def test_walther_is_straight_line_in_loglog_coordinates():
    # the defining property of the ASTM D341 chart (exact for nu > 2 cSt where
    # the low-viscosity term is negligible)
    w = Walther.from_points(313.15, 46 * cSt, 373.15, 6.8 * cSt)
    pts = [(T, math.log10(math.log10(w.nu(T) / cSt + 0.7))) for T in (280.0, 320.0, 350.0)]
    s1 = (pts[1][1] - pts[0][1]) / (math.log10(pts[1][0]) - math.log10(pts[0][0]))
    s2 = (pts[2][1] - pts[1][1]) / (math.log10(pts[2][0]) - math.log10(pts[1][0]))
    assert s1 == pytest.approx(s2, rel=1e-4)


def test_low_viscosity_correction_term():
    # D341 annex term matters below 2 cSt
    assert fluids._walther_z(1.0) - 1.7 == pytest.approx(math.exp(-1.47 - 1.84 - 0.51), rel=1e-12)
    assert fluids._walther_nu(fluids._walther_z(0.8)) == pytest.approx(0.8, rel=1e-12)


# --- Viscosity index, ASTM D2270 -----------------------------------------------


def test_d2270_procedure_a_worked_example():
    # ASTM D2270 example: U = 73.30, Y = 8.86 cSt -> L 119.94, H 69.48, VI 92.43 -> 92
    vi_exact = viscosity_index(73.30 * cSt, 8.86 * cSt, L=119.94 * cSt, H=69.48 * cSt)
    assert vi_exact == pytest.approx(92.43, abs=0.01)
    L, H = vi_reference_LH(8.86 * cSt)
    assert L / cSt == pytest.approx(119.94, rel=0.004)
    assert H / cSt == pytest.approx(69.48, rel=0.004)
    assert round(viscosity_index(73.30 * cSt, 8.86 * cSt)) == 92


def test_vi_table_anchor_points_are_exact():
    for Y, L, H in [(2.0, 7.994, 6.394), (10.0, 147.7, 82.87), (24.0, 683.9, 301.8)]:
        l, h = vi_reference_LH(Y * cSt)
        assert l / cSt == pytest.approx(L, rel=1e-9)
        assert h / cSt == pytest.approx(H, rel=1e-9)


def test_vi_above_70_uses_d2270_equations():
    Y = 80.0
    L, H = vi_reference_LH(Y * cSt)
    assert L / cSt == pytest.approx(0.8353 * Y**2 + 14.67 * Y - 216)
    assert H / cSt == pytest.approx(0.1684 * Y**2 + 11.85 * Y - 97)


def test_vi_definition_endpoints_and_inverse():
    Y = 10.0 * cSt
    L, H = vi_reference_LH(Y)
    assert viscosity_index(L, Y) == pytest.approx(0.0, abs=1e-9)
    assert viscosity_index(H, Y) == pytest.approx(100.0, abs=1e-9)
    for vi in (40.0, 95.0, 100.0, 140.0, 200.0):
        assert viscosity_index(nu40_from_vi(Y, vi), Y) == pytest.approx(vi, abs=1e-6)
    # procedure B formula is continuous at VI = 100
    assert viscosity_index(H * 0.999, Y) == pytest.approx(100.0, abs=0.5)
    nu100 = nu100_from_vi(46 * cSt, 100.0)
    assert viscosity_index(46 * cSt, nu100) == pytest.approx(100.0, abs=1e-6)


def test_iso_vg46_vi100_matches_typical_oil():
    # Commercial VG 46, VI ~100 anti-wear oils list about 6.7-6.9 cSt at 100 C
    f = HydraulicFluid.iso_vg(46)
    assert 6.6 < f.nu100 / cSt < 7.0
    assert f.iso_grade == 46


# --- density and bulk modulus --------------------------------------------------


def test_density_temperature_and_pressure():
    f = HydraulicFluid(46 * cSt, 6.8 * cSt, rho15=870.0, alpha_t=7e-4, K0=1.6 * GPa)
    assert f.density(288.15) == pytest.approx(870.0)
    assert f.density(288.15 + 50) == pytest.approx(870.0 * math.exp(-0.035))
    # d(rho)/rho = dp/K
    rho0 = f.density(313.15, 0.0)
    rho1 = f.density(313.15, 1e5)
    assert (rho1 - rho0) / rho0 == pytest.approx(1e5 / 1.6e9, rel=1e-4)


def test_murnaghan_density_consistent_with_tangent_modulus():
    f = HydraulicFluid(46 * cSt, 6.8 * cSt, K0=1.5e9, K1=10.0)
    p, h = 20e6, 1e3
    drho = (f.density(313.15, p + h) - f.density(313.15, p - h)) / (2 * h)
    assert f.density(313.15, p) / drho == pytest.approx(f.bulk_modulus(p), rel=1e-6)


def test_thin_tube_limit_of_thick_wall_modulus():
    # thin wall: beta_c -> E t / D
    D, t, E = 100 * mm, 0.5 * mm, 200 * GPa
    assert tube_bulk_modulus(D, t, E, nu=0.0) == pytest.approx(E * t / D, rel=0.01)


def test_effective_bulk_modulus_limits():
    beta_l = 1.6e9
    p = 10 * MPa + 101325
    # no air: liquid modulus
    assert effective_bulk_modulus(p, beta_l, 0.0) == pytest.approx(beta_l)
    # air dominates at low pressure, negligible at high pressure
    low = effective_bulk_modulus(2e5, beta_l, 0.01)
    high = effective_bulk_modulus(30e6, beta_l, 0.01)
    assert low < 0.05 * beta_l
    assert high > 0.95 * beta_l
    # Merritt's model with the gas fraction at the actual pressure gives the
    # same tangent value when the liquid fraction is ~1
    xa = fluids.air_fraction_at(p, 0.01, beta_liquid=beta_l)
    m = merritt_effective_bulk_modulus(beta_l, xa, p, n=1.0)
    assert effective_bulk_modulus(p, beta_l, 0.01) == pytest.approx(m, rel=1e-3)


def test_effective_bulk_modulus_numerical_derivative():
    # beta_e = -V dp/dV of the mixture volume
    beta_l, x0 = 1.6e9, 0.02

    def volume(p):
        vl = (1 - x0) * math.exp(-(p - 101325) / beta_l)
        va = x0 * (101325 / p) ** (1 / 1.4)
        return vl + va

    p, h = 3e6, 10.0
    dVdp = (volume(p + h) - volume(p - h)) / (2 * h)
    assert effective_bulk_modulus(p, beta_l, x0, n=1.4) == pytest.approx(
        -volume(p) / dVdp, rel=1e-6
    )


def test_viscosity_pressure_barus():
    f = HydraulicFluid(46 * cSt, 6.8 * cSt, alpha_p=2e-8)
    T = 313.15
    assert f.dynamic_viscosity(T, 20 * MPa) / f.dynamic_viscosity(T) == pytest.approx(
        math.exp(0.4)
    )
