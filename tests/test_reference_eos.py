"""Real-gas nitrogen against the Span et al. (2000) reference equation (CoolProp).

Skipped when CoolProp is not installed.
"""

import pytest

from fluidpower import accumulators
from fluidpower.units import L, MPa

CoolProp = pytest.importorskip("CoolProp.CoolProp")


def test_nitrogen_z_against_reference_equation():
    # CoolProp implements the Span et al. (2000) reference equation for nitrogen.
    # Check off the fitting grid, across the whole stated range.
    worst = 0.0
    for T in (215.0, 250.0, 273.15, 293.15, 313.15, 333.15, 365.0, 390.0):
        for p in (0.2e6, 2e6, 5e6, 10e6, 21e6, 35e6, 52e6, 69e6):
            z_ref = CoolProp.PropsSI("Z", "T", T, "P", p, "Nitrogen")
            worst = max(worst, abs(accumulators.nitrogen_z(p, T) / z_ref - 1))
    assert worst < 2e-4


def test_peng_robinson_is_a_rougher_alternative():
    z_ref = CoolProp.PropsSI("Z", "T", 293.15, "P", 20e6, "Nitrogen")
    assert accumulators.nitrogen_z_peng_robinson(20e6, 293.15) == pytest.approx(z_ref, rel=0.05)
    with pytest.raises(ValueError):
        accumulators.nitrogen_z(20e6, 450.0)


def test_real_gas_sizing_reduces_to_ideal_at_low_pressure():
    ideal = accumulators.gas_volume_required(1 * L, 3e5, 4e5, 6e5)
    real = accumulators.gas_volume_real_isothermal(1 * L, 3e5, 4e5, 6e5)
    assert real == pytest.approx(ideal, rel=2e-3)
    # at high pressure real nitrogen needs a larger accumulator, matching CoolProp
    p0, p1, p2, T = 9 * MPa, 10 * MPa, 30 * MPa, 293.15
    real = accumulators.gas_volume_real_isothermal(1 * L, p0, p1, p2, T)
    ideal = accumulators.gas_volume_required(1 * L, p0, p1, p2)
    assert real > ideal
    rho = lambda p: CoolProp.PropsSI("D", "T", T, "P", p, "Nitrogen")
    mass_per_V0 = rho(p0)
    ref = 1 * L / (mass_per_V0 * (1 / rho(p1) - 1 / rho(p2)))
    assert real == pytest.approx(ref, rel=1e-3)
