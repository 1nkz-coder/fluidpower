"""Gas-charged (bladder, piston, diaphragm) accumulators.

States: precharge ``p0, V0`` (accumulator empty of oil), minimum working
pressure ``p1`` (gas volume ``V1``) and maximum working pressure ``p2`` (gas
volume ``V2``). **All pressures are absolute.** The usable oil volume is
``dV = V1 - V2``.

The gas follows ``p V^n = const`` with ``n = 1`` (isothermal, slow cycles),
``n = 1.4`` (adiabatic, fast cycles, ideal nitrogen) or anything between.
Charging and discharging may use different exponents: a common case is slow
isothermal charging followed by fast adiabatic discharge.

Real-gas behaviour of nitrogen at high pressure is included through
:func:`nitrogen_z`, a compact correlation of the reference equation of state
of Span et al. (2000), used by :func:`gas_volume_real_isothermal`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .units import accepts_quantities

R_UNIVERSAL = 8.314462618
N2_TC = 126.192  # K
N2_PC = 3.3958e6  # Pa
N2_OMEGA = 0.0372
N2_M = 0.0280134  # kg/mol


@accepts_quantities
def gas_volume_required(dV: float, p0: float, p1: float, p2: float, n_charge: float = 1.0,
                        n_discharge: float | None = None) -> float:
    """Accumulator gas (nominal) volume ``V0`` to deliver ``dV`` between ``p2`` and ``p1``.

    Charging from precharge to ``p2`` with exponent ``n_charge``, then
    discharging from ``p2`` to ``p1`` with ``n_discharge``::

        V2 = V0 (p0/p2)^(1/nc),   V1 = V2 (p2/p1)^(1/nd)
        V0 = dV / [ (p0/p2)^(1/nc) ((p2/p1)^(1/nd) - 1) ]

    With ``nc = nd = n`` this is ``dV / ((p0/p1)^(1/n) - (p0/p2)^(1/n))``.
    Pressures absolute.
    """
    nd = n_charge if n_discharge is None else n_discharge
    if not p0 <= p1 < p2:
        raise ValueError("need p0 <= p1 < p2 (absolute)")
    return dV / ((p0 / p2) ** (1.0 / n_charge) * ((p2 / p1) ** (1.0 / nd) - 1.0))


@accepts_quantities
def usable_volume(V0: float, p0: float, p1: float, p2: float, n_charge: float = 1.0,
                  n_discharge: float | None = None) -> float:
    """Oil volume delivered between ``p2`` and ``p1`` by an accumulator of gas volume ``V0``."""
    nd = n_charge if n_discharge is None else n_discharge
    V2 = V0 * (p0 / p2) ** (1.0 / n_charge)
    return V2 * ((p2 / p1) ** (1.0 / nd) - 1.0)


@accepts_quantities
def gas_volume_at(V0: float, p0: float, p: float, n: float = 1.0) -> float:
    """Gas volume at pressure ``p`` after polytropic compression from precharge."""
    return V0 * (p0 / p) ** (1.0 / n)


@accepts_quantities
def pressure_after_volume_change(p_a: float, V_a: float, V_b: float, n: float = 1.0) -> float:
    """Gas pressure after a polytropic change from volume ``V_a`` to ``V_b``."""
    return p_a * (V_a / V_b) ** n


def precharge_for(p1: float, ratio: float = 0.9) -> float:
    """Common rule: precharge about 90 % of the minimum working pressure (absolute)."""
    return ratio * p1


@accepts_quantities
def precharge_temperature_correction(p0: float, T_charge: float, T_operating: float) -> float:
    """Precharge set at ``T_charge`` that gives ``p0`` at ``T_operating`` (constant volume, K)."""
    return p0 * T_charge / T_operating


@accepts_quantities
def stored_energy(p_a: float, V_a: float, p_b: float, n: float = 1.0) -> float:
    """Work done on the gas compressing it from ``(p_a, V_a)`` to ``p_b`` (J).

    Isothermal: ``p_a V_a ln(p_b / p_a)``. Polytropic:
    ``(p_b V_b - p_a V_a) / (n - 1)``.
    """
    if abs(n - 1.0) < 1e-12:
        return p_a * V_a * math.log(p_b / p_a)
    V_b = V_a * (p_a / p_b) ** (1.0 / n)
    return (p_b * V_b - p_a * V_a) / (n - 1.0)


@accepts_quantities
def gas_stiffness(p: float, V: float, n: float = 1.0) -> float:
    """Hydraulic capacitance of the gas, ``dV/dp = V / (n p)`` (m^3/Pa)."""
    return V / (n * p)


# ---------------------------------------------------------------------------
# Real gas nitrogen
# ---------------------------------------------------------------------------


# Compact correlation for nitrogen: Z = 1 + sum a_ij delta^i tau^j, i = 1..7,
# j = 0..3, delta = rho/rho_c, tau = Tc/T. Coefficients were fitted by least
# squares to the reference equation of state of Span, Lemmon, Jacobsen, Wagner
# & Yokozeki (2000) over 213-393 K and 0.1-70 MPa. Maximum deviation from the
# reference equation is 0.012 % on the fitting grid and 0.009 % off it.
N2_RHOC = 11183.9  # mol/m^3
N2_T_RANGE = (213.15, 393.15)
N2_P_MAX = 70e6
_N2_COEF = (
    (0.47304957876603154, -0.9692359034117992, -0.6536979238718381, -0.004266731330448295),
    (0.0009455364018729912, 1.0761814058768153, -2.5735747006242797, 2.3433125046900245),
    (0.4559253430722401, -3.346518197062588, 8.27771736511474, -6.61530347134374),
    (-0.575370325296737, 4.965253992967456, -12.67241835593496, 10.114664417938119),
    (0.3268260793263029, -2.9831175150859317, 8.114537576000801, -6.823448552123586),
    (-0.07167659846491126, 0.747107447169452, -2.17894308507989, 1.9637455774538808),
    (0.0055055710893165966, -0.0632277287287712, 0.20012290911233227, -0.195415833283443),
)


def _n2_z_rho(rho_molar: float, T: float) -> float:
    d = rho_molar / N2_RHOC
    tau = N2_TC / T
    z = 1.0
    di = 1.0
    for row in _N2_COEF:
        di *= d
        z += di * (row[0] + tau * (row[1] + tau * (row[2] + tau * row[3])))
    return z


@accepts_quantities
def nitrogen_z(p: float, T: float) -> float:
    """Compressibility factor ``Z = p / (rho R T)`` of nitrogen.

    ``p`` absolute (Pa), ``T`` in K. Uses a compact correlation of the Span
    et al. (2000) reference equation, accurate to about 0.01 % from 213 K to
    393 K and up to 70 MPa (a ``ValueError`` is raised outside that range).
    """
    from scipy.optimize import brentq

    if not (N2_T_RANGE[0] - 1e-9 <= T <= N2_T_RANGE[1] + 1e-9) or not 0 < p <= N2_P_MAX:
        raise ValueError("nitrogen_z is valid for 213-393 K and 0-70 MPa; "
                         "use nitrogen_z_peng_robinson outside that range")
    rho = brentq(lambda r: _n2_z_rho(r, T) * r * R_UNIVERSAL * T - p, 1e-9, 3.5 * N2_RHOC,
                 xtol=1e-10)
    return _n2_z_rho(rho, T)


def _pr_params(T: float) -> tuple[float, float]:
    kappa = 0.37464 + 1.54226 * N2_OMEGA - 0.26992 * N2_OMEGA**2
    alpha = (1.0 + kappa * (1.0 - math.sqrt(T / N2_TC))) ** 2
    a = 0.45724 * R_UNIVERSAL**2 * N2_TC**2 / N2_PC * alpha
    b = 0.07780 * R_UNIVERSAL * N2_TC / N2_PC
    return a, b


@accepts_quantities
def nitrogen_z_peng_robinson(p: float, T: float) -> float:
    """Compressibility of nitrogen from the Peng-Robinson cubic equation of state.

    Simpler and valid at any supercritical state, but 1 to 5 % in error at
    accumulator pressures (5-35 MPa); prefer :func:`nitrogen_z` in its range.
    """
    a, b = _pr_params(T)
    A = a * p / (R_UNIVERSAL * T) ** 2
    B = b * p / (R_UNIVERSAL * T)
    coeffs = [1.0, -(1.0 - B), A - 3 * B**2 - 2 * B, -(A * B - B**2 - B**3)]
    roots = np.roots(coeffs)
    real = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real > B]
    return float(max(real))


@accepts_quantities
def nitrogen_density(p: float, T: float) -> float:
    """Density of nitrogen (kg/m^3) from :func:`nitrogen_z`."""
    return p * N2_M / (nitrogen_z(p, T) * R_UNIVERSAL * T)


@accepts_quantities
def gas_volume_real_isothermal(dV: float, p0: float, p1: float, p2: float,
                               T: float = 293.15) -> float:
    """Isothermal sizing with real nitrogen: ``p V / Z`` is constant.

    Returns the precharge gas volume ``V0``. Pressures absolute. At high
    pressure real nitrogen is stiffer than ideal, so the ideal formula
    undersizes the accumulator.
    """
    z0, z1, z2 = nitrogen_z(p0, T), nitrogen_z(p1, T), nitrogen_z(p2, T)
    return dV / (p0 / z0 * (z1 / p1 - z2 / p2))


@dataclass(frozen=True)
class AccumulatorSizing:
    V0: float
    V1: float
    V2: float
    dV: float


def size_accumulator(dV: float, p0: float, p1: float, p2: float, n_charge: float = 1.0,
                     n_discharge: float | None = None) -> AccumulatorSizing:
    """Gas volumes at precharge, minimum and maximum pressure for a duty ``dV``."""
    nd = n_charge if n_discharge is None else n_discharge
    V0 = gas_volume_required(dV, p0, p1, p2, n_charge, nd)
    V2 = V0 * (p0 / p2) ** (1.0 / n_charge)
    V1 = V2 * (p2 / p1) ** (1.0 / nd)
    return AccumulatorSizing(V0, V1, V2, V1 - V2)


__all__ = [
    "gas_volume_required", "usable_volume", "gas_volume_at", "pressure_after_volume_change",
    "precharge_for", "precharge_temperature_correction", "stored_energy", "gas_stiffness",
    "nitrogen_z", "nitrogen_z_peng_robinson", "nitrogen_density", "gas_volume_real_isothermal",
    "AccumulatorSizing", "size_accumulator",
]
