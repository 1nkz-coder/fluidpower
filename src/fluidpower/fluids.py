"""Hydraulic fluid properties.

Covers:

* ISO 3448 viscosity grades (ISO VG).
* Viscosity against temperature by the Walther equation of ASTM D341,
  including the low-viscosity term of the D341 annex.
* Viscosity index by ASTM D2270 / ISO 2909 (procedures A and B).
* Viscosity against pressure (Barus).
* Density against temperature and pressure.
* Bulk modulus of the liquid, of the container (hose, tube) and of
  oil with entrained air, giving the *effective* bulk modulus used in
  dynamic analysis (Merritt 1967; Nykanen et al. 2000; Manring & Fales 2020).

Temperatures are in kelvin unless an argument name ends in ``_c``.
Pressures in the gas models are absolute.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from .units import accepts_quantities, cSt

T_40C = 313.15
T_100C = 373.15
P_ATM = 101325.0

# ---------------------------------------------------------------------------
# ISO 3448 viscosity grades
# ---------------------------------------------------------------------------

#: ISO 3448 grades: mid-point kinematic viscosity at 40 C in cSt; limits are +/-10 %.
ISO_VG_GRADES: tuple[int, ...] = (
    2, 3, 5, 7, 10, 15, 22, 32, 46, 68, 100, 150, 220, 320, 460, 680, 1000, 1500, 2200, 3200,
)


def iso_vg_limits(grade: int) -> tuple[float, float]:
    """Return (min, max) kinematic viscosity at 40 C in m^2/s for an ISO VG grade."""
    if grade not in ISO_VG_GRADES:
        raise ValueError(f"ISO VG {grade} is not an ISO 3448 grade; choose from {ISO_VG_GRADES}")
    return 0.9 * grade * cSt, 1.1 * grade * cSt


def iso_vg_grade(nu40: float) -> int | None:
    """ISO VG grade whose +/-10 % band contains ``nu40`` (m^2/s), or ``None``."""
    v = nu40 / cSt
    for gr in ISO_VG_GRADES:
        if 0.9 * gr <= v <= 1.1 * gr:
            return gr
    return None


# ---------------------------------------------------------------------------
# Walther / ASTM D341
# ---------------------------------------------------------------------------


def _walther_z(nu_cst: float) -> float:
    """ASTM D341 Eq. A1.2: Z = nu + 0.7 + exp(-1.47 - 1.84 nu - 0.51 nu^2)."""
    return nu_cst + 0.7 + math.exp(-1.47 - 1.84 * nu_cst - 0.51 * nu_cst**2)


def _walther_nu(z: float) -> float:
    """Exact inverse of :func:`_walther_z` (solved numerically)."""
    if z <= 0.7 + math.exp(-1.47):
        raise ValueError("Z below the D341 range")
    hi = max(z, 1.0)
    return float(brentq(lambda v: _walther_z(v) - z, 0.0, hi, xtol=1e-14, rtol=1e-14))


@dataclass(frozen=True)
class Walther:
    """Walther (ASTM D341) viscosity-temperature line ``log log Z = A - B log T``.

    Build it from two measured points with :meth:`from_points`. ``T`` in kelvin,
    viscosities in m^2/s.
    """

    A: float
    B: float

    @classmethod
    def from_points(cls, T1: float, nu1: float, T2: float, nu2: float) -> "Walther":
        y1 = math.log10(math.log10(_walther_z(nu1 / cSt)))
        y2 = math.log10(math.log10(_walther_z(nu2 / cSt)))
        x1, x2 = math.log10(T1), math.log10(T2)
        B = (y1 - y2) / (x2 - x1)
        A = y1 + B * x1
        return cls(A, B)

    def nu(self, T: float) -> float:
        """Kinematic viscosity (m^2/s) at absolute temperature ``T`` (K)."""
        z = 10.0 ** (10.0 ** (self.A - self.B * math.log10(T)))
        return _walther_nu(z) * cSt

    def temperature(self, nu: float) -> float:
        """Temperature (K) at which the kinematic viscosity equals ``nu`` (m^2/s)."""
        y = math.log10(math.log10(_walther_z(nu / cSt)))
        return 10.0 ** ((self.A - y) / self.B)


@accepts_quantities
def walther_viscosity(T: float, T1: float, nu1: float, T2: float, nu2: float) -> float:
    """Kinematic viscosity at ``T`` from two known points (ASTM D341)."""
    return Walther.from_points(T1, nu1, T2, nu2).nu(T)


# ---------------------------------------------------------------------------
# Viscosity index (ASTM D2270 / ISO 2909)
# ---------------------------------------------------------------------------

# Published anchor points of ASTM D2270 Table 1 (Y = nu100 in cSt, L, H in cSt),
# plus the D2270 equations evaluated at 70 cSt. Between anchors, L and H are
# interpolated with a monotone cubic in log-log space. This reproduces the
# D2270 worked example (Y = 8.86 -> L 119.94, H 69.48) within 0.4 %; pass L and
# H from the standard's table to get the exact ASTM value.
_VI_ANCHORS = np.array(
    [
        [2.00, 7.994, 6.394],
        [2.10, 8.640, 6.894],
        [7.00, 78.00, 48.57],
        [7.10, 80.25, 49.61],
        [10.0, 147.7, 82.87],
        [12.0, 201.9, 108.0],
        [12.1, 204.8, 109.4],
        [17.0, 369.4, 180.2],
        [17.1, 373.3, 181.7],
        [24.0, 683.9, 301.8],
        [24.2, 694.5, 305.6],
        [42.5, 1935.0, 714.9],
        [43.0, 1978.0, 728.2],
        [70.0, 0.8353 * 70**2 + 14.67 * 70 - 216, 0.1684 * 70**2 + 11.85 * 70 - 97],
    ]
)
_LX = np.log(_VI_ANCHORS[:, 0])
_L_INTERP = PchipInterpolator(_LX, np.log(_VI_ANCHORS[:, 1]))
_H_INTERP = PchipInterpolator(_LX, np.log(_VI_ANCHORS[:, 2]))


def vi_reference_LH(nu100: float) -> tuple[float, float]:
    """L and H (m^2/s) of ASTM D2270 for an oil with ``nu100`` (m^2/s) at 100 C.

    Above 70 cSt the D2270 equations are exact. From 2 to 70 cSt the values
    are interpolated from published anchor points of D2270 Table 1 (see module
    source); expect about 1 % error in L and H between widely spaced anchors.
    """
    Y = nu100 / cSt
    if Y < 2.0:
        raise ValueError("viscosity index is not defined below 2 cSt at 100 C")
    if Y > 70.0:
        return (0.8353 * Y**2 + 14.67 * Y - 216) * cSt, (0.1684 * Y**2 + 11.85 * Y - 97) * cSt
    lx = math.log(Y)
    return math.exp(float(_L_INTERP(lx))) * cSt, math.exp(float(_H_INTERP(lx))) * cSt


@accepts_quantities
def viscosity_index(
    nu40: float, nu100: float, L: float | None = None, H: float | None = None
) -> float:
    """Viscosity index by ASTM D2270 (procedure A if VI <= 100, else B).

    ``nu40`` and ``nu100`` in m^2/s. ``L`` and ``H`` (m^2/s) may be given from
    D2270 Table 1 for an exact result; otherwise :func:`vi_reference_LH` is used.
    The result is not rounded.
    """
    if L is None or H is None:
        L0, H0 = vi_reference_LH(nu100)
        L = L0 if L is None else L
        H = H0 if H is None else H
    U, Y = nu40 / cSt, nu100 / cSt
    Lc, Hc = L / cSt, H / cSt
    if U >= Hc:
        return (Lc - U) / (Lc - Hc) * 100.0
    N = (math.log10(Hc) - math.log10(U)) / math.log10(Y)
    return (10.0**N - 1.0) / 0.00715 + 100.0


def nu40_from_vi(nu100: float, vi: float) -> float:
    """Kinematic viscosity at 40 C (m^2/s) of an oil with ``nu100`` and viscosity index ``vi``."""
    L, H = vi_reference_LH(nu100)
    if vi <= 100.0:
        return (L / cSt - vi / 100.0 * (L / cSt - H / cSt)) * cSt
    N = math.log10((vi - 100.0) * 0.00715 + 1.0)
    return 10.0 ** (math.log10(H / cSt) - N * math.log10(nu100 / cSt)) * cSt


def nu100_from_vi(nu40: float, vi: float) -> float:
    """Kinematic viscosity at 100 C (m^2/s) of an oil with ``nu40`` and viscosity index ``vi``."""
    return float(
        brentq(lambda y: nu40_from_vi(y * cSt, vi) - nu40, 2.0, 500.0, xtol=1e-12)
    ) * cSt


# ---------------------------------------------------------------------------
# Bulk modulus: container and entrained air
# ---------------------------------------------------------------------------


@accepts_quantities
def tube_bulk_modulus(
    inner_diameter: float, wall_thickness: float, E: float, nu: float = 0.3
) -> float:
    """Bulk modulus of a thick-walled tube or bore (Merritt 1967, Eq. 2-15).

    ``1/beta_c = (2/E) * [(ro^2 + ri^2)/(ro^2 - ri^2) + nu]``. For a thin wall
    this tends to ``E t / D``.
    """
    ri = inner_diameter / 2.0
    ro = ri + wall_thickness
    return E / (2.0 * ((ro**2 + ri**2) / (ro**2 - ri**2) + nu))


def series_bulk_modulus(*moduli: float) -> float:
    """Combine compliances in series: ``1/beta = sum(1/beta_i)``."""
    return 1.0 / sum(1.0 / b for b in moduli)


@accepts_quantities
def merritt_effective_bulk_modulus(
    beta_liquid: float,
    gas_fraction: float,
    p_abs: float,
    beta_container: float = math.inf,
    n: float = 1.4,
) -> float:
    """Merritt's effective bulk modulus of a liquid-gas mixture in a flexible container.

    ``1/beta_e = 1/beta_c + 1/beta_l + (Vg/Vt) / beta_g`` with ``beta_g = n p``.
    ``gas_fraction`` is the gas volume fraction at the pressure considered
    (Merritt treats it as constant). ``p_abs`` is absolute pressure.
    """
    inv = 1.0 / beta_liquid + gas_fraction / (n * p_abs)
    if math.isfinite(beta_container):
        inv += 1.0 / beta_container
    return 1.0 / inv


@accepts_quantities
def effective_bulk_modulus(
    p_abs: float,
    beta_liquid: float,
    air_fraction: float,
    p0_abs: float = P_ATM,
    n: float = 1.0,
    beta_container: float = math.inf,
) -> float:
    """Tangent effective bulk modulus of oil with entrained (undissolved) air.

    Compression-only model (Nykanen et al. 2000; Gholizadeh, Burton & Schoenau
    2011): the air is compressed polytropically from volume fraction
    ``air_fraction`` at ``p0_abs``, so ``Va = Va0 (p0/p)^(1/n)`` and the liquid
    is compressed with constant ``beta_liquid``. Then

        beta_e = (Vl + Va) / (Vl/beta_l + Va/(n p))

    combined in series with the container modulus. ``n = 1`` isothermal,
    ``n = 1.4`` adiabatic. Pressures absolute.
    """
    if not 0.0 <= air_fraction < 1.0:
        raise ValueError("air_fraction must be in [0, 1)")
    if p_abs <= 0:
        raise ValueError("p_abs must be absolute and positive")
    vl0 = 1.0 - air_fraction
    vl = vl0 * math.exp(-(p_abs - p0_abs) / beta_liquid)
    va = air_fraction * (p0_abs / p_abs) ** (1.0 / n)
    beta_mix = (vl + va) / (vl / beta_liquid + va / (n * p_abs))
    if math.isfinite(beta_container):
        return series_bulk_modulus(beta_mix, beta_container)
    return beta_mix


@accepts_quantities
def air_fraction_at(p_abs: float, air_fraction0: float, p0_abs: float = P_ATM,
                    n: float = 1.0, beta_liquid: float = 1.6e9) -> float:
    """Volume fraction of free air at ``p_abs`` given ``air_fraction0`` at ``p0_abs``."""
    vl = (1.0 - air_fraction0) * math.exp(-(p_abs - p0_abs) / beta_liquid)
    va = air_fraction0 * (p0_abs / p_abs) ** (1.0 / n)
    return va / (vl + va)


# ---------------------------------------------------------------------------
# Fluid object
# ---------------------------------------------------------------------------


@dataclass
class HydraulicFluid:
    """A hydraulic liquid described by standard data-sheet properties.

    Parameters
    ----------
    nu40, nu100:
        Kinematic viscosity at 40 C and 100 C (m^2/s).
    rho15:
        Density at 15 C and atmospheric pressure (kg/m^3).
    alpha_t:
        Volumetric thermal expansion coefficient (1/K). Mineral oil 6.5e-4 to 7e-4.
    K0, K1:
        Tangent bulk modulus at zero gauge pressure (Pa) and its pressure
        derivative: ``K(p) = K0 + K1 p`` (Murnaghan form). Defaults are typical
        isentropic values for mineral oil near 40 C.
    alpha_p:
        Barus pressure-viscosity coefficient (1/Pa); ~2e-8 for mineral oil.
    cp:
        Specific heat (J/(kg K)).
    k:
        Thermal conductivity (W/(m K)).
    """

    nu40: float
    nu100: float
    rho15: float = 870.0
    alpha_t: float = 7.0e-4
    K0: float = 1.6e9
    K1: float = 0.0
    alpha_p: float = 2.0e-8
    cp: float = 1880.0
    k: float = 0.13
    name: str = "mineral oil"
    _walther: Walther = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._walther = Walther.from_points(T_40C, self.nu40, T_100C, self.nu100)

    @classmethod
    def iso_vg(cls, grade: int, vi: float = 100.0, **kwargs: float) -> "HydraulicFluid":
        """Mineral oil of ISO VG ``grade`` (mid-point viscosity) and viscosity index ``vi``."""
        iso_vg_limits(grade)
        nu40 = grade * cSt
        nu100 = nu100_from_vi(nu40, vi)
        return cls(nu40=nu40, nu100=nu100, name=f"ISO VG {grade}, VI {vi:g}", **kwargs)  # type: ignore[arg-type]

    @property
    def viscosity_index(self) -> float:
        return viscosity_index(self.nu40, self.nu100)

    @property
    def iso_grade(self) -> int | None:
        return iso_vg_grade(self.nu40)

    def kinematic_viscosity(self, T: float, p: float = 0.0) -> float:
        """Kinematic viscosity (m^2/s) at temperature ``T`` (K) and gauge pressure ``p``."""
        return self.dynamic_viscosity(T, p) / self.density(T, p)

    def dynamic_viscosity(self, T: float, p: float = 0.0) -> float:
        """Dynamic viscosity (Pa s); Walther in temperature, Barus in pressure."""
        mu0 = self._walther.nu(T) * self.density(T, 0.0)
        return mu0 * math.exp(self.alpha_p * p)

    def temperature_for_viscosity(self, nu: float) -> float:
        """Temperature (K) at which the kinematic viscosity at atmospheric pressure is ``nu``."""
        return self._walther.temperature(nu)

    def bulk_modulus(self, p: float = 0.0) -> float:
        """Tangent bulk modulus (Pa) of the pure liquid at gauge pressure ``p``."""
        return self.K0 + self.K1 * p

    def density(self, T: float, p: float = 0.0) -> float:
        """Density (kg/m^3) at ``T`` (K) and gauge pressure ``p`` (Pa)."""
        rho_t = self.rho15 * math.exp(-self.alpha_t * (T - 288.15))
        if self.K1 == 0.0:
            return rho_t * math.exp(p / self.K0)
        return rho_t * (1.0 + self.K1 * p / self.K0) ** (1.0 / self.K1)

    def specific_gravity(self, T: float = 288.15) -> float:
        return self.density(T) / 999.1

    def effective_bulk_modulus(self, p: float, air_fraction: float = 0.0, n: float = 1.0,
                               beta_container: float = math.inf) -> float:
        """Effective bulk modulus with entrained air (``air_fraction`` at atmosphere)."""
        return effective_bulk_modulus(p + P_ATM, self.bulk_modulus(p), air_fraction,
                                      n=n, beta_container=beta_container)


def iso_vg32() -> HydraulicFluid:
    """Typical ISO VG 32 mineral hydraulic oil, VI 100."""
    return HydraulicFluid.iso_vg(32)


def iso_vg46() -> HydraulicFluid:
    """Typical ISO VG 46 mineral hydraulic oil, VI 100."""
    return HydraulicFluid.iso_vg(46)


def iso_vg68() -> HydraulicFluid:
    """Typical ISO VG 68 mineral hydraulic oil, VI 100."""
    return HydraulicFluid.iso_vg(68)


__all__ = [
    "ISO_VG_GRADES", "iso_vg_limits", "iso_vg_grade", "Walther", "walther_viscosity",
    "vi_reference_LH", "viscosity_index", "nu40_from_vi", "nu100_from_vi",
    "tube_bulk_modulus", "series_bulk_modulus", "merritt_effective_bulk_modulus",
    "effective_bulk_modulus", "air_fraction_at", "HydraulicFluid",
    "iso_vg32", "iso_vg46", "iso_vg68", "P_ATM",
]
