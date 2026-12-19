"""Orifice flow and valve flow coefficients.

* Sharp-edged orifice: ``Q = Cd A sqrt(2 dp / rho)`` (turbulent).
* Laminar-turbulent orifice after Wuest (1954), as given by Merritt (1967):
  at low Reynolds number ``Cd = delta sqrt(Re)`` so flow becomes linear in
  pressure drop; ``delta`` is about 0.2 for sharp-edged orifices.
* Valve flow coefficients: US ``Cv`` (gpm, psi) and metric ``Kv`` (m^3/h, bar),
  both defined with specific gravity relative to water.

Signs: a positive pressure drop drives positive flow; functions are odd in
``dp`` so they can be used in simulations with flow reversal.
"""

from __future__ import annotations

import math

from .units import accepts_quantities, bar, gpm, m3_h, psi

RHO_WATER = 999.0  # kg/m^3, reference for specific gravity (water near 15 C)

#: Typical turbulent discharge coefficient of a sharp-edged orifice / spool port.
CD_SHARP = 0.61
#: Wuest laminar coefficient for sharp-edged orifices (Merritt 1967, Sec. 3-2).
DELTA_SHARP = 0.2


def _sgn(x: float) -> float:
    return 1.0 if x >= 0 else -1.0


@accepts_quantities
def orifice_flow(Cd: float, area: float, dp: float, rho: float) -> float:
    """Turbulent orifice flow (m^3/s): ``Cd A sign(dp) sqrt(2 |dp| / rho)``."""
    return Cd * area * _sgn(dp) * math.sqrt(2.0 * abs(dp) / rho)


@accepts_quantities
def orifice_pressure_drop(Cd: float, area: float, Q: float, rho: float) -> float:
    """Pressure drop (Pa) across an orifice passing flow ``Q``."""
    return _sgn(Q) * rho / 2.0 * (Q / (Cd * area)) ** 2


@accepts_quantities
def orifice_area(Cd: float, Q: float, dp: float, rho: float) -> float:
    """Orifice area (m^2) that passes ``Q`` at pressure drop ``dp``."""
    return abs(Q) / (Cd * math.sqrt(2.0 * abs(dp) / rho))


@accepts_quantities
def orifice_flow_laminar_turbulent(
    area: float,
    dp: float,
    rho: float,
    nu: float,
    hydraulic_diameter: float | None = None,
    Cd_turbulent: float = CD_SHARP,
    delta: float = DELTA_SHARP,
) -> float:
    """Orifice flow covering laminar and turbulent regimes (Wuest / Merritt).

    In the laminar regime ``Cd = delta sqrt(Re)``, which gives
    ``Q = delta^2 Dh A (2 dp / rho) / nu``. The turbulent value ``Cd_turbulent``
    applies once ``delta sqrt(Re) >= Cd_turbulent``. The two branches meet
    continuously at ``Re_t = (Cd_turbulent / delta)^2``.

    ``hydraulic_diameter`` defaults to that of a circle of the same area.
    """
    Dh = hydraulic_diameter if hydraulic_diameter is not None else math.sqrt(4.0 * area / math.pi)
    q_lam = delta**2 * Dh * area * (2.0 * abs(dp) / rho) / nu
    q_turb = Cd_turbulent * area * math.sqrt(2.0 * abs(dp) / rho)
    return _sgn(dp) * min(q_lam, q_turb)


def orifice_transition_reynolds(Cd_turbulent: float = CD_SHARP,
                                delta: float = DELTA_SHARP) -> float:
    """Reynolds number at which the laminar and turbulent orifice laws meet."""
    return (Cd_turbulent / delta) ** 2


# ---------------------------------------------------------------------------
# Flow coefficients
# ---------------------------------------------------------------------------


@accepts_quantities
def flow_from_cv(Cv: float, dp: float, sg: float = 1.0) -> float:
    """Liquid flow (m^3/s) through a valve of US flow coefficient ``Cv``.

    Definition: ``Q[gpm] = Cv sqrt(dp[psi] / SG)``.
    """
    return _sgn(dp) * Cv * math.sqrt(abs(dp) / psi / sg) * gpm


@accepts_quantities
def cv_from_flow(Q: float, dp: float, sg: float = 1.0) -> float:
    """US flow coefficient ``Cv`` (gpm/sqrt(psi)) from flow and pressure drop."""
    return abs(Q) / gpm / math.sqrt(abs(dp) / psi / sg)


@accepts_quantities
def pressure_drop_from_cv(Cv: float, Q: float, sg: float = 1.0) -> float:
    """Pressure drop (Pa) across a valve of coefficient ``Cv`` passing ``Q``."""
    return _sgn(Q) * sg * (Q / gpm / Cv) ** 2 * psi


@accepts_quantities
def flow_from_kv(Kv: float, dp: float, sg: float = 1.0) -> float:
    """Liquid flow (m^3/s) through a valve of metric coefficient ``Kv``.

    Definition: ``Q[m^3/h] = Kv sqrt(dp[bar] / SG)``.
    """
    return _sgn(dp) * Kv * math.sqrt(abs(dp) / bar / sg) * m3_h


@accepts_quantities
def kv_from_flow(Q: float, dp: float, sg: float = 1.0) -> float:
    """Metric flow coefficient ``Kv`` (m^3/h/sqrt(bar))."""
    return abs(Q) / m3_h / math.sqrt(abs(dp) / bar / sg)


def cv_to_kv(Cv: float) -> float:
    """Convert ``Cv`` to ``Kv`` (``Kv = 0.865 Cv``, exact from the unit definitions)."""
    return Cv * (gpm / m3_h) / math.sqrt(psi / bar)


def kv_to_cv(Kv: float) -> float:
    return Kv / cv_to_kv(1.0)


@accepts_quantities
def cv_from_orifice(Cd: float, area: float) -> float:
    """``Cv`` equivalent to an orifice of discharge coefficient ``Cd`` and ``area``.

    Uses water at ``RHO_WATER`` as the SG = 1 reference.
    """
    q = orifice_flow(Cd, area, psi, RHO_WATER)
    return q / gpm


__all__ = [
    "RHO_WATER", "CD_SHARP", "DELTA_SHARP", "orifice_flow", "orifice_pressure_drop",
    "orifice_area", "orifice_flow_laminar_turbulent", "orifice_transition_reynolds",
    "flow_from_cv", "cv_from_flow", "pressure_drop_from_cv", "flow_from_kv", "kv_from_flow",
    "cv_to_kv", "kv_to_cv", "cv_from_orifice",
]
