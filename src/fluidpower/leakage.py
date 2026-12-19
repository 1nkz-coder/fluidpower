"""Laminar flow through clearances: leakage paths in pumps, valves and cylinders.

All formulas are exact solutions of the Navier-Stokes equations for fully
developed laminar flow of a Newtonian liquid (Merritt 1967, Ch. 3; Manring &
Fales 2020, Ch. 2; White, *Viscous Fluid Flow*).

``dp`` is the pressure drop along the flow length ``L``; ``U`` is the sliding
velocity of one wall in the direction of positive flow (shear or Couette flow).
"""

from __future__ import annotations

import math

from .units import accepts_quantities


@accepts_quantities
def plates_flow(width: float, gap: float, length: float, dp: float, mu: float,
                U: float = 0.0) -> float:
    """Flow between parallel plates: ``w h^3 dp / (12 mu L) + U w h / 2``."""
    return width * gap**3 * dp / (12.0 * mu * length) + U * width * gap / 2.0


@accepts_quantities
def annulus_flow(diameter: float, clearance: float, length: float, dp: float, mu: float,
                 eccentricity: float = 0.0, U: float = 0.0) -> float:
    """Leakage through a narrow annulus (piston in bore, spool land).

    ``Q = pi D c^3 dp / (12 mu L) (1 + 1.5 eps^2) + pi D c U / 2``

    ``diameter`` is the mean diameter, ``clearance`` the radial clearance and
    ``eccentricity`` the offset divided by the radial clearance (0 to 1). Fully
    eccentric leakage is 2.5 times concentric. Valid for ``c << D``.
    """
    if not 0.0 <= eccentricity <= 1.0:
        raise ValueError("eccentricity ratio must be between 0 and 1")
    return (math.pi * diameter * clearance**3 * dp / (12.0 * mu * length)
            * (1.0 + 1.5 * eccentricity**2) + math.pi * diameter * clearance * U / 2.0)


@accepts_quantities
def annulus_flow_exact(inner_radius: float, outer_radius: float, length: float, dp: float,
                       mu: float) -> float:
    """Exact pressure-driven flow through a concentric annulus of any gap.

    ``Q = pi dp / (8 mu L) [ro^4 - ri^4 - (ro^2 - ri^2)^2 / ln(ro/ri)]``
    """
    ri, ro = inner_radius, outer_radius
    return math.pi * dp / (8.0 * mu * length) * (
        ro**4 - ri**4 - (ro**2 - ri**2) ** 2 / math.log(ro / ri)
    )


@accepts_quantities
def capillary_flow(diameter: float, length: float, dp: float, mu: float) -> float:
    """Hagen-Poiseuille flow in a round tube: ``pi d^4 dp / (128 mu L)``."""
    return math.pi * diameter**4 * dp / (128.0 * mu * length)


@accepts_quantities
def radial_disc_flow(inner_radius: float, outer_radius: float, gap: float, dp: float,
                     mu: float) -> float:
    """Radial outflow between parallel discs (valve plate, poppet seat land).

    ``Q = pi h^3 dp / (6 mu ln(ro/ri))``
    """
    return math.pi * gap**3 * dp / (6.0 * mu * math.log(outer_radius / inner_radius))


@accepts_quantities
def viscous_drag_force(area: float, gap: float, U: float, mu: float) -> float:
    """Couette drag (N) on a surface of ``area`` sliding at ``U`` over a film ``gap``.

    ``F = mu U A / h``. Used for piston, spool and slipper friction.
    """
    return mu * U * area / gap


__all__ = [
    "plates_flow", "annulus_flow", "annulus_flow_exact", "capillary_flow",
    "radial_disc_flow", "viscous_drag_force",
]
