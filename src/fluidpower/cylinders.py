"""Hydraulic cylinders: force, speed, power, regeneration, loads, cushions, buckling.

Single-rod (differential) cylinders: cap end area ``Ap``, rod area ``Ar``,
annulus ``Ap - Ar``. Back pressure on the opposite side can be included.
Sources: Esposito Ch. 6 and 9; Manring & Fales Ch. 6; Euler and Johnson column
formulas (Shigley; ISO/TR 13327 uses the Euler approach for rod buckling).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .units import accepts_quantities

#: Effective length factor K for column end conditions (theoretical values).
END_CONDITIONS = {
    "fixed-free": 2.0,
    "pinned-pinned": 1.0,
    "fixed-pinned": 0.7,
    "fixed-fixed": 0.5,
}


@dataclass(frozen=True)
class Cylinder:
    """Single-rod double-acting cylinder.

    ``bore`` and ``rod`` diameters in m; ``stroke`` optional (m).
    """

    bore: float
    rod: float
    stroke: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.rod < self.bore:
            raise ValueError("rod diameter must be smaller than the bore")

    @property
    def cap_area(self) -> float:
        return math.pi * self.bore**2 / 4.0

    @property
    def rod_area(self) -> float:
        return math.pi * self.rod**2 / 4.0

    @property
    def annulus_area(self) -> float:
        return self.cap_area - self.rod_area

    @property
    def area_ratio(self) -> float:
        """Cap area / annulus area (phi)."""
        return self.cap_area / self.annulus_area

    # --- extension -----------------------------------------------------------
    def extend_force(self, p_cap: float, p_rod: float = 0.0) -> float:
        return p_cap * self.cap_area - p_rod * self.annulus_area

    def extend_pressure(self, force: float, p_rod: float = 0.0) -> float:
        return (force + p_rod * self.annulus_area) / self.cap_area

    def extend_speed(self, Q: float) -> float:
        return Q / self.cap_area

    def extend_return_flow(self, Q: float) -> float:
        """Flow leaving the rod end during extension."""
        return Q * self.annulus_area / self.cap_area

    # --- retraction ----------------------------------------------------------
    def retract_force(self, p_rod: float, p_cap: float = 0.0) -> float:
        return p_rod * self.annulus_area - p_cap * self.cap_area

    def retract_pressure(self, force: float, p_cap: float = 0.0) -> float:
        return (force + p_cap * self.cap_area) / self.annulus_area

    def retract_speed(self, Q: float) -> float:
        return Q / self.annulus_area

    def retract_return_flow(self, Q: float) -> float:
        """Flow leaving the cap end during retraction (larger than the supply)."""
        return Q * self.cap_area / self.annulus_area

    # --- regeneration ----------------------------------------------------------
    def regen_extend_speed(self, Q: float) -> float:
        """Regenerative extension: rod-end flow joins the pump flow, ``v = Q / Ar``."""
        return Q / self.rod_area

    def regen_extend_force(self, p: float) -> float:
        """Regenerative extension force ``p Ar`` (both sides at ``p``)."""
        return p * self.rod_area

    # --- power, time ---------------------------------------------------------
    def stroke_time(self, Q: float, extend: bool = True) -> float:
        if self.stroke is None:
            raise ValueError("stroke not set")
        v = self.extend_speed(Q) if extend else self.retract_speed(Q)
        return self.stroke / v

    def flow_for_speed(self, v: float, extend: bool = True) -> float:
        return v * (self.cap_area if extend else self.annulus_area)


@accepts_quantities
def bore_for_force(force: float, p: float, rod_ratio: float = 0.0) -> float:
    """Bore diameter producing ``force`` at pressure ``p`` on the cap end.

    ``rod_ratio`` = rod/bore; if non-zero the force is taken on the annulus.
    """
    return math.sqrt(4.0 * force / (math.pi * p * (1.0 - rod_ratio**2)))


@accepts_quantities
def intensifier(p_in: float, Q_in: float, area_ratio: float) -> tuple[float, float]:
    """Ideal pressure intensifier: returns (outlet pressure, outlet flow).

    ``area_ratio`` = low-pressure piston area / high-pressure piston area.
    """
    return p_in * area_ratio, Q_in / area_ratio


# ---------------------------------------------------------------------------
# Loads
# ---------------------------------------------------------------------------


@accepts_quantities
def load_force(mass: float, acceleration: float = 0.0, incline: float = 0.0,
               friction_coefficient: float = 0.0, g: float = 9.80665,
               external: float = 0.0) -> float:
    """Force needed to move a load along an incline.

    ``F = m a + m g sin(theta) + mu m g cos(theta) + F_ext``. ``incline`` in rad
    (0 horizontal, pi/2 vertical lift).
    """
    W = mass * g
    return (mass * acceleration + W * math.sin(incline)
            + friction_coefficient * W * math.cos(incline) + external)


@accepts_quantities
def lever_cylinder_force(load: float, load_arm: float, cylinder_arm: float,
                         angle: float = 0.0) -> float:
    """Cylinder force for a lever: moments about the pivot balance.

    ``F_cyl = F_load L_load / (L_cyl cos(phi))`` where ``phi`` is the angle
    between the cylinder axis and the normal to the lever arm. This covers
    Esposito's first-, second- and third-class lever cases by choosing the arms
    measured from the pivot.
    """
    return load * load_arm / (cylinder_arm * math.cos(angle))


@accepts_quantities
def cushion_pressure(mass: float, velocity: float, cushion_length: float, cap_area: float,
                     cushion_plunger_area: float, p_supply: float,
                     friction_force: float = 0.0, extend: bool = True) -> float:
    """Peak pressure in the cushion chamber during deceleration (Esposito Sec. 6.8).

    Constant deceleration ``a = v^2 / (2 L)`` over the cushion length; force
    balance on the piston with supply pressure on the cap side and the
    cushion pressure acting on the annulus minus the plunger::

        p_cush (Ap - Acush) = m a + p_supply Ap - F_friction

    For retraction the roles of the areas are given by the caller.
    """
    a = velocity**2 / (2.0 * cushion_length)
    return (mass * a + p_supply * cap_area - friction_force) / (cap_area - cushion_plunger_area)


# ---------------------------------------------------------------------------
# Buckling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BucklingResult:
    critical_load: float
    slenderness: float
    transition_slenderness: float
    method: str

    def safety_factor(self, load: float) -> float:
        return self.critical_load / load


@accepts_quantities
def rod_buckling(rod_diameter: float, length: float, E: float, yield_strength: float | None = None,
                 end_condition: str = "pinned-pinned", K: float | None = None) -> BucklingResult:
    """Critical buckling load of a cylinder rod treated as a solid column.

    ``length`` is the free buckling length, usually the fully extended pin
    to pin distance. Euler ``P = pi^2 E I / (K L)^2`` applies above the
    transition slenderness ``sqrt(2 pi^2 E / Sy)``; below it the Johnson
    parabola ``P = A Sy [1 - Sy (KL/r)^2 / (4 pi^2 E)]`` is used when
    ``yield_strength`` is given.

    This idealisation ignores the stiffer barrel and the clearances at the
    rod bushing and piston, so for long strokes compare with ISO/TR 13327
    or the manufacturer's charts.
    """
    if K is None:
        if end_condition not in END_CONDITIONS:
            raise ValueError(f"end_condition must be one of {sorted(END_CONDITIONS)}")
        K = END_CONDITIONS[end_condition]
    A = math.pi * rod_diameter**2 / 4.0
    I = math.pi * rod_diameter**4 / 64.0
    r = math.sqrt(I / A)
    sl = K * length / r
    if yield_strength is None:
        return BucklingResult(math.pi**2 * E * I / (K * length) ** 2, sl, 0.0, "euler")
    sl_t = math.sqrt(2.0 * math.pi**2 * E / yield_strength)
    if sl >= sl_t:
        P = math.pi**2 * E * I / (K * length) ** 2
        method = "euler"
    else:
        P = A * yield_strength * (1.0 - yield_strength * sl**2 / (4.0 * math.pi**2 * E))
        method = "johnson"
    return BucklingResult(P, sl, sl_t, method)


@accepts_quantities
def rod_diameter_for_buckling(load: float, length: float, E: float, safety_factor: float = 3.5,
                              end_condition: str = "pinned-pinned") -> float:
    """Minimum rod diameter by Euler with a safety factor on the critical load."""
    K = END_CONDITIONS[end_condition]
    I_req = safety_factor * load * (K * length) ** 2 / (math.pi**2 * E)
    return (64.0 * I_req / math.pi) ** 0.25


__all__ = [
    "END_CONDITIONS", "Cylinder", "bore_for_force", "intensifier", "load_force",
    "lever_cylinder_force", "cushion_pressure", "BucklingResult", "rod_buckling",
    "rod_diameter_for_buckling",
]
