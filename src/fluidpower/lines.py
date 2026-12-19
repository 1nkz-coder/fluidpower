"""Hydraulic lines: velocity, Reynolds number, friction, fittings and tube ratings.

* Darcy-Weisbach pressure loss with laminar ``f = 64/Re`` and the Colebrook
  equation (or the explicit Haaland / Swamee-Jain forms) for turbulent flow.
* Minor (fitting) losses ``dp = K rho v^2 / 2`` and equivalent length.
* Line sizing from a velocity limit; recommended velocities after Esposito.
* Tube burst and working pressure (Barlow, as used by Esposito Ch. 10) and the
  thick-wall Lame alternative.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from .units import accepts_quantities, ft

RE_LAMINAR = 2000.0
RE_TURBULENT = 4000.0

#: Typical absolute roughness (m). Drawn tubing is the usual hydraulic case.
ROUGHNESS = {
    "drawn tubing": 1.5e-6,
    "commercial steel": 4.6e-5,
    "galvanized iron": 1.5e-4,
    "cast iron": 2.6e-4,
    "hose": 1.5e-6,
}

#: Fitting loss coefficients K (velocity heads).
#: Values used in Esposito's worked examples (globe 10, gate 0.19, standard
#: elbow 0.9, 90 deg elbow 0.75, ball check 4.0) and standard pipe-fitting
#: tables (45 deg elbow 0.42, long sweep 0.60, close return 2.2, tee run 0.6,
#: tee branch 1.8). Manufacturer data should be preferred where available.
K_FITTINGS = {
    "globe valve, open": 10.0,
    "gate valve, open": 0.19,
    "ball check valve": 4.0,
    "standard elbow": 0.90,
    "90 deg elbow": 0.75,
    "long sweep elbow": 0.60,
    "45 deg elbow": 0.42,
    "close return bend": 2.2,
    "tee, run": 0.60,
    "tee, branch": 1.80,
    "sharp entrance": 0.5,
    "exit": 1.0,
}

#: Recommended maximum average velocity (m/s), Esposito *Fluid Power with
#: Applications*, Sec. 10.3: pump inlet lines 2-4 ft/s, pressure lines 7-20 ft/s.
VELOCITY_LIMITS = {
    "suction": (2 * ft, 4 * ft),
    "pressure": (7 * ft, 20 * ft),
}


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------


def circle_area(diameter: float) -> float:
    return math.pi * diameter**2 / 4.0


@accepts_quantities
def velocity(Q: float, diameter: float) -> float:
    """Average velocity (m/s) for flow ``Q`` in a round line."""
    return Q / circle_area(diameter)


@accepts_quantities
def reynolds(v: float, diameter: float, nu: float) -> float:
    """Reynolds number ``v D / nu``."""
    return abs(v) * diameter / nu


@accepts_quantities
def reynolds_from_flow(Q: float, diameter: float, nu: float) -> float:
    return reynolds(velocity(Q, diameter), diameter, nu)


@accepts_quantities
def diameter_for_velocity(Q: float, v: float) -> float:
    """Minimum inside diameter (m) that keeps the average velocity at or below ``v``."""
    return math.sqrt(4.0 * abs(Q) / (math.pi * v))


# ---------------------------------------------------------------------------
# Friction factor
# ---------------------------------------------------------------------------


def colebrook(Re: float, rel_roughness: float = 0.0) -> float:
    """Darcy friction factor from the Colebrook-White equation (solved exactly)."""
    if Re <= 0:
        raise ValueError("Re must be positive")

    def g(x: float) -> float:  # x = 1/sqrt(f)
        return x + 2.0 * math.log10(rel_roughness / 3.7 + 2.51 * x / Re)

    x = brentq(g, 0.5, 50.0, xtol=1e-14)
    return 1.0 / x**2


def haaland(Re: float, rel_roughness: float = 0.0) -> float:
    """Haaland (1983) explicit approximation to Colebrook (within ~2 %)."""
    return (-1.8 * math.log10((rel_roughness / 3.7) ** 1.11 + 6.9 / Re)) ** -2


def swamee_jain(Re: float, rel_roughness: float = 0.0) -> float:
    """Swamee-Jain (1976) explicit approximation to Colebrook."""
    return 0.25 / math.log10(rel_roughness / 3.7 + 5.74 / Re**0.9) ** 2


def blasius(Re: float) -> float:
    """Blasius smooth-pipe law ``0.316 Re^-0.25`` (4e3 < Re < 1e5)."""
    return 0.3164 * Re**-0.25


def friction_factor(Re: float, rel_roughness: float = 0.0, method: str = "colebrook") -> float:
    """Darcy friction factor for any Reynolds number.

    Laminar (``Re <= 2000``): ``64/Re``. Turbulent (``Re >= 4000``): Colebrook
    (or ``method="haaland"`` / ``"swamee-jain"``). In between, the factor is
    interpolated linearly between the two branches, a common engineering
    convention for the transition region, where real flow is unpredictable.
    """
    funcs = {"colebrook": colebrook, "haaland": haaland, "swamee-jain": swamee_jain}
    if method not in funcs:
        raise ValueError(f"method must be one of {sorted(funcs)}")
    if Re <= 0:
        raise ValueError("Re must be positive")
    if Re <= RE_LAMINAR:
        return 64.0 / Re
    turb = funcs[method]
    if Re >= RE_TURBULENT:
        return turb(Re, rel_roughness)
    f_lam = 64.0 / RE_LAMINAR
    f_turb = turb(RE_TURBULENT, rel_roughness)
    w = (Re - RE_LAMINAR) / (RE_TURBULENT - RE_LAMINAR)
    return (1 - w) * f_lam + w * f_turb


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


@accepts_quantities
def darcy_pressure_drop(f: float, length: float, diameter: float, v: float, rho: float) -> float:
    """Darcy-Weisbach loss ``f (L/D) rho v^2 / 2`` (Pa)."""
    return f * length / diameter * rho * v * abs(v) / 2.0


@accepts_quantities
def line_pressure_drop(Q: float, diameter: float, length: float, rho: float, nu: float,
                       roughness: float = 0.0, K: float = 0.0,
                       method: str = "colebrook") -> float:
    """Pressure loss (Pa) in a straight line plus fittings of total coefficient ``K``."""
    v = velocity(Q, diameter)
    Re = reynolds(v, diameter, nu)
    if Re == 0:
        return 0.0
    f = friction_factor(Re, roughness / diameter, method)
    return darcy_pressure_drop(f, length, diameter, v, rho) + fitting_pressure_drop(K, v, rho)


@accepts_quantities
def fitting_pressure_drop(K: float, v: float, rho: float) -> float:
    """Minor loss ``K rho v^2 / 2`` (Pa)."""
    return K * rho * v * abs(v) / 2.0


@accepts_quantities
def equivalent_length(K: float, diameter: float, f: float) -> float:
    """Length of straight line with the same loss as a fitting: ``K D / f``."""
    return K * diameter / f


def sudden_expansion_K(d_small: float, d_large: float) -> float:
    """Borda-Carnot loss of a sudden expansion, referred to the small-line velocity."""
    return (1.0 - (d_small / d_large) ** 2) ** 2


_CONTRACTION = np.array(
    [[0.0, 0.5], [0.1, 0.46], [0.2, 0.45], [0.3, 0.42], [0.4, 0.40], [0.5, 0.36],
     [0.6, 0.28], [0.7, 0.19], [0.8, 0.10], [0.9, 0.04], [1.0, 0.0]]
)


def sudden_contraction_K(d_small: float, d_large: float) -> float:
    """Loss of a sudden contraction, referred to the small-line velocity (tabulated)."""
    r = d_small / d_large
    return float(np.interp(r, _CONTRACTION[:, 0], _CONTRACTION[:, 1]))


@accepts_quantities
def head(dp: float, rho: float, g: float = 9.80665) -> float:
    """Pressure expressed as head of liquid (m)."""
    return dp / (rho * g)


# ---------------------------------------------------------------------------
# Tube and hose ratings
# ---------------------------------------------------------------------------


@accepts_quantities
def burst_pressure(wall_thickness: float, tensile_strength: float, diameter: float) -> float:
    """Barlow burst pressure ``2 t S / D``.

    Esposito uses the inside diameter for ``D``; using the outside diameter
    gives a lower, more conservative value.
    """
    return 2.0 * wall_thickness * tensile_strength / diameter


@accepts_quantities
def working_pressure(wall_thickness: float, tensile_strength: float, diameter: float,
                     safety_factor: float = 4.0) -> float:
    """Working pressure = burst pressure / safety factor (Esposito uses 4 to 8)."""
    return burst_pressure(wall_thickness, tensile_strength, diameter) / safety_factor


@accepts_quantities
def lame_burst_pressure(inner_diameter: float, outer_diameter: float,
                        strength: float) -> float:
    """Pressure at which the Lame hoop stress at the bore reaches ``strength``.

    ``p = S (ro^2 - ri^2) / (ro^2 + ri^2)`` (open-ended thick cylinder).
    """
    ri, ro = inner_diameter / 2, outer_diameter / 2
    return strength * (ro**2 - ri**2) / (ro**2 + ri**2)


@accepts_quantities
def wall_thickness_for_pressure(p: float, tensile_strength: float, inner_diameter: float,
                                safety_factor: float = 4.0) -> float:
    """Barlow wall thickness (inside-diameter form) for working pressure ``p``."""
    return p * safety_factor * inner_diameter / (2.0 * tensile_strength)


__all__ = [
    "RE_LAMINAR", "RE_TURBULENT", "ROUGHNESS", "K_FITTINGS", "VELOCITY_LIMITS",
    "circle_area", "velocity", "reynolds", "reynolds_from_flow", "diameter_for_velocity",
    "colebrook", "haaland", "swamee_jain", "blasius", "friction_factor",
    "darcy_pressure_drop", "line_pressure_drop", "fitting_pressure_drop", "equivalent_length",
    "sudden_expansion_K", "sudden_contraction_K", "head", "burst_pressure",
    "working_pressure", "lame_burst_pressure", "wall_thickness_for_pressure",
]
