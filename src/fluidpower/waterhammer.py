"""Pressure transients in lines: wave speed, Joukowsky surge, method of characteristics.

* Wave speed in an elastic pipe (Korteweg): ``a = sqrt((K/rho) / (1 + c1 K D / (E e)))``.
* Joukowsky pressure rise for a velocity change faster than ``2L/a``:
  ``dp = rho a dv``.
* Slow closure estimate (Michaud): ``dp = 2 rho L dv / t_c``.
* Method of characteristics for a reservoir - pipe - valve system
  (Wylie & Streeter, *Fluid Transients in Systems*, Ch. 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .units import accepts_quantities


@accepts_quantities
def wave_speed(K: float, rho: float, diameter: float = 0.0, wall_thickness: float = 1.0,
               E: float = math.inf, c1: float = 1.0) -> float:
    """Pressure wave speed (m/s) in a liquid-filled elastic pipe.

    ``K`` liquid (effective) bulk modulus, ``E`` pipe Young's modulus,
    ``c1`` restraint factor (1 for a thin pipe with expansion joints;
    ``1 - nu/2`` anchored at one end; ``1 - nu^2`` anchored throughout).
    With ``E = inf`` this is the speed of sound in the liquid, ``sqrt(K/rho)``.
    """
    if math.isinf(E):
        return math.sqrt(K / rho)
    return math.sqrt((K / rho) / (1.0 + c1 * K * diameter / (E * wall_thickness)))


@accepts_quantities
def joukowsky(rho: float, a: float, dv: float) -> float:
    """Pressure rise ``rho a dv`` for a sudden velocity change (Pa)."""
    return rho * a * dv


@accepts_quantities
def critical_time(length: float, a: float) -> float:
    """Wave round-trip time ``2 L / a``; closures faster than this give full Joukowsky."""
    return 2.0 * length / a


@accepts_quantities
def surge_pressure(rho: float, a: float, length: float, dv: float, closure_time: float) -> float:
    """Peak surge: Joukowsky if ``t_c <= 2L/a``, else Michaud ``2 rho L dv / t_c``."""
    tc = critical_time(length, a)
    if closure_time <= tc:
        return joukowsky(rho, a, dv)
    return 2.0 * rho * length * dv / closure_time


@dataclass
class MOCResult:
    t: np.ndarray
    p_valve: np.ndarray
    Q_valve: np.ndarray
    p_mid: np.ndarray
    x: np.ndarray
    p_envelope_max: np.ndarray
    p_envelope_min: np.ndarray


def moc_reservoir_pipe_valve(
    *,
    length: float,
    diameter: float,
    a: float,
    rho: float,
    p_reservoir: float,
    Q0: float,
    t_end: float,
    tau: Callable[[float], float],
    friction_factor: float = 0.0,
    p_out: float = 0.0,
    n_reaches: int = 20,
    p_vapour: float | None = None,
) -> MOCResult:
    """Method of characteristics for a reservoir feeding a pipe closed by a valve.

    ``tau(t)`` is the relative valve opening (1 at the initial steady flow
    ``Q0``, 0 closed). The valve is an orifice discharging to ``p_out``:
    ``Q = tau Q0 sqrt((p - p_out)/(p0_valve - p_out))``. Steady initial
    state includes friction. Elevation is ignored (horizontal pipe);
    pressures gauge. If ``p_vapour`` is given, pressure is floored there
    (a crude column-separation guard, not a cavity model).
    """
    A = math.pi * diameter**2 / 4.0
    N = n_reaches
    dx = length / N
    dt = dx / a
    B = rho * a / A
    R = friction_factor * rho * dx / (2.0 * diameter * A**2)

    x = np.linspace(0.0, length, N + 1)
    Q = np.full(N + 1, Q0)
    p = p_reservoir - R * Q0 * abs(Q0) * np.arange(N + 1)
    p0_valve = p[-1]
    if p0_valve <= p_out:
        raise ValueError("initial valve pressure must exceed p_out")
    Cv0 = Q0 / math.sqrt(p0_valve - p_out)

    nt = int(math.ceil(t_end / dt))
    t = np.arange(nt + 1) * dt
    pv = np.empty(nt + 1)
    qv = np.empty(nt + 1)
    pm = np.empty(nt + 1)
    pv[0], qv[0], pm[0] = p[-1], Q[-1], p[N // 2]
    pmax = p.copy()
    pmin = p.copy()

    for k in range(1, nt + 1):
        Cp = p[:-1] + B * Q[:-1] - R * Q[:-1] * np.abs(Q[:-1])  # from left neighbour
        Cm = p[1:] - B * Q[1:] + R * Q[1:] * np.abs(Q[1:])  # from right neighbour
        pn = np.empty_like(p)
        Qn = np.empty_like(Q)
        pn[1:-1] = 0.5 * (Cp[:-1] + Cm[1:])
        Qn[1:-1] = (Cp[:-1] - Cm[1:]) / (2.0 * B)
        # upstream reservoir
        pn[0] = p_reservoir
        Qn[0] = (p_reservoir - Cm[0]) / B
        # downstream valve: Q = Cv tau sqrt(p - p_out), p = Cp - B Q
        cp = Cp[-1]
        kv = Cv0 * max(tau(t[k]), 0.0)
        if kv == 0.0:
            Qn[-1] = 0.0
        else:
            h = cp - p_out
            s = 1.0 if h >= 0 else -1.0
            Qn[-1] = s * (-B * kv**2 + math.sqrt(B**2 * kv**4 + 4.0 * kv**2 * abs(h))) / 2.0
        pn[-1] = cp - B * Qn[-1]
        if p_vapour is not None:
            pn = np.maximum(pn, p_vapour)
        p, Q = pn, Qn
        pv[k], qv[k], pm[k] = p[-1], Q[-1], p[N // 2]
        np.maximum(pmax, p, out=pmax)
        np.minimum(pmin, p, out=pmin)

    return MOCResult(t, pv, qv, pm, x, pmax, pmin)


__all__ = [
    "wave_speed", "joukowsky", "critical_time", "surge_pressure", "MOCResult",
    "moc_reservoir_pipe_valve",
]
