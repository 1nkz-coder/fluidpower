"""Valves: pressure relief, spool valves and their coefficients, flow forces.

* Direct-acting relief valve spring sizing (Esposito Sec. 8.4 and 9.x).
* Four-way spool valve flow equations and the valve coefficients Kq, Kc, Kp
  of Merritt (1967, Ch. 5): critically centred (zero lap) and open centre
  (underlapped), with Merritt's null leakage result for radial clearance.
* Steady and transient flow forces on a spool (von Mises jet angle 69 deg).
* Ideal pressure-compensated flow control valve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .units import accepts_quantities

JET_ANGLE = math.radians(69.0)


# ---------------------------------------------------------------------------
# Relief valves
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReliefValve:
    """Direct-acting poppet relief valve.

    ``area`` poppet area exposed to pressure, ``k`` spring rate,
    ``preload_compression`` initial spring compression, ``max_lift`` poppet
    travel to full flow.
    """

    area: float
    k: float
    preload_compression: float
    max_lift: float

    @property
    def cracking_pressure(self) -> float:
        return self.k * self.preload_compression / self.area

    @property
    def full_flow_pressure(self) -> float:
        return self.k * (self.preload_compression + self.max_lift) / self.area

    @property
    def pressure_override(self) -> float:
        return self.full_flow_pressure - self.cracking_pressure

    @classmethod
    def design(cls, area: float, cracking_pressure: float, full_flow_pressure: float,
               max_lift: float) -> "ReliefValve":
        """Spring rate and preload that give the two pressures (Esposito Ex. 9-3)."""
        F_c = cracking_pressure * area
        F_f = full_flow_pressure * area
        k = (F_f - F_c) / max_lift
        return cls(area, k, F_c / k, max_lift)


@accepts_quantities
def relief_power_loss(p: float, Q: float) -> float:
    """Power converted to heat when flow ``Q`` passes a relief valve at ``p`` (W)."""
    return p * Q


# ---------------------------------------------------------------------------
# Four-way spool valve
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValveCoefficients:
    Kq: float  # flow gain dQ/dx (m^2/s)
    Kc: float  # flow-pressure coefficient -dQ/dpL (m^5/(N s))
    Kp: float  # pressure sensitivity dpL/dx = Kq/Kc (Pa/m)


@dataclass(frozen=True)
class SpoolValve:
    """Matched, symmetric four-way spool valve with rectangular ports.

    ``w`` area gradient (port width, m), ``ps`` supply pressure (Pa, return at
    zero), ``rho`` density, ``Cd`` discharge coefficient, ``underlap`` U (m)
    for open-centre valves (0 for critically centred), ``radial_clearance``
    for Merritt's null leakage estimate, ``mu`` viscosity (needed with
    clearance).
    """

    w: float
    ps: float
    rho: float
    Cd: float = 0.61
    underlap: float = 0.0
    radial_clearance: float = 0.0
    mu: float = 0.0

    def _k(self) -> float:
        return self.Cd * self.w / math.sqrt(self.rho)

    def load_flow(self, x: float, pL: float) -> float:
        """Load flow ``Q_L`` (m^3/s) for spool position ``x`` and load pressure ``pL``.

        Critically centred: ``Q_L = Cd w x sqrt((ps - sgn(x) pL)/rho)`` (Merritt
        Eq. 5-29). With underlap the four orifices are summed with the
        cylinder ports at ``p1 = (ps + pL)/2`` and ``p2 = (ps - pL)/2``.
        """
        k = self._k()
        if self.underlap == 0.0:
            s = 1.0 if x >= 0 else -1.0
            arg = self.ps - s * pL
            if arg <= 0:
                raise ValueError("load pressure exceeds supply")
            return k * x * math.sqrt(arg)
        U = self.underlap
        p1 = (self.ps + pL) / 2.0  # matched valve: p1 + p2 = ps

        def flow(opening: float, dp: float) -> float:
            a = max(opening, 0.0)
            return k * a * math.copysign(math.sqrt(2.0 * abs(dp)), dp)

        q1 = flow(U + x, self.ps - p1)  # supply -> port 1
        q4 = flow(U - x, p1)  # port 1 -> tank
        return q1 - q4

    def coefficients(self, x: float, pL: float) -> ValveCoefficients:
        """Kq, Kc and Kp at an operating point (analytical, critically centred).

        ``Kq = Cd w sqrt((ps - pL)/rho)``, ``Kc = Cd w x sqrt((ps - pL)/rho) / (2 (ps - pL))``
        for ``x > 0`` (Merritt Eqs. 5-31 to 5-33). Underlapped valves are
        differentiated numerically.
        """
        if self.underlap == 0.0 and x != 0.0:
            s = 1.0 if x > 0 else -1.0
            d = self.ps - s * pL
            Kq = self._k() * math.sqrt(d)
            Kc = self._k() * abs(x) * math.sqrt(d) / (2.0 * d)
            return ValveCoefficients(Kq, Kc, Kq / Kc)
        if self.underlap == 0.0 and x == 0.0:
            return self.null_coefficients()
        hx = max(abs(self.underlap), 1e-9) * 1e-6
        hp = self.ps * 1e-6
        Kq = (self.load_flow(x + hx, pL) - self.load_flow(x - hx, pL)) / (2 * hx)
        Kc = -(self.load_flow(x, pL + hp) - self.load_flow(x, pL - hp)) / (2 * hp)
        return ValveCoefficients(Kq, Kc, Kq / Kc)

    def null_coefficients(self) -> ValveCoefficients:
        """Coefficients at null (``x = 0``, ``pL = 0``).

        Ideal critically centred (Merritt Eq. 5-34 to 5-36):
        ``Kq0 = Cd w sqrt(ps/rho)``, ``Kc0 = 0``. With radial clearance ``rc``,
        Merritt Eq. 5-46: ``Kc0 = pi w rc^2 / (32 mu)``.
        Open centre (Merritt Eqs. 5-60 to 5-62): ``Kq0 = 2 Cd w sqrt(ps/rho)``,
        ``Kc0 = Cd w U sqrt(ps/rho) / ps``, ``Kp0 = 2 ps / U``.
        """
        k = self._k()
        if self.underlap > 0.0:
            Kq0 = 2.0 * k * math.sqrt(self.ps)
            Kc0 = k * self.underlap * math.sqrt(self.ps) / self.ps
            return ValveCoefficients(Kq0, Kc0, Kq0 / Kc0)
        Kq0 = k * math.sqrt(self.ps)
        if self.radial_clearance > 0.0 and self.mu > 0.0:
            Kc0 = math.pi * self.w * self.radial_clearance**2 / (32.0 * self.mu)
            return ValveCoefficients(Kq0, Kc0, Kq0 / Kc0)
        return ValveCoefficients(Kq0, 0.0, math.inf)

    def max_load_power_point(self) -> float:
        """Load pressure giving maximum load power for a critically centred valve: ``2 ps / 3``."""
        return 2.0 * self.ps / 3.0


# ---------------------------------------------------------------------------
# Flow forces
# ---------------------------------------------------------------------------


@accepts_quantities
def steady_flow_force(Cd: float, w: float, x: float, dp: float, Cv: float = 0.98,
                      jet_angle: float = JET_ANGLE) -> float:
    """Steady axial flow force on a spool, tending to close the port.

    ``F = 2 Cd Cv w x dp cos(theta)`` (Merritt Eq. 5-17), equal to the jet
    momentum flux ``rho Q v cos(theta)``.
    """
    return 2.0 * Cd * Cv * w * x * dp * math.cos(jet_angle)


@accepts_quantities
def flow_force_stiffness(Cd: float, w: float, dp: float, Cv: float = 0.98,
                         jet_angle: float = JET_ANGLE) -> float:
    """Equivalent spring rate of the steady flow force, ``dF/dx`` (N/m)."""
    return 2.0 * Cd * Cv * w * dp * math.cos(jet_angle)


@accepts_quantities
def transient_flow_force(rho: float, damping_length: float, dQdt: float) -> float:
    """Transient flow force ``rho L dQ/dt`` from fluid acceleration in the chamber."""
    return rho * damping_length * dQdt


@accepts_quantities
def jet_momentum_force(rho: float, Q: float, v: float, jet_angle: float = JET_ANGLE) -> float:
    """Axial momentum flux of a jet, ``rho Q v cos(theta)``."""
    return rho * Q * v * math.cos(jet_angle)


# ---------------------------------------------------------------------------
# Flow control
# ---------------------------------------------------------------------------


@accepts_quantities
def compensated_flow(area: float, rho: float, dp_compensator: float, p_in: float,
                     p_out: float, Cd: float = 0.61) -> float:
    """Ideal pressure-compensated flow control valve.

    The compensator holds ``dp_compensator`` across the metering orifice, so
    flow is constant while ``p_in - p_out >= dp_compensator``; below that the
    compensator is wide open and the orifice sees the full drop.
    """
    dp = min(p_in - p_out, dp_compensator)
    if dp <= 0:
        return 0.0
    return Cd * area * math.sqrt(2.0 * dp / rho)


__all__ = [
    "JET_ANGLE", "ReliefValve", "relief_power_loss", "ValveCoefficients", "SpoolValve",
    "steady_flow_force", "flow_force_stiffness", "transient_flow_force", "jet_momentum_force",
    "compensated_flow",
]
