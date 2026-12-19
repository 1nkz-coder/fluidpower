"""Dynamics of hydraulic actuators and valve-controlled systems.

* Hydraulic capacitance and the pressure-rise equation ``dp/dt = beta/V (Q - dV/dt)``.
* Hydraulic stiffness and natural frequency of cylinders and motors
  (Merritt 1967, Sec. 6-2; Manring & Fales 2020, Ch. 7).
* The linearised valve-controlled actuator (Merritt Eqs. 6-10 to 6-21),
  as transfer-function polynomials and as a state-space model.
* A nonlinear time-domain simulation of a four-way valve driving a
  single-rod cylinder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .units import accepts_quantities

# ---------------------------------------------------------------------------
# Capacitance and stiffness
# ---------------------------------------------------------------------------


@accepts_quantities
def hydraulic_capacitance(volume: float, beta: float) -> float:
    """Hydraulic capacitance ``V / beta`` (m^3/Pa)."""
    return volume / beta


@accepts_quantities
def pressure_rate(beta: float, volume: float, Q_in: float, dVdt: float = 0.0) -> float:
    """Pressure rise rate in a control volume: ``beta/V (Q_in - dV/dt)`` (Pa/s)."""
    return beta / volume * (Q_in - dVdt)


@accepts_quantities
def cylinder_stiffness(A1: float, A2: float, V1: float, V2: float, beta: float) -> float:
    """Hydraulic spring rate of a cylinder with both chambers trapped (N/m).

    ``k = beta (A1^2/V1 + A2^2/V2)``
    """
    return beta * (A1**2 / V1 + A2**2 / V2)


@dataclass(frozen=True)
class CylinderStiffness:
    """Stiffness and natural frequency of a single-rod cylinder over its stroke.

    ``V01`` and ``V02`` are dead volumes (lines, ports) on the cap and rod
    sides at ``x = 0`` (fully retracted).
    """

    A1: float
    A2: float
    stroke: float
    beta: float
    V01: float = 0.0
    V02: float = 0.0

    def volumes(self, x: float) -> tuple[float, float]:
        return self.V01 + self.A1 * x, self.V02 + self.A2 * (self.stroke - x)

    def stiffness(self, x: float) -> float:
        V1, V2 = self.volumes(x)
        return cylinder_stiffness(self.A1, self.A2, V1, V2, self.beta)

    def natural_frequency(self, x: float, mass: float) -> float:
        """Undamped natural frequency (rad/s) at position ``x`` with moving ``mass``."""
        return math.sqrt(self.stiffness(x) / mass)

    def position_of_minimum(self) -> float:
        """Position of minimum stiffness: ``A1^1.5 / V1 = A2^1.5 / V2``."""
        a1, a2 = self.A1**1.5, self.A2**1.5
        x = (a1 * (self.V02 + self.A2 * self.stroke) - a2 * self.V01) / (
            a1 * self.A2 + a2 * self.A1
        )
        return min(max(x, 0.0), self.stroke)

    def minimum_natural_frequency(self, mass: float) -> float:
        return self.natural_frequency(self.position_of_minimum(), mass)


@accepts_quantities
def symmetric_cylinder_natural_frequency(area: float, total_volume: float, beta: float,
                                         mass: float) -> float:
    """Merritt's ``omega_h = sqrt(4 beta A^2 / (Vt M))`` for a centred double-rod cylinder."""
    return math.sqrt(4.0 * beta * area**2 / (total_volume * mass))


@accepts_quantities
def motor_natural_frequency(displacement: float, total_volume: float, beta: float,
                            inertia: float) -> float:
    """``omega_h = sqrt(4 beta Dm^2 / (Vt J))`` with ``Dm = V/(2 pi)`` (rad/s).

    ``displacement`` per revolution; ``total_volume`` both motor lines and chambers.
    """
    Dm = displacement / (2.0 * math.pi)
    return math.sqrt(4.0 * beta * Dm**2 / (total_volume * inertia))


@accepts_quantities
def hydraulic_damping_ratio(Kce: float, area: float, beta: float, mass: float,
                            total_volume: float, Bp: float = 0.0) -> float:
    """Merritt Eq. 6-20: ``zeta = Kce/A sqrt(beta M / Vt) + Bp/(4A) sqrt(Vt/(beta M))``."""
    return (Kce / area * math.sqrt(beta * mass / total_volume)
            + Bp / (4.0 * area) * math.sqrt(total_volume / (beta * mass)))


def max_acceleration_frequency(natural_frequency: float, factor: float = 4.0) -> float:
    """Rule of thumb: motion profile frequency should be below ``omega_n / factor``."""
    return natural_frequency / factor


# ---------------------------------------------------------------------------
# Linearised valve-controlled actuator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValveActuatorLinear:
    """Merritt's linear model of a symmetric valve-controlled actuator.

    Equations (Laplace domain)::

        Q_L = Kq xv - Kc pL
        Q_L = A s x + Ctp pL + Vt/(4 beta) s pL
        A pL = M s^2 x + Bp s x + K x + F_L

    ``Kce = Kc + Ctp``. All quantities SI.
    """

    Kq: float
    Kc: float
    A: float
    Vt: float
    beta: float
    M: float
    Bp: float = 0.0
    K: float = 0.0
    Ctp: float = 0.0

    @property
    def Kce(self) -> float:
        return self.Kc + self.Ctp

    def denominator(self) -> np.ndarray:
        """Characteristic polynomial (descending powers of s), divided by ``A^2``.

        From the equations above:
        ``(M s^2 + Bp s + K)(Kce + Vt s / (4 beta)) + A^2 s``.
        """
        c = self.Vt / (4.0 * self.beta)
        mech = np.array([self.M, self.Bp, self.K])
        flow = np.array([c, self.Kce])
        return (np.polymul(mech, flow) + np.array([0.0, 0.0, self.A**2, 0.0])) / self.A**2

    def tf_position(self) -> tuple[np.ndarray, np.ndarray]:
        """``X(s)/Xv(s)`` as (numerator, denominator)."""
        return np.array([self.Kq / self.A]), self.denominator()

    def tf_load(self) -> tuple[np.ndarray, np.ndarray]:
        """``X(s)/F_L(s)`` (compliance), as (numerator, denominator)."""
        c = self.Vt / (4.0 * self.beta)
        return -np.array([c, self.Kce]) / self.A**2, self.denominator()

    @property
    def natural_frequency(self) -> float:
        """Hydraulic natural frequency ``sqrt(4 beta A^2 / (Vt M))`` (K = 0)."""
        return symmetric_cylinder_natural_frequency(self.A, self.Vt, self.beta, self.M)

    @property
    def damping_ratio(self) -> float:
        return hydraulic_damping_ratio(self.Kce, self.A, self.beta, self.M, self.Vt, self.Bp)

    @property
    def velocity_gain(self) -> float:
        """Steady velocity per unit spool displacement ``Kq/A`` (K = 0)."""
        return self.Kq / self.A

    def state_space(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """State-space matrices with state ``[x, v, pL]`` and inputs ``[xv, F_L]``."""
        c = self.Vt / (4.0 * self.beta)
        Am = np.array([
            [0.0, 1.0, 0.0],
            [-self.K / self.M, -self.Bp / self.M, self.A / self.M],
            [0.0, -self.A / c, -self.Kce / c],
        ])
        Bm = np.array([[0.0, 0.0], [0.0, -1.0 / self.M], [self.Kq / c, 0.0]])
        Cm = np.eye(3)
        Dm = np.zeros((3, 2))
        return Am, Bm, Cm, Dm

    def frequency_response(self, omega: np.ndarray) -> np.ndarray:
        """Complex ``X/Xv`` at angular frequencies ``omega``."""
        num, den = self.tf_position()
        s = 1j * np.asarray(omega)
        return np.polyval(num, s) / np.polyval(den, s)


# ---------------------------------------------------------------------------
# Nonlinear simulation
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    p1: np.ndarray
    p2: np.ndarray


def simulate_valve_cylinder(
    *,
    A1: float,
    A2: float,
    stroke: float,
    mass: float,
    ps: float,
    w: float,
    rho: float,
    beta: float,
    spool: Callable[[float], float],
    t_end: float,
    pt: float = 0.0,
    Cd: float = 0.61,
    V01: float = 1e-5,
    V02: float = 1e-5,
    B: float = 0.0,
    load: Callable[[float], float] | None = None,
    x0: float = 0.0,
    p10: float | None = None,
    p20: float | None = None,
    leakage: float = 0.0,
    max_step: float | None = None,
    n_out: int = 1001,
) -> SimulationResult:
    """Simulate a critically centred four-way valve and a single-rod cylinder.

    States ``x, v, p1, p2``. ``spool(t)`` returns spool position (m, positive
    opens P to the cap side). ``load(t)`` is an external force opposing
    extension. ``leakage`` is a laminar cross-piston coefficient (m^3/(s Pa)).
    Hard end stops at 0 and ``stroke``. Pressures are gauge; ``pt`` tank.
    """
    from scipy.integrate import solve_ivp

    load_f = load if load is not None else (lambda t: 0.0)
    k = Cd * w * math.sqrt(2.0 / rho)

    def q(area: float, pu: float, pd: float) -> float:
        dp = pu - pd
        return k * area * math.copysign(math.sqrt(abs(dp)), dp)

    def rhs(t: float, y: np.ndarray) -> list[float]:
        x, v, p1, p2 = y
        xv = spool(t)
        if xv >= 0:
            Q1 = q(xv, ps, p1)
            Q2 = q(xv, p2, pt)
        else:
            Q1 = -q(-xv, p1, pt)
            Q2 = -q(-xv, ps, p2)
        Ql = leakage * (p1 - p2)
        F = p1 * A1 - p2 * A2 - B * v - load_f(t)
        a = F / mass
        if (x <= 0.0 and a < 0 and v <= 0) or (x >= stroke and a > 0 and v >= 0):
            a = 0.0
            v = 0.0
        V1 = V01 + A1 * x
        V2 = V02 + A2 * (stroke - x)
        dp1 = beta / V1 * (Q1 - Ql - A1 * v)
        dp2 = beta / V2 * (Ql + A2 * v - Q2)
        return [v, a, dp1, dp2]

    p10 = ps / 2 if p10 is None else p10
    p20 = p10 * A1 / A2 if p20 is None else p20
    t_eval = np.linspace(0.0, t_end, n_out)
    sol = solve_ivp(rhs, (0.0, t_end), [x0, 0.0, p10, p20], method="LSODA", t_eval=t_eval,
                    rtol=1e-8, atol=[1e-12, 1e-10, 1.0, 1.0],
                    max_step=max_step if max_step is not None else t_end / 2000)
    if not sol.success:
        raise RuntimeError(sol.message)
    x = np.clip(sol.y[0], 0.0, stroke)
    return SimulationResult(sol.t, x, sol.y[1], sol.y[2], sol.y[3])


def steady_extend_velocity(A1: float, A2: float, ps: float, w: float, xv: float, rho: float,
                           Cd: float = 0.61, force: float = 0.0, pt: float = 0.0) -> float:
    """Steady extension speed of a single-rod cylinder on a critically centred valve.

    From ``A1 p1 - A2 p2 = F`` with ``A1 v = k xv sqrt(ps - p1)`` and
    ``A2 v = k xv sqrt(p2 - pt)``, ``k = Cd w sqrt(2/rho)``::

        v = k xv sqrt((A1 ps - A2 pt - F) / (A1^3 + A2^3))
    """
    k = Cd * w * math.sqrt(2.0 / rho)
    arg = (A1 * ps - A2 * pt - force) / (A1**3 + A2**3)
    if arg <= 0:
        return 0.0
    return k * xv * math.sqrt(arg)


__all__ = [
    "hydraulic_capacitance", "pressure_rate", "cylinder_stiffness", "CylinderStiffness",
    "symmetric_cylinder_natural_frequency", "motor_natural_frequency",
    "hydraulic_damping_ratio", "max_acceleration_frequency", "ValveActuatorLinear",
    "SimulationResult", "simulate_valve_cylinder", "steady_extend_velocity",
]
