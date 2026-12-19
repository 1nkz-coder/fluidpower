"""Positive-displacement pumps and motors, and hydrostatic transmissions.

Conventions
-----------
* Displacement ``V`` is volume per **revolution** (m^3/rev). Multiply cc/rev by
  ``units.cc``. Merritt and Manring use ``D = V / (2 pi)`` per radian; the
  functions here accept per-revolution values and convert internally.
* Shaft speed ``omega`` is in rad/s (``units.rpm`` converts).
* Pressure ``dp`` is the pressure rise across a pump or drop across a motor.

Ideal relations::

    Q_t = V omega / (2 pi)          T_t = V dp / (2 pi)

Efficiencies (Esposito Ch. 5 and 7)::

    pump:  eta_v = Q_a / Q_t    eta_m = T_t / T_a    eta_o = eta_v eta_m
    motor: eta_v = Q_t / Q_a    eta_m = T_a / T_t    eta_o = eta_v eta_m

Loss model: :class:`WilsonLossModel` (Wilson 1950; Merritt 1967 Sec. 4-3;
Manring 2013 Ch. 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .units import accepts_quantities

TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Displacement from geometry
# ---------------------------------------------------------------------------


@accepts_quantities
def gear_pump_displacement(outer_diameter: float, inner_diameter: float, width: float) -> float:
    """External gear pump displacement (m^3/rev): ``pi/4 (Do^2 - Di^2) L`` (Esposito Eq. 5-1)."""
    return math.pi / 4.0 * (outer_diameter**2 - inner_diameter**2) * width


@accepts_quantities
def vane_pump_displacement(cam_diameter: float, rotor_diameter: float, eccentricity: float,
                           width: float) -> float:
    """Unbalanced vane pump displacement: ``pi/2 (Dc + Dr) e L`` (Esposito Eq. 5-6)."""
    return math.pi / 2.0 * (cam_diameter + rotor_diameter) * eccentricity * width


@accepts_quantities
def vane_pump_eccentricity(displacement: float, cam_diameter: float, rotor_diameter: float,
                           width: float) -> float:
    """Eccentricity for a required vane pump displacement."""
    return 2.0 * displacement / (math.pi * (cam_diameter + rotor_diameter) * width)


@accepts_quantities
def axial_piston_displacement(n_pistons: int, piston_diameter: float, pitch_diameter: float,
                              angle: float) -> float:
    """Axial piston (swash plate or bent axis) displacement: ``Y A D tan(theta)``.

    ``pitch_diameter`` is the piston circle diameter and ``angle`` the swash
    or offset angle in radians (Esposito Eq. 5-9).
    """
    A = math.pi * piston_diameter**2 / 4.0
    return n_pistons * A * pitch_diameter * math.tan(angle)


@accepts_quantities
def axial_piston_angle(displacement: float, n_pistons: int, piston_diameter: float,
                       pitch_diameter: float) -> float:
    """Swash or offset angle (rad) for a required axial piston displacement."""
    A = math.pi * piston_diameter**2 / 4.0
    return math.atan(displacement / (n_pistons * A * pitch_diameter))


@accepts_quantities
def radial_piston_displacement(n_pistons: int, piston_diameter: float,
                               eccentricity: float) -> float:
    """Radial piston displacement: ``Y A 2e`` (stroke equals twice the eccentricity)."""
    return n_pistons * math.pi * piston_diameter**2 / 4.0 * 2.0 * eccentricity


# ---------------------------------------------------------------------------
# Ideal relations
# ---------------------------------------------------------------------------


@accepts_quantities
def theoretical_flow(displacement: float, omega: float) -> float:
    """Ideal flow ``V omega / 2 pi`` (m^3/s)."""
    return displacement * omega / TWO_PI


@accepts_quantities
def theoretical_torque(displacement: float, dp: float) -> float:
    """Ideal torque ``V dp / 2 pi`` (N m)."""
    return displacement * dp / TWO_PI


@accepts_quantities
def speed_from_flow(displacement: float, Q: float) -> float:
    """Ideal shaft speed (rad/s) of a motor receiving ``Q``."""
    return TWO_PI * Q / displacement


@accepts_quantities
def displacement_for_flow(Q: float, omega: float, volumetric_efficiency: float = 1.0) -> float:
    """Pump displacement (m^3/rev) that delivers actual flow ``Q`` at ``omega``."""
    return TWO_PI * Q / (omega * volumetric_efficiency)


@accepts_quantities
def displacement_for_torque(torque: float, dp: float, mechanical_efficiency: float = 1.0) -> float:
    """Motor displacement (m^3/rev) giving actual output ``torque`` at ``dp``."""
    return TWO_PI * torque / (dp * mechanical_efficiency)


@accepts_quantities
def hydraulic_power(dp: float, Q: float) -> float:
    """Fluid power ``dp Q`` (W)."""
    return dp * Q


@accepts_quantities
def shaft_power(torque: float, omega: float) -> float:
    """Mechanical power ``T omega`` (W)."""
    return torque * omega


# ---------------------------------------------------------------------------
# Measured performance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Efficiencies:
    volumetric: float
    mechanical: float

    @property
    def overall(self) -> float:
        return self.volumetric * self.mechanical


@accepts_quantities
def pump_efficiencies(displacement: float, omega: float, dp: float, actual_flow: float,
                      actual_torque: float) -> Efficiencies:
    """Volumetric and mechanical efficiency of a pump from a test point."""
    Qt = theoretical_flow(displacement, omega)
    Tt = theoretical_torque(displacement, dp)
    return Efficiencies(actual_flow / Qt, Tt / actual_torque)


@accepts_quantities
def motor_efficiencies(displacement: float, omega: float, dp: float, actual_flow: float,
                       actual_torque: float) -> Efficiencies:
    """Volumetric and mechanical efficiency of a motor from a test point."""
    Qt = theoretical_flow(displacement, omega)
    Tt = theoretical_torque(displacement, dp)
    return Efficiencies(Qt / actual_flow, actual_torque / Tt)


@dataclass(frozen=True)
class Pump:
    """A pump described by displacement and constant efficiencies."""

    displacement: float
    volumetric_efficiency: float = 1.0
    mechanical_efficiency: float = 1.0

    @property
    def overall_efficiency(self) -> float:
        return self.volumetric_efficiency * self.mechanical_efficiency

    def flow(self, omega: float) -> float:
        return theoretical_flow(self.displacement, omega) * self.volumetric_efficiency

    def input_torque(self, dp: float) -> float:
        return theoretical_torque(self.displacement, dp) / self.mechanical_efficiency

    def input_power(self, omega: float, dp: float) -> float:
        return self.input_torque(dp) * omega

    def output_power(self, omega: float, dp: float) -> float:
        return self.flow(omega) * dp


@dataclass(frozen=True)
class Motor:
    """A hydraulic motor described by displacement and constant efficiencies."""

    displacement: float
    volumetric_efficiency: float = 1.0
    mechanical_efficiency: float = 1.0

    @property
    def overall_efficiency(self) -> float:
        return self.volumetric_efficiency * self.mechanical_efficiency

    def speed(self, Q: float) -> float:
        return speed_from_flow(self.displacement, Q) * self.volumetric_efficiency

    def torque(self, dp: float) -> float:
        return theoretical_torque(self.displacement, dp) * self.mechanical_efficiency

    def flow_required(self, omega: float) -> float:
        return theoretical_flow(self.displacement, omega) / self.volumetric_efficiency

    def output_power(self, Q: float, dp: float) -> float:
        return self.speed(Q) * self.torque(dp)


@dataclass(frozen=True)
class HydrostaticTransmissionResult:
    pump_flow: float
    motor_speed: float
    motor_torque: float
    output_power: float
    input_power: float

    @property
    def overall_efficiency(self) -> float:
        return self.output_power / self.input_power


def hydrostatic_transmission(pump: Pump, motor: Motor, pump_speed: float,
                             dp: float) -> HydrostaticTransmissionResult:
    """Steady operating point of a pump driving a motor at pressure difference ``dp``.

    Line losses are neglected: the motor receives the pump's actual flow and
    sees the same ``dp``.
    """
    Q = pump.flow(pump_speed)
    w = motor.speed(Q)
    T = motor.torque(dp)
    return HydrostaticTransmissionResult(Q, w, T, w * T, pump.input_power(pump_speed, dp))


# ---------------------------------------------------------------------------
# Wilson loss model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WilsonLossModel:
    """Wilson's pump/motor loss model with dimensionless coefficients.

    With ``D = V / 2 pi`` (m^3/rad), viscosity ``mu``, speed ``omega`` and
    pressure ``dp``::

        leakage    Q_L = Cs D dp / mu
        viscous    T_v = Cv mu D omega
        friction   T_f = Cf D dp
        constant   T_c

    Pump:  ``Q = D omega - Q_L``,  ``T = D dp + T_v + T_f + T_c``
    Motor: ``Q = D omega + Q_L``,  ``T = D dp - T_v - T_f - T_c``
    """

    displacement: float  # m^3/rev
    Cs: float = 0.0
    Cv: float = 0.0
    Cf: float = 0.0
    Tc: float = 0.0

    @property
    def D(self) -> float:
        return self.displacement / TWO_PI

    def leakage(self, dp: float, mu: float) -> float:
        return self.Cs * self.D * dp / mu

    def torque_loss(self, omega: float, dp: float, mu: float) -> float:
        return self.Cv * mu * self.D * abs(omega) + self.Cf * self.D * abs(dp) + self.Tc

    def pump_flow(self, omega: float, dp: float, mu: float) -> float:
        return self.D * omega - self.leakage(dp, mu)

    def pump_torque(self, omega: float, dp: float, mu: float) -> float:
        return self.D * dp + self.torque_loss(omega, dp, mu)

    def pump_efficiencies(self, omega: float, dp: float, mu: float) -> Efficiencies:
        return Efficiencies(self.pump_flow(omega, dp, mu) / (self.D * omega),
                            self.D * dp / self.pump_torque(omega, dp, mu))

    def motor_flow(self, omega: float, dp: float, mu: float) -> float:
        return self.D * omega + self.leakage(dp, mu)

    def motor_torque(self, omega: float, dp: float, mu: float) -> float:
        return self.D * dp - self.torque_loss(omega, dp, mu)

    def motor_efficiencies(self, omega: float, dp: float, mu: float) -> Efficiencies:
        return Efficiencies(self.D * omega / self.motor_flow(omega, dp, mu),
                            self.motor_torque(omega, dp, mu) / (self.D * dp))

    def pump_best_efficiency_point(self, dp: float, mu: float) -> float:
        """Pump speed (rad/s) of maximum overall efficiency at ``dp``, with ``Tc = 0``.

        Overall efficiency ``(1 - a/w)/(1 + Cf + b w)`` with ``a = Cs dp/mu`` and
        ``b = Cv mu/dp`` peaks at ``w* = a (1 + sqrt(1 + (1 + Cf)/(a b)))``.
        """
        if self.Tc != 0.0:
            raise ValueError("closed form assumes Tc = 0")
        a = self.Cs * dp / mu
        b = self.Cv * mu / dp
        return a * (1.0 + math.sqrt(1.0 + (1.0 + self.Cf) / (a * b)))

    @classmethod
    def fit(cls, displacement: float, points: list[tuple[float, float, float, float, float]],
            ) -> "WilsonLossModel":
        """Fit Cs, Cv, Cf, Tc by least squares to pump test points.

        ``points`` is a list of ``(omega, dp, mu, Q_actual, T_actual)``.
        """
        import numpy as np

        D = displacement / TWO_PI
        # Flow: D w - Q = Cs D dp / mu
        x = np.array([D * p[1] / p[2] for p in points])
        y = np.array([D * p[0] - p[3] for p in points])
        Cs = float(x @ y / (x @ x))
        # Torque: T - D dp = Cv mu D w + Cf D dp + Tc
        A = np.array([[p[2] * D * abs(p[0]), D * abs(p[1]), 1.0] for p in points])
        b = np.array([p[4] - D * p[1] for p in points])
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        return cls(displacement, Cs, float(sol[0]), float(sol[1]), float(sol[2]))


__all__ = [
    "gear_pump_displacement", "vane_pump_displacement", "vane_pump_eccentricity",
    "axial_piston_displacement", "axial_piston_angle", "radial_piston_displacement",
    "theoretical_flow", "theoretical_torque", "speed_from_flow", "displacement_for_flow",
    "displacement_for_torque", "hydraulic_power", "shaft_power", "Efficiencies",
    "pump_efficiencies", "motor_efficiencies", "Pump", "Motor",
    "HydrostaticTransmissionResult", "hydrostatic_transmission", "WilsonLossModel",
]
