"""Steady-state analysis of common cylinder speed-control circuits.

A fixed pump with a relief valve at ``p_relief`` feeds a single-rod cylinder
through a flow control valve of coefficient ``Cv`` (or an orifice described
by ``Cd`` and ``area``). The valve is placed:

* meter-in: in the line to the cap end,
* meter-out: in the line from the rod end,
* bleed-off: in a branch from the pump line to tank.

While the valve controls the speed, the relief valve passes the excess flow,
so the pump outlet sits at ``p_relief`` (meter-in, meter-out). Line losses are
ignored. Sources: Esposito Sec. 9.13 and Ex. 9-4; Manring & Fales Ch. 9.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cylinders import Cylinder
from .orifices import flow_from_cv


@dataclass(frozen=True)
class CircuitPoint:
    speed: float
    valve_flow: float
    valve_dp: float
    p_cap: float
    p_rod: float
    relief_flow: float


def _check(pump_flow: float, needed: float, name: str) -> None:
    if needed > pump_flow * (1 + 1e-12):
        raise ValueError(f"{name}: valve would pass more than the pump delivers; "
                         "the valve is not controlling the speed")


def meter_in(cyl: Cylinder, load: float, p_relief: float, Cv: float, sg: float,
             pump_flow: float, p_tank: float = 0.0) -> CircuitPoint:
    """Extension speed with a meter-in valve (Esposito Ex. 9-4).

    Cap pressure is set by the load: ``p_cap = (F + p_tank A_ann) / A_cap``.
    The valve sees ``p_relief - p_cap``.
    """
    p_cap = cyl.extend_pressure(load, p_rod=p_tank)
    dp = p_relief - p_cap
    if dp <= 0:
        return CircuitPoint(0.0, 0.0, 0.0, p_relief, p_tank, pump_flow)
    Q = flow_from_cv(Cv, dp, sg)
    _check(pump_flow, Q, "meter_in")
    return CircuitPoint(cyl.extend_speed(Q), Q, dp, p_cap, p_tank, pump_flow - Q)


def meter_out(cyl: Cylinder, load: float, p_relief: float, Cv: float, sg: float,
              pump_flow: float, p_tank: float = 0.0) -> CircuitPoint:
    """Extension speed with a meter-out valve in the rod-end line.

    Cap side at ``p_relief``; force balance gives the rod-end pressure
    ``p_rod = (p_relief A_cap - F) / A_ann``, which can exceed the relief
    setting (pressure intensification) when the load is small.
    """
    p_rod = (p_relief * cyl.cap_area - load) / cyl.annulus_area
    dp = p_rod - p_tank
    if dp <= 0:
        return CircuitPoint(0.0, 0.0, 0.0, p_relief, p_rod, pump_flow)
    Q_out = flow_from_cv(Cv, dp, sg)
    v = Q_out / cyl.annulus_area
    Q_in = v * cyl.cap_area
    _check(pump_flow, Q_in, "meter_out")
    return CircuitPoint(v, Q_out, dp, p_relief, p_rod, pump_flow - Q_in)


def bleed_off(cyl: Cylinder, load: float, Cv: float, sg: float, pump_flow: float,
              p_tank: float = 0.0) -> CircuitPoint:
    """Extension speed with a bleed-off valve from the pump line to tank.

    The pump pressure equals the load pressure; the valve diverts part of the
    pump flow at that pressure and the rest moves the cylinder. Speed depends
    on the load (less precise control, but no relief losses).
    """
    p_cap = cyl.extend_pressure(load, p_rod=p_tank)
    Q_bleed = flow_from_cv(Cv, p_cap - p_tank, sg)
    Q_cyl = max(pump_flow - Q_bleed, 0.0)
    return CircuitPoint(cyl.extend_speed(Q_cyl), Q_bleed, p_cap - p_tank, p_cap, p_tank, 0.0)


def circuit_efficiency(point: CircuitPoint, load: float, pump_flow: float,
                       pump_pressure: float) -> float:
    """Load power divided by pump hydraulic power."""
    return load * point.speed / (pump_flow * pump_pressure)


__all__ = ["CircuitPoint", "meter_in", "meter_out", "bleed_off", "circuit_efficiency"]
