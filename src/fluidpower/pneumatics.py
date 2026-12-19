"""Pneumatics: gas laws, free air, valve flow (ISO 6358 and Cv), compressors, receivers.

Pressures are **absolute** unless an argument name ends in ``_g`` (gauge).
Standard reference atmosphere for "free air" / ANR is ISO 8778:
100 kPa, 20 C, 65 % relative humidity (density of dry air 1.185 kg/m^3).
Esposito's US examples use 14.7 psia and 68 F or 70 F; pass those explicitly.
"""

from __future__ import annotations

import math

from .units import accepts_quantities, ft3, minute, psi

R_AIR = 287.05  # J/(kg K)
GAMMA_AIR = 1.4
P_ANR = 100e3
T_ANR = 293.15
RHO_ANR = 1.185


# ---------------------------------------------------------------------------
# Gas laws
# ---------------------------------------------------------------------------


@accepts_quantities
def general_gas_law(p1: float, V1: float, T1: float, V2: float, T2: float) -> float:
    """Final absolute pressure from ``p1 V1 / T1 = p2 V2 / T2``."""
    return p1 * V1 * T2 / (V2 * T1)


@accepts_quantities
def boyle(p1: float, V1: float, V2: float) -> float:
    """Isothermal: ``p2 = p1 V1 / V2`` (absolute)."""
    return p1 * V1 / V2


@accepts_quantities
def charles(V1: float, T1: float, T2: float) -> float:
    """Constant pressure: ``V2 = V1 T2 / T1``."""
    return V1 * T2 / T1


@accepts_quantities
def gay_lussac(p1: float, T1: float, T2: float) -> float:
    """Constant volume: ``p2 = p1 T2 / T1`` (absolute)."""
    return p1 * T2 / T1


@accepts_quantities
def air_density(p: float, T: float) -> float:
    """Ideal-gas density of dry air (kg/m^3)."""
    return p / (R_AIR * T)


# ---------------------------------------------------------------------------
# Free air
# ---------------------------------------------------------------------------


@accepts_quantities
def free_air_flow(Q: float, p: float, T: float, p_ref: float = P_ANR,
                  T_ref: float = T_ANR) -> float:
    """Convert a volume flow at ``(p, T)`` to free air (reference) conditions.

    ``Q_ref = Q (p / p_ref) (T_ref / T)``. Pressures absolute.
    """
    return Q * (p / p_ref) * (T_ref / T)


@accepts_quantities
def compressed_flow(Q_ref: float, p: float, T: float, p_ref: float = P_ANR,
                    T_ref: float = T_ANR) -> float:
    """Inverse of :func:`free_air_flow`."""
    return Q_ref * (p_ref / p) * (T / T_ref)


@accepts_quantities
def cylinder_air_consumption(bore: float, stroke: float, cycles_per_s: float, p: float,
                             T: float = T_ANR, rod: float = 0.0, double_acting: bool = False,
                             p_ref: float = P_ANR, T_ref: float = T_ANR) -> float:
    """Free-air consumption (m^3/s at reference conditions) of a pneumatic cylinder.

    Volume per cycle is the cap-end swept volume, plus the annulus volume if
    ``double_acting``. Dead volumes are ignored. ``p`` absolute supply pressure.
    """
    A = math.pi * bore**2 / 4.0
    V = A * stroke
    if double_acting:
        V += (A - math.pi * rod**2 / 4.0) * stroke
    return free_air_flow(V * cycles_per_s, p, T, p_ref, T_ref)


# ---------------------------------------------------------------------------
# ISO 6358 flow
# ---------------------------------------------------------------------------


@accepts_quantities
def iso6358_mass_flow(C: float, b: float, p1: float, p2: float, T1: float = T_ANR,
                      m: float = 0.5) -> float:
    """Mass flow (kg/s) through a pneumatic component by ISO 6358.

    ``C`` sonic conductance (m^3/(s Pa) at ANR; 1 dm^3/(s bar) = 1e-8),
    ``b`` critical back-pressure ratio, ``m`` subsonic index (0.5 classic).
    Choked when ``p2/p1 <= b``::

        q = C p1 rho0 sqrt(T0/T1)                                   (choked)
        q = C p1 rho0 sqrt(T0/T1) [1 - ((p2/p1 - b)/(1 - b))^2]^m   (subsonic)

    Pressures absolute. Flow is reversed if ``p2 > p1``.
    """
    if p2 > p1:
        return -iso6358_mass_flow(C, b, p2, p1, T1, m)
    r = p2 / p1
    q_choked = C * p1 * RHO_ANR * math.sqrt(T_ANR / T1)
    if r <= b:
        return q_choked
    return q_choked * (1.0 - ((r - b) / (1.0 - b)) ** 2) ** m


@accepts_quantities
def iso6358_flow_anr(C: float, b: float, p1: float, p2: float, T1: float = T_ANR,
                     m: float = 0.5) -> float:
    """Volume flow at ANR conditions (m^3/s) by ISO 6358."""
    return iso6358_mass_flow(C, b, p1, p2, T1, m) / RHO_ANR


def iso6358_series_flow(components: list[tuple[float, float]], p1: float, p2: float,
                        T1: float = T_ANR, m: float = 0.5) -> tuple[float, list[float]]:
    """Mass flow through components in series, each given as ``(C, b)``.

    Solves for the intermediate pressures so that every component passes the
    same mass flow (isothermal, same ``T1`` throughout). Returns the mass flow
    and the list of intermediate absolute pressures.
    """
    from scipy.optimize import brentq

    if len(components) == 1:
        C, b = components[0]
        return iso6358_mass_flow(C, b, p1, p2, T1, m), []
    if p2 > p1:
        raise ValueError("give p1 >= p2")

    def downstream(q: float) -> tuple[float, list[float]]:
        """March through the chain: pressure after each component for flow q."""
        p = p1
        mids: list[float] = []
        for C, b in components:
            qmax = iso6358_mass_flow(C, b, p, 0.0, T1, m)
            if q >= qmax:
                return -1.0, mids
            p_next = brentq(lambda x, p=p, C=C, b=b: iso6358_mass_flow(C, b, p, x, T1, m) - q,
                            0.0, p, xtol=1e-9 * p1)
            mids.append(p_next)
            p = p_next
        return p, mids

    q_hi = min(iso6358_mass_flow(C, b, p1, 0.0, T1, m) for C, b in components)
    q_top = q_hi * (1 - 1e-12)
    p_end, mids = downstream(q_top)
    if p_end >= p2:  # the chain is choked: flow is independent of p2
        return q_top, mids[:-1]
    q = brentq(lambda q: downstream(q)[0] - p2, 0.0, q_hi * (1 - 1e-12), xtol=1e-15)
    return q, downstream(q)[1][:-1]


# ---------------------------------------------------------------------------
# Cv for air (US units, Esposito Eq. 13-13)
# ---------------------------------------------------------------------------


@accepts_quantities
def air_flow_from_cv(Cv: float, p1: float, p2: float, T1: float) -> float:
    """Air flow (m^3/s, standard free air) through a valve of ``Cv``.

    US formula used by Esposito: ``Q[scfm] = 22.67 Cv sqrt((p1 - p2) p2 / T1)``
    with ``p`` in psia and ``T1`` in degrees Rankine. Choking is taken at
    ``p2 = 0.53 p1``: for lower ``p2`` the flow is held at that value.
    """
    p1_psia = p1 / psi
    p2_psia = max(p2 / psi, 0.53 * p1_psia)
    T_R = T1 * 1.8
    q_scfm = 22.67 * Cv * math.sqrt((p1_psia - p2_psia) * p2_psia / T_R)
    return q_scfm * ft3 / minute


@accepts_quantities
def air_cv_from_flow(Q: float, p2: float, dp: float, T1: float) -> float:
    """``Cv`` for a required standard air flow ``Q`` (m^3/s), outlet ``p2`` and drop ``dp``."""
    q_scfm = Q / (ft3 / minute)
    return q_scfm / 22.67 * math.sqrt(T1 * 1.8 / ((p2 / psi) * (dp / psi)))


# ---------------------------------------------------------------------------
# Compressors and receivers
# ---------------------------------------------------------------------------


@accepts_quantities
def compressor_power(Q_in: float, p_in: float, p_out: float, gamma: float = GAMMA_AIR,
                     efficiency: float = 1.0, stages: int = 1) -> float:
    """Shaft power (W) to compress ``Q_in`` (inlet volume flow) from ``p_in`` to ``p_out``.

    Isentropic: ``P = s k/(k-1) p_in Q_in [(p_out/p_in)^((k-1)/(s k)) - 1] / eta``
    with equal pressure ratios per stage and intercooling to inlet temperature.
    Pressures absolute.
    """
    k = gamma
    r = (p_out / p_in) ** ((k - 1.0) / (stages * k))
    return stages * k / (k - 1.0) * p_in * Q_in * (r - 1.0) / efficiency


@accepts_quantities
def compressor_power_isothermal(Q_in: float, p_in: float, p_out: float,
                                efficiency: float = 1.0) -> float:
    """Isothermal compression power ``p_in Q_in ln(p_out/p_in) / eta`` (W)."""
    return p_in * Q_in * math.log(p_out / p_in) / efficiency


@accepts_quantities
def receiver_volume(duration: float, consumption: float, compressor_delivery: float,
                    p_max: float, p_min: float, p_ref: float = P_ANR) -> float:
    """Receiver volume to supply a deficit for ``duration`` seconds (Esposito Eq. 13-9).

    ``V = t p_ref (Q_r - Q_c) / (p_max - p_min)`` with flows in free air at
    ``p_ref``; isothermal blow-down. ``p_max - p_min`` is a pressure
    difference, so gauge or absolute both work.
    """
    return duration * p_ref * (consumption - compressor_delivery) / (p_max - p_min)


@accepts_quantities
def pneumatic_cylinder_force(bore: float, p_g: float, rod: float = 0.0, extend: bool = True,
                             efficiency: float = 1.0) -> float:
    """Pneumatic cylinder thrust from gauge pressure; ``efficiency`` covers seal friction."""
    A = math.pi * bore**2 / 4.0
    if not extend:
        A -= math.pi * rod**2 / 4.0
    return p_g * A * efficiency


__all__ = [
    "R_AIR", "GAMMA_AIR", "P_ANR", "T_ANR", "RHO_ANR", "general_gas_law", "boyle", "charles",
    "gay_lussac", "air_density", "free_air_flow", "compressed_flow", "cylinder_air_consumption",
    "iso6358_mass_flow", "iso6358_flow_anr", "iso6358_series_flow", "air_flow_from_cv",
    "air_cv_from_flow", "compressor_power", "compressor_power_isothermal", "receiver_volume",
    "pneumatic_cylinder_force",
]
