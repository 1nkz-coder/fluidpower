"""Unit handling.

Every function in ``fluidpower`` works in coherent SI units: metres, kilograms,
seconds, pascals, cubic metres per second, kelvin for absolute temperature.
Pressures are **absolute** only where a function says so (gas laws,
accumulators, pneumatics); elsewhere a pressure is a gauge pressure or a
pressure difference, which is the same thing in SI.

Two ways of working:

1. Plain numbers with the conversion constants below::

       from fluidpower.units import bar, L_min, cc
       q = 40 * L_min        # m^3/s
       print(q / L_min)      # back to L/min

2. pint quantities (``pip install fluidpower[units]``). Public functions convert
   any pint ``Quantity`` argument to SI base units and return plain SI floats.

US customary constants follow the definitions used in the fluid power
literature: 1 US gallon = 231 in^3, 1 hp = 550 ft*lbf/s.
"""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# --- length -----------------------------------------------------------------
m = 1.0
mm = 1e-3
cm = 1e-2
um = 1e-6
inch = 0.0254
ft = 0.3048

# --- area -------------------------------------------------------------------
m2 = 1.0
mm2 = mm**2
cm2 = cm**2
inch2 = inch**2
ft2 = ft**2

# --- volume -----------------------------------------------------------------
m3 = 1.0
L = 1e-3
mL = 1e-6
cc = 1e-6  # cm^3
cm3 = 1e-6
inch3 = inch**3
ft3 = ft**3
gal = 231.0 * inch3  # US gallon

# --- flow -------------------------------------------------------------------
m3_s = 1.0
L_s = L
L_min = L / 60.0
m3_h = 1.0 / 3600.0
gpm = gal / 60.0
cfm = ft3 / 60.0

# --- force ------------------------------------------------------------------
N = 1.0
kN = 1e3
lbf = 4.4482216152605

# --- torque -----------------------------------------------------------------
N_m = 1.0
lbf_in = lbf * inch
lbf_ft = lbf * ft

# --- pressure ---------------------------------------------------------------
Pa = 1.0
kPa = 1e3
MPa = 1e6
GPa = 1e9
bar = 1e5
mbar = 1e2
psi = lbf / inch**2
ksi = 1e3 * psi
atm = 101325.0

# --- mass, density -----------------------------------------------------------
kg = 1.0
g = 1e-3
lbm = 0.45359237
kg_m3 = 1.0

# --- viscosity --------------------------------------------------------------
cSt = 1e-6  # mm^2/s -> m^2/s
St = 1e-4
cP = 1e-3  # mPa*s -> Pa*s
Pa_s = 1.0

# --- power, energy ----------------------------------------------------------
W = 1.0
kW = 1e3
hp = 550.0 * ft * lbf  # mechanical horsepower, 745.6999 W
J = 1.0
kJ = 1e3
Btu = 1055.05585262
Btu_h = Btu / 3600.0

# --- time, speed ------------------------------------------------------------
s = 1.0
minute = 60.0
hour = 3600.0
rpm = 2.0 * math.pi / 60.0  # rad/s per rev/min
rad_s = 1.0
m_s = 1.0
ft_s = ft
in_s = inch

# --- angle ------------------------------------------------------------------
rad = 1.0
deg = math.pi / 180.0

# --- standard gravity -------------------------------------------------------
g0 = 9.80665


def celsius_to_kelvin(t_c: float) -> float:
    return t_c + 273.15


def kelvin_to_celsius(t_k: float) -> float:
    return t_k - 273.15


def fahrenheit_to_kelvin(t_f: float) -> float:
    return (t_f - 32.0) * 5.0 / 9.0 + 273.15


def kelvin_to_fahrenheit(t_k: float) -> float:
    return (t_k - 273.15) * 9.0 / 5.0 + 32.0


def celsius_to_fahrenheit(t_c: float) -> float:
    return t_c * 9.0 / 5.0 + 32.0


def fahrenheit_to_celsius(t_f: float) -> float:
    return (t_f - 32.0) * 5.0 / 9.0


def _is_quantity(x: Any) -> bool:
    return hasattr(x, "to_base_units") and hasattr(x, "magnitude")


def si(x: Any) -> Any:
    """Return ``x`` as an SI magnitude (pint quantities are converted)."""
    if _is_quantity(x):
        return x.to_base_units().magnitude
    return x


def accepts_quantities(func: F) -> F:
    """Decorator: convert any pint ``Quantity`` arguments to SI magnitudes."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        args = tuple(si(a) for a in args)
        kwargs = {k: si(v) for k, v in kwargs.items()}
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]
