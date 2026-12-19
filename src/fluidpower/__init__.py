"""fluidpower: hydraulic and pneumatic fluid power calculations in Python.

Modules
-------
units          SI conversion constants and pint support
fluids         ISO VG grades, viscosity-temperature (ASTM D341), viscosity index,
               density, bulk modulus with entrained air
orifices       orifice flow, laminar-turbulent orifices, Cv and Kv
leakage        laminar flow in clearances (plates, annulus, discs, capillaries)
lines          friction factor, line losses, fittings, line sizing, tube ratings
pumps          pumps, motors, efficiencies, hydrostatic transmissions, Wilson loss model
cylinders      cylinder force/speed, regeneration, loads, cushions, rod buckling
circuits       meter-in, meter-out and bleed-off speed control
valves         relief valves, spool valve flow and coefficients, flow forces
accumulators   accumulator sizing (isothermal, adiabatic, real-gas nitrogen)
thermal        heat load, oil temperature, cooling
contamination  ISO 4406 cleanliness codes, filter beta ratios
pneumatics     gas laws, free air, ISO 6358 flow, compressors, receivers
dynamics       natural frequency, valve-actuator linear model, time simulation
waterhammer    wave speed, Joukowsky, method of characteristics
"""

from . import (
    accumulators,
    circuits,
    contamination,
    cylinders,
    dynamics,
    fluids,
    leakage,
    lines,
    orifices,
    pneumatics,
    pumps,
    thermal,
    units,
    valves,
    waterhammer,
)
from .fluids import HydraulicFluid

__version__ = "1.0.0"
__author__ = "Brakohiapa Amoako Kofi"

__all__ = [
    "accumulators", "circuits", "contamination", "cylinders", "dynamics", "fluids", "leakage",
    "lines", "orifices", "pneumatics", "pumps", "thermal", "units", "valves", "waterhammer",
    "HydraulicFluid", "__version__",
]
