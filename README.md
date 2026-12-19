# fluidpower

**Hydraulic and pneumatic fluid power calculations in Python**: oil properties,
orifices and leakage, lines and fittings, pumps, motors, cylinders, valves,
accumulators, heat load, contamination codes, pneumatics and system dynamics,
including water hammer.

Created and maintained by **Brakohiapa Amoako Kofi** ([@1nkz-coder](https://github.com/1nkz-coder)).

[![CI](https://github.com/1nkz-coder/fluidpower/actions/workflows/ci.yml/badge.svg)](https://github.com/1nkz-coder/fluidpower/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![PyPI](https://img.shields.io/pypi/v/fluidpower)](https://pypi.org/project/fluidpower/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25432975.svg)](https://doi.org/10.5281/zenodo.25432975)

## Why

Fluid power design is still done with catalogue charts, spreadsheets and
hand calculations taken from textbooks. Simulation tools exist, but they are
closed, expensive, or built for something else. `fluidpower` puts the standard
methods of Merritt, Manring, Esposito and the ISO and ASTM standards into
tested, documented Python functions. You can check one number, size a whole
circuit, or run the calculation inside an optimisation loop.

## Status

**v1.0.0.** Every module is implemented, tested (118 tests) and type-checked.
More than 50 worked examples from Esposito's *Fluid Power with Applications*
are reproduced in the test suite. [`docs/validation.md`](docs/validation.md)
lists what each module was checked against.

## Install

```bash
pip install fluidpower            # core (numpy, scipy)
pip install "fluidpower[units]"   # + pint unit support
```

Python 3.10 or newer is required.

## Quick example: size a press cylinder and its pump

```python
from fluidpower import HydraulicFluid, cylinders, lines, pumps
from fluidpower.units import L_min, bar, kN, kW, mm, rpm

oil = HydraulicFluid.iso_vg(46)               # VI 100 mineral oil
T = 273.15 + 50                               # 50 C

cyl = cylinders.Cylinder(bore=100 * mm, rod=56 * mm, stroke=400 * mm)
print(cyl.extend_force(144 * bar) / kN)       # 113 kN

Q = cyl.flow_for_speed(0.05)                  # 50 mm/s
pump = pumps.Pump(pumps.displacement_for_flow(Q, 1450 * rpm, 0.93), 0.93, 0.92)
print(Q / L_min, pump.input_power(1450 * rpm, 160 * bar) / kW)   # 23.6 L/min, 7.3 kW

dp = lines.line_pressure_drop(Q, 12 * mm, 4.0, oil.density(T), oil.kinematic_viscosity(T))
print(dp / bar)                               # 0.78 bar in 4 m of 12 mm tube

b = cylinders.rod_buckling(56 * mm, 0.7, 205e9, 520e6, end_condition="fixed-pinned")
print(b.method, b.safety_factor(100 * kN))  # johnson, 11.8
```

More complete scripts are in [`examples/`](examples): a press circuit, oil
properties, a servo actuator, water hammer and a pneumatic cylinder.

## What is inside

| Module | Contents |
|---|---|
| `fluids` | ISO 3448 VG grades; ASTM D341 Walther viscosity–temperature; ASTM D2270 viscosity index; density with temperature and pressure; Barus pressure–viscosity; bulk modulus of oil, tubes and hoses; effective bulk modulus with entrained air |
| `orifices` | Turbulent orifice, Wuest laminar–turbulent orifice, Cv and Kv conversions |
| `leakage` | Laminar flow through parallel plates, concentric and eccentric annuli (narrow-gap and exact), capillaries, radial discs; viscous drag |
| `lines` | Reynolds number; Darcy friction factor (laminar, Colebrook, Haaland, Swamee–Jain, transition); fitting K values; equivalent length; line sizing; Barlow and Lamé tube ratings |
| `pumps` | Gear, vane, axial and radial piston displacement; flow, torque, power and efficiencies of pumps and motors; hydrostatic transmissions; Wilson loss model with least-squares fitting and best-efficiency point |
| `cylinders` | Force, speed, pressure and flow for extension, retraction and regeneration; intensifiers; load forces; lever linkages; cushion pressure; Euler and Johnson rod buckling |
| `circuits` | Meter-in, meter-out and bleed-off speed control |
| `valves` | Relief valve springs and override; four-way spool valve flow; Merritt's Kq, Kc and Kp (critically centred, open centre, radial clearance); steady and transient flow forces; pressure-compensated flow control |
| `accumulators` | Gas volume for isothermal, adiabatic and mixed cycles; usable volume; precharge temperature correction; stored energy; real nitrogen (0.01 % correlation of the reference equation of state) |
| `thermal` | Throttling temperature rise; pump, motor and valve heat; heat load; transient oil temperature; reservoir sizing |
| `contamination` | ISO 4406 scale numbers and codes; filter beta ratios (ISO 16889); steady-state contamination with a filter |
| `pneumatics` | Gas laws; free-air (ANR, ISO 8778) conversion; ISO 6358 flow with C, b and m, including components in series; Cv for air; compressor power; receiver sizing; cylinder air consumption |
| `dynamics` | Hydraulic capacitance; cylinder stiffness over the stroke and its minimum; cylinder and motor natural frequencies; Merritt's linear valve-controlled actuator (transfer functions and state space); nonlinear valve–cylinder simulation |
| `waterhammer` | Korteweg wave speed; Joukowsky and Michaud surge; method-of-characteristics solver for a reservoir, line and valve |

## Units

Every function works in SI units (m, kg, s, Pa, m³/s, K). The `units` module
has conversion constants (`bar`, `psi`, `L_min`, `gpm`, `cc`, `cSt`, `rpm`,
`hp` and more), so `40 * L_min` or `q / gpm` do what you expect. If pint is
installed, any argument can also be a pint `Quantity`.

## Validation

Each function is checked in at least one of three ways: analytical identities,
an independent numerical method, or a published worked example. Examples:

- Esposito examples from chapters 4 to 13: Reynolds numbers, head losses,
  valve K and Cv, pump and motor efficiencies, hydrostatic transmissions,
  cylinder and cushion pressures, regenerative and meter-in circuits, relief
  springs, tube ratings, heat-exchanger ratings, gas laws, compressors,
  receivers and air consumption.
- The ASTM D2270 viscosity index worked example.
- The ISO 4406 particle-count example (2136/463/63 per mL gives 18/16/13).
- Nitrogen compressibility against the Span et al. (2000) reference equation
  (via CoolProp), within 0.02 % from 213 to 393 K up to 70 MPa.
- Merritt's linear actuator model against an independently built state-space
  model, and the nonlinear simulation against closed-form steady speed and
  natural frequency.
- The method-of-characteristics solver against the exact Joukowsky surge and
  4L/a period.

## Citing

If you use `fluidpower` in research or teaching, please cite it. GitHub's
"Cite this repository" button uses [`CITATION.cff`](CITATION.cff):

> Brakohiapa, A. K. (2026). *fluidpower: hydraulic and pneumatic fluid power
> calculations in Python* (Version 1.0.1) [Computer software].
> https://doi.org/10.5281/zenodo.25432975

## License

MIT © 2026 Brakohiapa Amoako Kofi
