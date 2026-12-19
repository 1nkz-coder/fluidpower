# Changelog

## 1.0.1 (2026-12-19)

- Release for Zenodo archiving (DOI). No code changes from 1.0.0.

## 1.0.0 (2026-12-19)

First release.

- `fluids`: ISO 3448 grades, ASTM D341 viscosity-temperature, ASTM D2270
  viscosity index, density, Barus viscosity-pressure, bulk modulus of oil,
  tubes and oil with entrained air.
- `orifices`, `leakage`, `lines`: orifice and laminar-turbulent orifice flow,
  Cv and Kv, clearance flows, friction factors, fitting losses, line sizing,
  tube ratings.
- `pumps`, `cylinders`, `circuits`, `valves`: displacement from geometry,
  pump and motor efficiencies, hydrostatic transmissions, Wilson loss model;
  cylinder force, speed, regeneration, loads, cushions, buckling; meter-in,
  meter-out and bleed-off circuits; relief valves, spool valve coefficients,
  flow forces.
- `accumulators`, `thermal`, `contamination`, `pneumatics`: accumulator sizing
  with ideal and real nitrogen; heat load and oil temperature; ISO 4406 and
  beta ratios; gas laws, ISO 6358 flow, compressors, receivers, air
  consumption.
- `dynamics`, `waterhammer`: hydraulic stiffness and natural frequency,
  Merritt's linear actuator model, nonlinear valve-cylinder simulation, wave
  speed, Joukowsky surge and a method-of-characteristics solver.
- 118 tests, including more than 50 worked examples from Esposito,
  *Fluid Power with Applications*.
