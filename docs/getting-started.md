# Getting started

## Install

```bash
pip install fluidpower            # needs Python 3.10 or newer
pip install "fluidpower[units]"   # optional pint support
```

## Units

All functions take and return SI values. Multiply by a constant from
`fluidpower.units` to enter other units, and divide by it to read results:

```python
from fluidpower.units import bar, L_min, cc, rpm, gpm, psi

q = 40 * L_min      # 6.67e-4 m^3/s
print(q / gpm)      # 10.6 gpm
```

Pressures are gauge or differential unless a function says **absolute**
(gas laws, accumulators, pneumatics, effective bulk modulus with air).
Temperatures are in kelvin.

## Oil properties

```python
from fluidpower import HydraulicFluid
from fluidpower.units import cSt

oil = HydraulicFluid.iso_vg(46, vi=100)
print(oil.kinematic_viscosity(273.15 + 60) / cSt)   # 20.6 cSt
print(oil.temperature_for_viscosity(25 * cSt) - 273.15)
```

## A pump and a motor

```python
from fluidpower import pumps
from fluidpower.units import cc, bar, rpm

pump = pumps.Pump(45 * cc, volumetric_efficiency=0.94, mechanical_efficiency=0.90)
motor = pumps.Motor(80 * cc, 0.95, 0.92)
r = pumps.hydrostatic_transmission(pump, motor, 1800 * rpm, 200 * bar)
print(r.motor_speed / rpm, r.motor_torque, r.overall_efficiency)
```

## Accumulator sizing

```python
from fluidpower import accumulators
from fluidpower.units import L, bar

p_atm = 1.013 * bar
p0, p1, p2 = 90 * bar + p_atm, 100 * bar + p_atm, 180 * bar + p_atm
V0 = accumulators.gas_volume_required(2 * L, p0, p1, p2, n_charge=1.0, n_discharge=1.4)
print(V0 / L)  # nominal gas volume, isothermal charge and adiabatic discharge
```

## Contamination

```python
from fluidpower import contamination
print(contamination.iso4406_code(2136, 463, 63))   # '18/16/13'
```

## Dynamics

```python
from fluidpower import dynamics
import math

A1 = math.pi / 4 * 0.05**2
A2 = A1 - math.pi / 4 * 0.032**2
cs = dynamics.CylinderStiffness(A1, A2, stroke=0.3, beta=1.4e9, V01=5e-5, V02=5e-5)
print(cs.minimum_natural_frequency(mass=120) / (2 * math.pi), "Hz")
```

See the `examples/` folder of the repository for complete scripts.
