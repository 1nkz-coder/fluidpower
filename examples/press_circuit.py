"""Size the hydraulics of a 100 kN press.

Requirements: 100 kN pressing force, 400 mm stroke, 50 mm/s pressing speed,
160 bar relief setting, ISO VG 46 oil at 50 C, 4 m pressure line.
"""

import math

from fluidpower import HydraulicFluid, cylinders, lines, pumps, thermal
from fluidpower.units import L_min, bar, kN, kW, mm, rpm

oil = HydraulicFluid.iso_vg(46)
T = 273.15 + 50
rho, nu = oil.density(T), oil.kinematic_viscosity(T)

# Cylinder: allow 10 % of pressure for losses
p_work = 0.9 * 160 * bar
bore = cylinders.bore_for_force(100 * kN, p_work)
cyl = cylinders.Cylinder(bore=100 * mm, rod=56 * mm, stroke=400 * mm)  # next standard size
print(f"required bore {bore / mm:.1f} mm -> chosen {cyl.bore / mm:.0f}/{cyl.rod / mm:.0f} mm")
print(f"force at {p_work / bar:.0f} bar: {cyl.extend_force(p_work) / kN:.1f} kN")

# Rod buckling, fixed-pinned, length = stroke + 300 mm of mounting
b = cylinders.rod_buckling(cyl.rod, 0.7, 205e9, 520e6, end_condition="fixed-pinned")
print(f"rod buckling ({b.method}): {b.critical_load / kN:.0f} kN, "
      f"safety factor {b.safety_factor(100 * kN):.1f}")

# Pump: flow for 50 mm/s, driven at 1450 rpm
Q = cyl.flow_for_speed(0.05)
pump = pumps.Pump(pumps.displacement_for_flow(Q, 1450 * rpm, 0.93), 0.93, 0.92)
print(f"flow {Q / L_min:.1f} L/min, displacement {pump.displacement * 1e6:.1f} cc/rev")
print(f"drive power at 160 bar: {pump.input_power(1450 * rpm, 160 * bar) / kW:.1f} kW")

# Pressure line sized for 4.5 m/s
d = lines.diameter_for_velocity(Q, 4.5)
d_sel = 12 * mm
dp = lines.line_pressure_drop(Q, d_sel, 4.0, rho, nu, K=2 * lines.K_FITTINGS["standard elbow"])
Re = lines.reynolds_from_flow(Q, d_sel, nu)
print(f"line: min ID {d / mm:.1f} mm, chosen {d_sel / mm:.0f} mm, Re {Re:.0f}, "
      f"loss {dp / bar:.2f} bar")

# Heat while holding pressure with the full pump flow over the relief valve
heat = thermal.heat_load(thermal.throttling_power_loss(160 * bar, Q),
                         thermal.pump_heat(160 * bar, Q, pump.overall_efficiency))
dT = thermal.throttling_temperature_rise(160 * bar, rho, oil.cp)
print(f"holding at relief: {heat / kW:.1f} kW of heat, oil +{dT:.1f} K per pass")
print(f"rule-of-thumb reservoir: {thermal.reservoir_volume(Q) * 1e3:.0f} L")
assert math.isfinite(heat)
