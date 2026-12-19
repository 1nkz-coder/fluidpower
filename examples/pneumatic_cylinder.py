"""Air consumption and valve check for a pneumatic cylinder."""

import math

from fluidpower import pneumatics
from fluidpower.units import bar, mm

bore, rod, stroke = 50 * mm, 20 * mm, 200 * mm
p_supply = 6 * bar + 1.013 * bar  # absolute
cycles = 20 / 60  # per second

q = pneumatics.cylinder_air_consumption(bore, stroke, cycles, p_supply, rod=rod,
                                        double_acting=True)
print(f"free-air consumption {q * 60000:.0f} NL/min (ANR, ISO 8778)")
print(f"thrust at 6 bar, 90 % efficiency: "
      f"{pneumatics.pneumatic_cylinder_force(bore, 6 * bar, efficiency=0.9):.0f} N")

# Valve C = 2.5 dm^3/(s bar), b = 0.3, feeding the cylinder at 5.5 bar gauge
C, b = 2.5e-8, 0.3
qm = pneumatics.iso6358_mass_flow(C, b, p_supply, 6.5e5)
print(f"valve flow at 1 bar drop: {qm / pneumatics.RHO_ANR * 60000:.0f} NL/min")
t_fill = math.pi / 4 * bore**2 * stroke * (6.5e5 / 1e5) / (qm / pneumatics.RHO_ANR)
print(f"rough extension time limit from valve flow: {t_fill:.2f} s")
