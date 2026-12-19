"""Viscosity and stiffness of an ISO VG 46 oil."""

from fluidpower import HydraulicFluid, fluids
from fluidpower.units import GPa, bar, cSt, mm

oil = HydraulicFluid.iso_vg(46, vi=100)
print(oil.name, f"nu100 = {oil.nu100 / cSt:.2f} cSt, VI = {oil.viscosity_index:.0f}")
for t_c in (0, 20, 40, 60, 80, 100):
    T = 273.15 + t_c
    print(f"{t_c:4d} C  nu = {oil.kinematic_viscosity(T) / cSt:8.1f} cSt"
          f"  rho = {oil.density(T):6.1f} kg/m3")

t_opt = oil.temperature_for_viscosity(25 * cSt) - 273.15
print(f"oil reaches 25 cSt at {t_opt:.1f} C")

# effective bulk modulus with 1 % entrained air, in a steel tube
beta_tube = fluids.tube_bulk_modulus(16 * mm, 2 * mm, 205 * GPa)
for p in (5, 20, 50, 100, 200):
    b = oil.effective_bulk_modulus(p * bar, air_fraction=0.01, n=1.4, beta_container=beta_tube)
    print(f"{p:4d} bar  beta_e = {b / GPa:5.2f} GPa")
