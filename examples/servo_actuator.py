"""Natural frequency, damping and step response of a servo-valve driven cylinder."""

import math

from fluidpower import dynamics, valves
from fluidpower.units import bar, mm

A1 = math.pi / 4 * (50 * mm) ** 2
A2 = A1 - math.pi / 4 * (32 * mm) ** 2
stroke, mass, beta = 0.3, 120.0, 1.4e9

cs = dynamics.CylinderStiffness(A1, A2, stroke, beta, V01=0.05e-3, V02=0.05e-3)
x_min = cs.position_of_minimum()
wn = cs.minimum_natural_frequency(mass)
print(f"lowest natural frequency {wn / (2 * math.pi):.1f} Hz at x = {x_min * 1000:.0f} mm")
print(f"keep motion profiles below about {dynamics.max_acceleration_frequency(wn) / 6.283:.1f} Hz")

# linear model around null with a critically centred valve
sv = valves.SpoolValve(w=2 * mm, ps=210 * bar, rho=870.0, radial_clearance=5e-6, mu=0.035)
c = sv.null_coefficients()
Am = 0.5 * (A1 + A2)
lin = dynamics.ValveActuatorLinear(Kq=c.Kq, Kc=c.Kc, A=Am, Vt=Am * stroke, beta=beta, M=mass,
                                   Bp=500.0)
print(f"Kq0 = {c.Kq:.3f} m^2/s, Kc0 = {c.Kc:.2e} m^5/(N s)")
print(f"omega_h = {lin.natural_frequency:.0f} rad/s, zeta_h = {lin.damping_ratio:.3f}")

# nonlinear response to a 0.1 mm spool step
res = dynamics.simulate_valve_cylinder(
    A1=A1, A2=A2, stroke=stroke, mass=mass, ps=210 * bar, w=2 * mm, rho=870.0, beta=beta,
    spool=lambda t: 0.1 * mm, t_end=0.6, x0=0.05, V01=0.05e-3, V02=0.05e-3, B=500.0,
)
late = res.t > 0.4
v_sim = res.v[late].mean()
v_ss = dynamics.steady_extend_velocity(A1, A2, 210 * bar, 2 * mm, 0.1 * mm, 870.0,
                                       force=500.0 * v_sim)
print(f"simulated mean speed {v_sim * 1000:.2f} mm/s, analytical {v_ss * 1000:.2f} mm/s")
print(f"peak-to-peak ripple {(res.v[late].max() - res.v[late].min()) * 1000:.2f} mm/s "
      f"(light hydraulic damping)")
