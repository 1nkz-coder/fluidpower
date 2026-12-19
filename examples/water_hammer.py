"""Pressure surge when a valve closes at the end of a 30 m steel line."""

import math

from fluidpower import waterhammer
from fluidpower.units import GPa, L_min, bar, mm

rho, K = 870.0, 1.5 * GPa
D, t, L = 20 * mm, 2 * mm, 30.0
a = waterhammer.wave_speed(K, rho, D, t, 205 * GPa)
Q0 = 80 * L_min
v0 = Q0 / (math.pi * D**2 / 4)
tc_crit = waterhammer.critical_time(L, a)
print(f"wave speed {a:.0f} m/s, critical closure time {tc_crit * 1e3:.0f} ms")
print(f"Joukowsky surge for sudden closure: {waterhammer.joukowsky(rho, a, v0) / bar:.0f} bar")

for tc in (0.01, 0.1, 0.5):
    res = waterhammer.moc_reservoir_pipe_valve(
        length=L, diameter=D, a=a, rho=rho, p_reservoir=150 * bar, Q0=Q0, t_end=1.0,
        tau=lambda t, tc=tc: max(1 - t / tc, 0.0), friction_factor=0.03, n_reaches=30,
    )
    print(f"closure in {tc * 1e3:5.0f} ms: peak {res.p_valve.max() / bar:6.1f} bar")
