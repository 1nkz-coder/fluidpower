# Validation

`fluidpower` is tested at three levels:

1. **Analytical identities**: closed-form results the code must reproduce
   exactly (narrow-gap annulus against the exact annulus solution, Darcy with
   `64/Re` against Hagen–Poiseuille, Borda–Carnot expansion loss, energy as
   the integral of p dV).
2. **Independent numerical checks**: a second method computes the same
   quantity (numerical derivatives of valve flow against Merritt's Kq and Kc,
   a state-space model against the transfer function, a nonlinear simulation
   against closed-form steady speed and natural frequency, nitrogen against
   the reference equation of state).
3. **Published worked examples** from Esposito, *Fluid Power with
   Applications* (example numbers as in the 6th and 7th editions), the ASTM
   D2270 standard, the ISO 4406 standard and the NPTEL *Fluid Power Control*
   course.

Run everything with `pytest`. CI runs the suite on Windows, macOS and Linux
for Python 3.10 to 3.13, together with `ruff` and `mypy`.

## What each module is checked against

| Module | Checks |
|---|---|
| `fluids` | Walther line through both data points, exact inverse, straight line in log-log coordinates; ASTM D341 low-viscosity term; **ASTM D2270 worked example (U 73.30, Y 8.86 cSt → VI 92)**; VI = 0 at L and 100 at H; procedure A/B round trips; ISO VG 46 VI 100 gives 6.76 cSt at 100 C (commercial oils 6.7–6.9); density derivative equals 1/K; thin-tube limit E t/D; effective bulk modulus against the numerical derivative of the mixture volume and against Merritt's formula |
| `orifices` | **Esposito 8-4** (252 gpm) and **8-5** (Cv 2.37); Cv ↔ Kv (0.865); inverse functions; laminar-turbulent orifice continuous at Re_t = (Cd/δ)², linear in Δp below it |
| `leakage` | Narrow annulus against the exact concentric-annulus solution (0.1 %); eccentric factor 2.5; Couette term; plates = annulus of width πD; capillary = Darcy with 64/Re; radial disc flow by integration |
| `lines` | **Esposito 4-1, 4-2** (Re 774, 250), **4-3** (154 ft, 60 psi), **4-4** (326.5 m, 28.7 bar), **4-5** (f = 0.042, 0.036 from the Moody chart), **4-6, 4-7** (globe and gate valve losses), **4-8** (equivalent length 12.3 ft), **4-9** (motor inlet pressure 260 psi), **10-1, 10-2** (line ID 0.783 in, 20.4 mm), **10-3** (working pressure 1232 psi), **10-5** (47.4 and 79.0 bar); Colebrook smooth-pipe value at Re 1e5; Haaland and Swamee–Jain within 3 % of Colebrook; continuity through the transition region; Lamé tends to Barlow for thin walls |
| `pumps` | **Esposito 5-1 to 5-8** (gear, vane and axial-piston displacement and flow, power saved by pressure compensation, overall efficiency), **7-1 to 7-7** (motor speed, torque, power, efficiencies, hydrostatic transmissions in US and SI units); overall efficiency = power ratio; Wilson model efficiencies, analytical best-efficiency speed checked numerically, least-squares fit recovers the coefficients exactly |
| `cylinders` | **Esposito 6-1** (extend/retract pressure, speed, power), **6-2 to 6-4** (friction, incline and acceleration loads), **6-5** (lever classes), **6-6** (cushion pressure 856 psi), **9-1** (regenerative circuit), **9-2** (punching circuit valve settings), **8-6** (Cv for a cylinder speed), **11-1** (intensifier); flow continuity; Euler for four end conditions; Johnson meets Euler at the transition slenderness |
| `circuits` | **Esposito 9-4** (meter-in speed 14.5 in/s); meter-out pressure intensification and force balance; bleed-off speed falls with load |
| `valves` | **Esposito 8-1** (cracking 667 psi, full flow 1000 psi), **8-2, 8-3** (relief power loss), **9-3** (spring rate 3400 lb/in, preload 0.275 in); spool Kq, Kc against numerical derivatives; open-centre null coefficients against Merritt's closed form; maximum load power at 2ps/3; steady flow force = jet momentum flux; compensated flow constant above the setting |
| `accumulators` | **NPTEL Lecture 29 example** (13.3 L); round trips between gas volume and usable volume for isothermal, adiabatic and mixed cycles; pVⁿ constant along each process; stored energy against numerical integration; **nitrogen Z within 0.02 % of the Span et al. (2000) reference equation** (CoolProp) at 64 states from 215 to 390 K and 0.2 to 69 MPa; real-gas sizing within 0.1 % of a CoolProp density calculation |
| `thermal` | **Esposito 11-2, 11-3** (oil temperature rise, 127.9 F and 54.3 C), **11-4, 11-5** (heat exchanger ratings 21 565 Btu/h and 6.41 kW); transient oil temperature satisfies the energy balance |
| `contamination` | **ISO 4406 example: 2136/463/63 particles per mL → 18/16/13**; scale-number boundaries ("up to and including"); beta ratio and efficiency relations |
| `pneumatics` | **Esposito 13-1 to 13-5** (gas laws), **13-6** (free air 275 cfm), **13-7** (receivers 659.7 and 494.8 gal), **13-8** (compressor 24 hp), **13-10, 13-11** (air Cv: 341 scfm, Cv 1.38), **13-12, 13-13** (cylinder air consumption); ISO 6358 continuity at b, zero at p2 = p1, reversal, ellipse at b = 0.528; series solution self-consistent and choked chains independent of back pressure; many-stage compression tends to isothermal |
| `dynamics` | Position of minimum cylinder stiffness against a numerical search; symmetric cylinder against Merritt's ω_h; linear model polynomial against Merritt's closed form; **transfer functions against an independently assembled state-space model (10⁻⁹)**; velocity resonance at ω_h; **nonlinear simulation steady speed within 0.2 % of the closed form** and ringing frequency within 2 % of √(k/m) |
| `waterhammer` | Wave speed limits; **MOC instantaneous closure reproduces the Joukowsky surge exactly** and the square wave of period 4L/a; steady state preserved with friction; slow closure below Joukowsky and Michaud formula |

## Notes on data and models

- **Viscosity index.** ASTM D2270 Table 1 (L and H from 2 to 70 cSt) is not
  reproduced. Between published anchor points of the table, L and H are
  interpolated with a monotone cubic in log-log space. This reproduces the
  standard's worked example within 0.4 % in L and H and to the same rounded
  VI. Above 70 cSt the standard's equations are used exactly. For an exact
  ASTM value pass `L` and `H` from the table.
- **Fitting K values.** Globe valve 10, gate valve 0.19, standard elbow 0.9,
  90° elbow 0.75 and ball check valve 4.0 are the values used in Esposito's
  examples; 45° elbow 0.42, long sweep 0.60, close return 2.2 and tee 0.6/1.8
  are standard pipe-fitting values. Manufacturer data should be preferred.
- **Nitrogen.** `nitrogen_z` is a 28-coefficient correlation fitted to the
  reference equation of state of Span et al. (2000) over 213–393 K and
  0.1–70 MPa. Outside that range it raises an error; the Peng–Robinson
  alternative is available but is 1–5 % in error at accumulator pressures.
- **Rod buckling.** The Euler/Johnson column ignores the barrel and the
  clearances of the rod bushing and piston. For long strokes, compare with
  ISO/TR 13327 or the manufacturer's charts.
- **Effective bulk modulus.** The entrained-air model is the compression-only
  model (no air dissolution). Below a few tens of bar, real systems can be
  stiffer than predicted because air dissolves.
- **Friction-factor transition.** Between Re 2000 and 4000 the friction
  factor is interpolated linearly between the laminar and turbulent branches.
  This is an engineering convention for a region where real flow is
  unpredictable.

## Book rounding

Several Esposito answers were computed with rounded intermediate values.
Where the unrounded result differs, the tests use a tolerance that covers
the book's rounding and say so in a comment. Examples: 5-2 (55.2 against
55.3 L/min), 5-8 (81.7 % against 81.6 %) and 13-12 (1.91 scfm, printed as 2).
