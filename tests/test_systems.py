"""Accumulators, thermal, contamination and pneumatics."""

import math

import pytest

from fluidpower import accumulators, contamination, pneumatics, thermal
from fluidpower.units import (
    Btu_h,
    L,
    bar,
    cfm,
    fahrenheit_to_kelvin,
    ft3,
    gal,
    gpm,
    hp,
    inch,
    inch3,
    kW,
    minute,
    mm,
    psi,
)

# --- accumulators ----------------------------------------------------------------


def test_nptel_isothermal_leakage_compensator():
    # NPTEL Fluid Power Control, Lecture 29, Ex. 1.2: dV = 0.12 L, p0 179, p1 199,
    # p2 201 (absolute, kgf/cm^2) -> about 13.3 L (book rounds intermediate ratios)
    V0 = accumulators.gas_volume_required(0.12 * L, 179.0, 199.0, 201.0)
    assert V0 / L == pytest.approx(13.3, rel=0.01)


def test_accumulator_sizing_consistency():
    p0, p1, p2 = 90 * bar, 100 * bar, 200 * bar
    for nc, nd in ((1.0, 1.0), (1.4, 1.4), (1.0, 1.4)):
        V0 = accumulators.gas_volume_required(1 * L, p0, p1, p2, nc, nd)
        assert accumulators.usable_volume(V0, p0, p1, p2, nc, nd) == pytest.approx(1 * L)
        s = accumulators.size_accumulator(1 * L, p0, p1, p2, nc, nd)
        assert s.V0 == pytest.approx(V0)
        assert s.dV == pytest.approx(1 * L)
        # p V^n constant along each process
        assert p2 * s.V2**nc == pytest.approx(p0 * s.V0**nc)
        assert p1 * s.V1**nd == pytest.approx(p2 * s.V2**nd)
    # adiabatic discharge needs a bigger accumulator than isothermal
    assert accumulators.gas_volume_required(1 * L, p0, p1, p2, 1.0, 1.4) > (
        accumulators.gas_volume_required(1 * L, p0, p1, p2, 1.0, 1.0)
    )


def test_stored_energy_equals_integral_of_p_dV():
    from scipy.integrate import quad

    pa, Va, pb = 50 * bar, 10 * L, 200 * bar
    for n in (1.0, 1.3):
        Vb = Va * (pa / pb) ** (1 / n)
        W, _ = quad(lambda V, n=n: pa * (Va / V) ** n, Vb, Va)
        assert accumulators.stored_energy(pa, Va, pb, n) == pytest.approx(W, rel=1e-9)


def test_precharge_temperature_correction():
    # charge at 20 C to get 90 bar abs at 60 C
    p = accumulators.precharge_temperature_correction(90 * bar, 293.15, 333.15)
    assert p == pytest.approx(90 * bar * 293.15 / 333.15)


# --- thermal (Esposito Ch. 11) ------------------------------------------------------


def test_esposito_11_2_temperature_rise_us():
    # 1000 psi, 10 gpm, oil 7.42 lb/gal, cp 0.42 Btu/(lb F): 120 F -> 127.9 F
    rho = 7.42 * 0.45359237 / gal
    cp = 0.42 * 1055.05585262 / 0.45359237 * 1.8
    dT = thermal.throttling_temperature_rise(1000 * psi, rho, cp)
    assert 120 + dT * 1.8 == pytest.approx(127.9, abs=0.05)


def test_esposito_11_3_temperature_rise_si():
    dT = thermal.throttling_temperature_rise(70 * bar, 895.0, 1800.0)
    assert 50 + dT == pytest.approx(54.3, abs=0.05)


def test_esposito_11_4_11_5_heat_exchanger_rating():
    # SI: 0.00126 m^3/s at 70 bar, pump 85 %, half the flow over the relief,
    # line losses 10 % of the relief loss -> 6.41 kW
    p, Q = 70 * bar, 0.00126
    relief = 0.5 * thermal.throttling_power_loss(p, Q)
    total = thermal.heat_load(thermal.pump_heat(p, Q, 0.85), relief, 0.1 * relief)
    assert total / kW == pytest.approx(6.41, abs=0.005)
    # US: 20 gpm, 1000 psi -> 21 565 Btu/hr
    p, Q = 1000 * psi, 20 * gpm
    relief = 0.5 * thermal.throttling_power_loss(p, Q)
    total = thermal.heat_load(thermal.pump_heat(p, Q, 0.85), relief, 0.1 * relief)
    assert total / hp * 2544 == pytest.approx(21565, rel=0.001)
    assert total / Btu_h == pytest.approx(21565, rel=0.002)


def test_oil_temperature_transient_solves_energy_balance():
    P, U, A, m, cp, Ta = 2000.0, 15.0, 3.0, 300.0, 1880.0, 300.0
    T_inf = thermal.steady_oil_temperature(P, U, A, Ta)
    assert T_inf == pytest.approx(Ta + P / (U * A))
    t, h = 3600.0, 1.0
    T = lambda t: thermal.oil_temperature_transient(t, P, U, A, m, cp, Ta)
    dTdt = (T(t + h) - T(t - h)) / (2 * h)
    assert m * cp * dTdt == pytest.approx(P - U * A * (T(t) - Ta), rel=1e-6)
    assert T(0) == pytest.approx(Ta)


def test_reservoir_rule():
    assert thermal.reservoir_volume(20 * gpm) / gal == pytest.approx(60.0)


# --- contamination ----------------------------------------------------------------


def test_iso4406_example_from_particle_counts():
    # 2136 >= 4 um, 463 >= 6 um, 63 >= 14 um per mL -> 18/16/13
    assert contamination.iso4406_code(2136, 463, 63) == "18/16/13"


def test_iso4406_scale_boundaries():
    assert contamination.iso4406_scale_number(80.0) == 13  # "up to and including"
    assert contamination.iso4406_scale_number(80.0001) == 14
    assert contamination.iso4406_scale_number(160.0) == 14
    assert contamination.iso4406_range(14) == (80.0, 160.0)
    assert contamination.iso4406_range(7) == (0.64, 1.3)
    assert contamination.iso4406_scale_number(3e6) == 29
    assert contamination.iso4406_max_counts("14/12/7") == (160.0, 40.0, 1.3)


def test_beta_ratio_relations():
    assert contamination.beta_ratio(20000, 100) == 200
    assert contamination.filter_efficiency(200) == pytest.approx(0.995)
    assert contamination.beta_from_efficiency(0.995) == pytest.approx(200)
    assert contamination.code_improvement_steps(4.0) == pytest.approx(2.0)


# --- pneumatics (Esposito Ch. 13) ---------------------------------------------------


def test_esposito_13_1_to_13_5_gas_laws():
    atm = 14.7 * psi
    V2 = 20 * inch3 - math.pi / 4 * (2 * inch) ** 2 * 4 * inch
    p2 = pneumatics.boyle(20 * psi + atm, 20 * inch3, V2) - atm
    assert p2 / psi == pytest.approx(78.7, abs=0.05)
    T = lambda f: (f + 460) / 1.8  # Esposito uses 460 for Rankine
    assert pneumatics.charles(20 * inch3, T(60), T(120)) / inch3 == pytest.approx(22.3, abs=0.05)
    p3 = pneumatics.gay_lussac(20 * psi + atm, T(60), T(160)) - atm
    assert p3 / psi == pytest.approx(26.7, abs=0.05)
    p4 = pneumatics.general_gas_law(1000 * psi + atm, 2000 * inch3, T(100), 1500 * inch3, T(200))
    assert (p4 - atm) / psi == pytest.approx(1579.8, abs=0.1)
    p5 = pneumatics.general_gas_law(71 * bar, 12900e-6, 37.8 + 273, 9680e-6, 93.3 + 273)
    assert p5 / bar == pytest.approx(111.5, abs=0.05)


def test_esposito_13_6_free_air():
    q = pneumatics.free_air_flow(30 * cfm, 139.7 * psi, (90 + 460) / 1.8,
                                 p_ref=14.7 * psi, T_ref=(70 + 460) / 1.8)
    assert q / cfm == pytest.approx(275.0, abs=0.5)
    assert pneumatics.compressed_flow(q, 139.7 * psi, (90 + 460) / 1.8, 14.7 * psi,
                                      (70 + 460) / 1.8) == pytest.approx(30 * cfm)


def test_esposito_13_7_receiver_size():
    V = pneumatics.receiver_volume(6 * minute, 20 * cfm, 0.0, 100 * psi, 80 * psi,
                                   p_ref=14.7 * psi)
    assert V / gal == pytest.approx(659.7, abs=0.2)
    V2 = pneumatics.receiver_volume(6 * minute, 20 * cfm, 5 * cfm, 100 * psi, 80 * psi,
                                    p_ref=14.7 * psi)
    assert V2 / gal == pytest.approx(494.8, abs=0.2)


def test_esposito_13_8_compressor_power():
    P = pneumatics.compressor_power(100 * cfm, 14.7 * psi, 114.7 * psi, efficiency=0.75)
    assert P / hp == pytest.approx(24.0, abs=0.15)


def test_esposito_13_10_13_11_air_cv():
    q = pneumatics.air_flow_from_cv(7.4, 94.7 * psi, 0.0, fahrenheit_to_kelvin(80))
    assert q / cfm == pytest.approx(341.0, abs=1.0)
    Cv = pneumatics.air_cv_from_flow(50 * cfm, 114.7 * psi, 12 * psi, fahrenheit_to_kelvin(80))
    assert Cv == pytest.approx(1.38, abs=0.005)


def test_esposito_13_12_cylinder_air_consumption():
    # 1.75 in bore, 6 in stroke, 30 cycles/min, 100 psig, 80 F -> 1.91 scfm at
    # 14.7 psia and 68 F (the book rounds to 2.0)
    q = pneumatics.cylinder_air_consumption(1.75 * inch, 6 * inch, 0.5, 114.7 * psi,
                                            fahrenheit_to_kelvin(80), p_ref=14.7 * psi,
                                            T_ref=fahrenheit_to_kelvin(68))
    assert q / cfm == pytest.approx(1.91, abs=0.01)
    # SI version (Esposito 13-13): 0.0555 m^3/min free air -> about 30 cycles/min
    per_cycle = pneumatics.cylinder_air_consumption(44.5 * mm, 152 * mm, 1.0, 788e3, 300.0,
                                                    p_ref=101e3, T_ref=293.0)
    assert 0.0555 / minute / per_cycle * 60 == pytest.approx(30.0, abs=1.0)


def test_iso6358_flow_regimes():
    C, b = 1e-8 * 5.0, 0.3  # 5 dm^3/(s bar)
    p1 = 7e5
    q_choked = pneumatics.iso6358_mass_flow(C, b, p1, 1e5)
    assert q_choked == pytest.approx(C * p1 * 1.185)
    # continuous at p2/p1 = b and zero at p2 = p1
    assert pneumatics.iso6358_mass_flow(C, b, p1, b * p1 * 1.000001) == pytest.approx(q_choked)
    assert pneumatics.iso6358_mass_flow(C, b, p1, p1) == pytest.approx(0.0)
    assert pneumatics.iso6358_mass_flow(C, b, 5e5, 7e5) < 0
    # with b = 0.528 and m = 0.5 the subsonic law is the familiar ellipse
    r = 0.8
    q = pneumatics.iso6358_mass_flow(C, 0.528, p1, r * p1)
    assert q / q_choked == pytest.approx(math.sqrt(1 - ((r - 0.528) / 0.472) ** 2))


def test_iso6358_series_solution_is_self_consistent():
    comps = [(4e-8, 0.35), (6e-8, 0.25)]
    q, mids = pneumatics.iso6358_series_flow(comps, 7e5, 5e5)
    assert len(mids) == 1
    assert pneumatics.iso6358_mass_flow(*comps[0], 7e5, mids[0]) == pytest.approx(q, rel=1e-6)
    assert pneumatics.iso6358_mass_flow(*comps[1], mids[0], 5e5) == pytest.approx(q, rel=1e-6)
    # in series the flow is less than through either component alone
    assert q < pneumatics.iso6358_mass_flow(*comps[0], 7e5, 5e5)
    # choked chain
    qc, _ = pneumatics.iso6358_series_flow(comps, 7e5, 1e3)
    qc2, _ = pneumatics.iso6358_series_flow(comps, 7e5, 5e4)
    assert qc == pytest.approx(qc2, rel=1e-6)


def test_compressor_isothermal_is_lower_bound():
    Q, p1, p2 = 0.1, 1e5, 8e5
    assert pneumatics.compressor_power_isothermal(Q, p1, p2) < pneumatics.compressor_power(
        Q, p1, p2, stages=2) < pneumatics.compressor_power(Q, p1, p2)
    # many stages approach isothermal
    assert pneumatics.compressor_power(Q, p1, p2, stages=200) == pytest.approx(
        pneumatics.compressor_power_isothermal(Q, p1, p2), rel=2e-3)
    assert ft3 > 0
