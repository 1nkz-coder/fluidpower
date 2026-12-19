"""Speed-control circuits (Esposito 9-4) and pint unit support."""

import math

import pytest

from fluidpower import circuits, cylinders, lines, orifices, pumps
from fluidpower.units import bar, gpm, in_s, inch, lbf, mm, psi


def test_esposito_9_4_meter_in_speed():
    # Cv 1.0, 2 in bore, 4000 lb load, SG 0.9, relief 1400 psi -> 14.5 in/s
    cyl = cylinders.Cylinder(2 * inch, 1 * inch)
    pt = circuits.meter_in(cyl, 4000 * lbf, 1400 * psi, 1.0, 0.9, pump_flow=20 * gpm)
    assert pt.speed / in_s == pytest.approx(14.5, abs=0.05)
    assert pt.relief_flow == pytest.approx(20 * gpm - pt.valve_flow)


def test_meter_out_intensification_and_continuity():
    cyl = cylinders.Cylinder(63 * mm, 45 * mm)
    pt = circuits.meter_out(cyl, 0.0, 160 * bar, 0.15, 0.87, pump_flow=100 / 60000)
    # with no load the rod side reaches p_relief * area ratio
    assert pt.p_rod == pytest.approx(160 * bar * cyl.area_ratio)
    assert pt.valve_flow == pytest.approx(pt.speed * cyl.annulus_area)
    # force balance
    assert pt.p_cap * cyl.cap_area - pt.p_rod * cyl.annulus_area == pytest.approx(0.0, abs=1e-6)


def test_bleed_off_speed_depends_on_load():
    cyl = cylinders.Cylinder(80 * mm, 45 * mm)
    light = circuits.bleed_off(cyl, 10e3, 0.3, 0.87, 40 / 60000)
    heavy = circuits.bleed_off(cyl, 60e3, 0.3, 0.87, 40 / 60000)
    assert heavy.speed < light.speed
    eff = circuits.circuit_efficiency(light, 10e3, 40 / 60000, light.p_cap)
    assert 0 < eff < 1


def test_meter_in_rejects_valve_larger_than_pump():
    cyl = cylinders.Cylinder(2 * inch, 1 * inch)
    with pytest.raises(ValueError):
        circuits.meter_in(cyl, 100 * lbf, 1400 * psi, 50.0, 0.9, pump_flow=5 * gpm)


def test_pint_quantities_are_accepted():
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    Q = (30 * ureg.gallon / ureg.minute)
    v = lines.velocity(Q, 1 * ureg.inch)
    assert v == pytest.approx(lines.velocity(30 * gpm, inch))
    T = pumps.theoretical_torque(5 * ureg.inch**3, 1000 * ureg.psi)
    assert T == pytest.approx(5 * 0.0254**3 * 1000 * psi / (2 * math.pi))
    q = orifices.orifice_flow(0.61, 10 * ureg.mm**2, 50 * ureg.bar, 870 * ureg.kg / ureg.m**3)
    assert q == pytest.approx(orifices.orifice_flow(0.61, 10e-6, 50e5, 870.0))
