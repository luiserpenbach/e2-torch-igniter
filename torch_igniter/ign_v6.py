#!/usr/bin/env python3
"""
ign_v6.py -- model library for the IGN-V6 swirl torch igniter (N2O / ethanol).

IGN-V6 differs from the doublet igniters (torch_igniter.py) in three ways:
  * Each propellant passes a metering orifice at the torch inlet first. The orifice takes most
    of the pressure drop and sets the flow; the injector behind it only atomises.
  * N2O flashes across its metering orifice and enters the chamber through injection holes as a
    two-phase mixture (Dyer for the orifice, HEM for the holes).
  * Ethanol is injected through a pressure-swirl element (ideal swirl theory, Abramovich, with
    Bazarov's inlet friction correction).

What it does
  * operating_point(): coupled solve of both feeds and the chamber for a fixed throat.
  * combustion(): Cantera equilibrium with liquid N2O / ethanol enthalpies; also splits the
    exhaust power into hot-gas (sensible) and chemical (unburned H2 / CO) parts.
  * swirl(), spray_layout(), contour(): swirl element and spray geometry for the drawings.
  * evaluate_test(): back-calculates c* efficiency, metering orifice Cds, hole Cd and swirl dp
    from measured runs (feed, ring and chamber pressures, N2O temperature, optional flows).

Use it as a library (see app_v6.py) or run it:  python ign_v6.py
Needs numpy, scipy, CoolProp and cantera.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace, asdict
from functools import lru_cache

import CoolProp.CoolProp as CP
import cantera as ct
import numpy as np
from scipy.optimize import brentq

N2O = "NitrousOxide"
MW_N2O, MW_ETH = 44.013e-3, 46.069e-3
RHO_ETH, MU_ETH = 789.0, 1.1e-3
T_IGN = 1000.0          # K, temperature E2 propellant must reach (ignition estimate)
E2_FLOW, E2_OF = 1.0, 4.0
PORT_THROAT_AREA_MIN = 1.64


# =========================================================================== inputs
@dataclass(frozen=True)
class V6:
    """IGN-V6 hardware. Lengths in m, angles in deg."""
    name: str = "Main (Ø7 port)"
    d_n2o: float = 0.71e-3        # N2O metering orifice
    d_eth: float = 0.40e-3        # ethanol metering orifice
    cd_n2o: float = 0.80          # Dyer Cd (0.7-0.97 is the largest uncertainty)
    cd_eth: float = 0.65
    n_holes: int = 4              # N2O injection holes
    d_hole: float = 1.0e-3
    cd_hole: float = 0.70
    r_hole: float = 5.5e-3        # hole exit radius on the face
    hole_angle: float = 30.0      # inward, from the axis
    d_swirl: float = 1.2e-3       # ethanol swirl nozzle
    swirl_arm: float = 3.3e-3     # tangential inlet arm radius
    d_swirl_inlet: float = 1.2e-3
    n_swirl_inlets: int = 2
    D_swirl_ch: float = 7.8e-3
    d_t: float = 5.4e-3           # CuCrZr throat
    D_ch: float = 20e-3           # chamber bore
    L_ch: float = 60e-3           # cylinder length
    wall: float = 3e-3
    d_exit: float = 12e-3         # steel exit bore before the throat disc
    disc_t: float = 6e-3
    throat_land: float = 2e-3
    d_port: float = 7e-3          # E2 ignition port
    port_len: float = 50e-3
    plug_z: float = 3e-3          # spark plug plane from the face
    plug_recess: float = 1e-3


MAIN = V6()
LOW = V6(name="Low-flow (Ø5 port)", d_n2o=0.50e-3, d_eth=0.30e-3, n_holes=2, r_hole=4.5e-3,
         d_swirl=0.8e-3, swirl_arm=2.2e-3, d_swirl_inlet=0.8e-3, D_swirl_ch=5.2e-3, d_t=3.9e-3,
         D_ch=16e-3, L_ch=45e-3, wall=4e-3, d_exit=10e-3, throat_land=1.5e-3, d_port=5e-3)
PRESETS = {MAIN.name: MAIN, LOW.name: LOW}


@dataclass(frozen=True)
class Feed:
    p_ox: float = 95e5            # Pa, upstream of the N2O metering orifice
    p_fu: float = 95e5            # Pa, upstream of the ethanol metering orifice
    T_ox: float = 288.15          # K, N2O liquid temperature
    eta: float = 0.85             # c* efficiency


# =========================================================================== thermochemistry
_SP = {s.name: s for s in ct.Species.list_from_file("nasa_gas.yaml")}
_GAS = ct.Solution(thermo="ideal-gas", species=[_SP[n] for n in
                   ["N2O", "C2H5OH", "CO2", "CO", "H2O", "H2", "O2", "N2", "OH", "H", "O", "NO", "CH4"]])


def _hvap_n2o(T):
    return (CP.PropsSI("H", "T", T, "Q", 1, N2O) - CP.PropsSI("H", "T", T, "Q", 0, N2O)) * MW_N2O


@lru_cache(maxsize=4096)
def _combustion(of, pc, T):
    h = (of * (82.05e3 - _hvap_n2o(T)) / MW_N2O + (-277.0e3) / MW_ETH) / (1 + of)
    g = _GAS
    g.TPX = 2500, pc, {"N2O": of / MW_N2O, "C2H5OH": 1 / MW_ETH}
    g.equilibrate("TP")
    g.HP = h, pc
    g.equilibrate("HP")
    Tc, gam, R = g.T, g.cp / g.cv, ct.gas_constant / g.mean_molecular_weight
    Gam = math.sqrt(gam) * (2 / (gam + 1)) ** ((gam + 1) / (2 * (gam - 1)))
    Y = g.Y.copy()
    kmol = dict(zip(g.species_names, Y / g.molecular_weights))
    chem = 1e3 * (kmol["H2"] * 241.8e3 + kmol["CO"] * 283.0e3 + kmol["CH4"] * 802.3e3)
    g.TPY = 298.15, 1e5, Y
    sens = h - g.enthalpy_mass
    g.TPY = T_IGN, 1e5, Y
    above = h - g.enthalpy_mass
    return dict(Tc=Tc, cstar=math.sqrt(R * Tc) / Gam, sens=sens, chem=chem, above_ign=above)


def combustion(of, pc, T=288.15):
    """Equilibrium Tc [K], ideal c* [m/s], hot-gas / chemical energy and heat above T_IGN [J/kg]."""
    return _combustion(round(float(of), 3), round(float(pc), -3), round(float(T), 1))


@lru_cache(maxsize=None)
def heat_e2(of=E2_OF, Ti=T_IGN):
    """Energy [J/kg] to bring E2 propellant (liquid ethanol, liquid N2O at 15 C) to Ti."""
    g = _GAS
    g.TPX = Ti, 1e5, "C2H5OH:1"
    hE = g.enthalpy_mass
    g.TPX = Ti, 1e5, "N2O:1"
    hN = g.enthalpy_mass
    hN0 = (82.05e3 - _hvap_n2o(288.15)) / MW_N2O
    return (of * (hN - hN0) + (hE + 277.0e3 / MW_ETH)) / (1 + of)


# =========================================================================== flow laws
def area(d):
    return math.pi * d * d / 4


@lru_cache(maxsize=None)
def _n2o_in(p1, T):
    return (CP.PropsSI("D", "P", p1, "T", T, N2O), CP.PropsSI("H", "P", p1, "T", T, N2O),
            CP.PropsSI("S", "P", p1, "T", T, N2O), CP.PropsSI("P", "T", T, "Q", 0, N2O))


def dyer_flux(p1, p2, T):
    """Dyer N2O mass flux [kg/m2 s] (multiply by Cd*A)."""
    rho1, h1, s1, pv = _n2o_in(round(p1, -2), round(T, 2))
    g_spi = math.sqrt(2 * rho1 * max(p1 - p2, 0.0))
    h2 = CP.PropsSI("H", "P", p2, "S", s1, N2O)
    rho2 = CP.PropsSI("D", "P", p2, "S", s1, N2O)
    g_hem = rho2 * math.sqrt(max(2 * (h1 - h2), 0.0))
    k = math.sqrt((p1 - p2) / max(pv - p2, 1e-3)) if pv > p2 else 1e3
    return k / (1 + k) * g_spi + 1 / (1 + k) * g_hem


def hem_flux(p2, h, p3):
    """HEM mass flux [kg/m2 s] through the N2O holes from the manifold state (p2, h) to p3,
    and the mixture density at p3."""
    s2 = CP.PropsSI("S", "P", p2, "H", h, N2O)
    h3 = CP.PropsSI("H", "P", p3, "S", s2, N2O)
    rho3 = CP.PropsSI("D", "P", p3, "S", s2, N2O)
    return rho3 * math.sqrt(max(2 * (h - h3), 0.0)), rho3


def swirl_K(v: V6):
    """Swirl dp = K * mdot^2, from ideal swirl theory at the element's geometry."""
    s = swirl(v, 5e-3)
    return s["dp"] / 5e-3 ** 2


# =========================================================================== swirl element
def swirl(v: V6, m: float) -> dict:
    """Ideal swirl theory (Abramovich) with Bazarov's inlet friction, at ethanol flow m [kg/s]."""
    Rn, Rin, rin, n = v.d_swirl / 2, v.swirl_arm, v.d_swirl_inlet / 2, v.n_swirl_inlets
    v_in = m / (RHO_ETH * n * math.pi * rin ** 2)
    Re = RHO_ETH * v_in * 2 * rin / MU_ETH
    lam = 0.3164 / Re ** 0.25
    A = Rin * Rn / (n * rin ** 2)
    Aeq = Rin * Rn / (n * rin ** 2 + lam / 2 * Rin * (Rin - Rn))
    phi = brentq(lambda p: (1 - p) * math.sqrt(2) / (p * math.sqrt(p)) - Aeq, 1e-3, 0.999)
    mu = phi * math.sqrt(phi / (2 - phi))
    dp = (m / (mu * math.pi * Rn ** 2)) ** 2 / (2 * RHO_ETH)
    s = math.sqrt(1 - phi)
    tan_a = 2 * mu * Aeq / math.sqrt((1 + s) ** 2 - 4 * mu ** 2 * Aeq ** 2)
    rc = Rn * s
    return dict(v_in=v_in, Re=Re, A=A, A_eq=Aeq, mu=mu, dp=dp, cone=2 * math.degrees(math.atan(tan_a)),
                film=Rn - rc, r_core=rc, u_axial=m / (RHO_ETH * math.pi * (Rn ** 2 - rc ** 2)),
                u_total=math.sqrt(2 * dp / RHO_ETH))


# =========================================================================== operating point
def _n2o_side(v: V6, f: Feed, pc: float, cd_n2o=None):
    cd = v.cd_n2o if cd_n2o is None else cd_n2o
    h1 = _n2o_in(round(f.p_ox, -2), round(f.T_ox, 2))[1]
    An, Ah = area(v.d_n2o), v.n_holes * area(v.d_hole)
    fn = lambda p2: cd * An * dyer_flux(f.p_ox, p2, f.T_ox) - v.cd_hole * Ah * hem_flux(p2, h1, pc)[0]
    p2 = brentq(fn, pc + 1e3, f.p_ox - 1e3, xtol=100)
    return cd * An * dyer_flux(f.p_ox, p2, f.T_ox), p2


def _eth_side(v: V6, f: Feed, pc: float, K: float):
    Ae = area(v.d_eth)
    m = brentq(lambda m: v.cd_eth * Ae * math.sqrt(2 * RHO_ETH * max(f.p_fu - pc - K * m * m, 0)) - m, 1e-6, 0.2)
    return m, pc + K * m * m


def operating_point(v: V6, f: Feed, pback: float | None = None, cd_n2o: float | None = None) -> dict:
    """Coupled operating point. pback forces the chamber pressure (E2 back pressure case)."""
    At = area(v.d_t)
    K = swirl_K(v)

    def res(pc):
        mo, _ = _n2o_side(v, f, pc, cd_n2o)
        me, _ = _eth_side(v, f, pc, K)
        return (mo + me) * f.eta * combustion(mo / me, pc, f.T_ox)["cstar"] / At - pc

    pc = brentq(res, 3e5, min(f.p_ox, f.p_fu) * 0.7, xtol=500) if pback is None else pback
    mo, p_ring_ox = _n2o_side(v, f, pc, cd_n2o)
    me, p_ring_fu = _eth_side(v, f, pc, K)
    of, m = mo / me, mo + me
    c = combustion(of, pc, f.T_ox)
    h1 = _n2o_in(round(f.p_ox, -2), round(f.T_ox, 2))[1]
    x = CP.PropsSI("Q", "P", p_ring_ox, "H", h1, N2O)
    rho3 = hem_flux(p_ring_ox, h1, pc)[1]
    v_hole = mo / (v.cd_hole * v.n_holes * area(v.d_hole) * rho3)
    sw = swirl(v, me)
    return dict(pc=pc, mo=mo, me=me, mdot=m, of=of, Tc=c["Tc"], cstar_ideal=c["cstar"], cstar=c["cstar"] * f.eta,
                p_ring_ox=p_ring_ox, p_ring_fu=p_ring_fu, x_ring=x, v_hole=v_hole, dp_swirl=p_ring_fu - pc,
                P_sens=m * c["sens"], P_chem=m * c["chem"], P_total=m * (c["sens"] + c["chem"]),
                e2_heated=m * c["above_ign"] / heat_e2() / E2_FLOW,
                psat=_n2o_in(round(f.p_ox, -2), round(f.T_ox, 2))[3], cone=sw["cone"], film=sw["film"],
                u_sheet=sw["u_total"])


# =========================================================================== geometry
def geometry(v: V6) -> dict:
    R, rt, re = v.D_ch / 2, v.d_t / 2, v.d_exit / 2
    h = R - re
    V = math.pi * R * R * v.L_ch + math.pi / 3 * h * (R * R + R * re + re * re)
    At = area(v.d_t)
    return dict(V_c=V, L_star=V / At, CR=(R / rt) ** 2, port_ratio=(v.d_port / v.d_t) ** 2)


def spray_layout(v: V6, me: float) -> dict:
    """Spray geometry from the injector face (z) [m]: cone, N2O meeting point, wall hit, plug clearance."""
    sw = swirl(v, me)
    a, th, Rn, R = math.radians(sw["cone"] / 2), math.radians(v.hole_angle), v.d_swirl / 2, v.D_ch / 2
    z_m = (v.r_hole - Rn) / (math.tan(th) + math.tan(a))
    z_w = (R - Rn) / math.tan(a)
    r_pl = Rn + v.plug_z * math.tan(a)
    return dict(cone=sw["cone"], z_meet=z_m, r_meet=Rn + z_m * math.tan(a), z_wall=z_w, r_sheet_plug=r_pl,
                plug_clear=R + v.plug_recess - r_pl, plug_upstream=z_w - v.plug_z)


def contour(v: V6):
    """Inner contour points [mm]: steel (chamber, 45 deg cone, exit), CuCrZr disc, port; and z of the disc."""
    R, L, re, rt, rp = v.D_ch / 2e-3, v.L_ch * 1e3, v.d_exit / 2e-3, v.d_t / 2e-3, v.d_port / 2e-3
    z_conv = L + (R - re)
    z_disc = z_conv + 6.0
    rde = re + 0.25
    z_t0 = z_disc + (rde - rt)
    z_t1 = z_t0 + v.throat_land * 1e3
    z_end = z_disc + v.disc_t * 1e3
    r_end = min(rp - 0.1, rt + max(z_end - z_t1, 0) * math.tan(math.radians(15)))
    steel = [(0, R), (L, R), (z_conv, re), (z_disc, re)]
    disc = [(z_disc, rde), (z_t0, rt), (z_t1, rt), (z_end, r_end)]
    port = [(z_end, rp), (z_end + v.port_len * 1e3, rp)]
    return steel, disc, port, z_disc, z_end


# =========================================================================== test evaluation
def evaluate_test(v: V6, pc: float, p_ox: float, p_fu: float, T_ox: float, p_ring_ox: float | None = None,
                  p_ring_fu: float | None = None, mdot_o: float | None = None, mdot_f: float | None = None,
                  eta_nominal: float = 0.85) -> dict:
    """Compare a measured steady run with the model.

    Measured: chamber pressure, feed pressures upstream of the metering orifices, N2O temperature;
    optional ring pressures (ring ports) and flows. Missing flows are estimated from the metering
    orifice equations with the nominal Cds (at the measured ring pressure if given, else at the
    modelled one)."""
    f = Feed(p_ox=p_ox, p_fu=p_fu, T_ox=T_ox, eta=eta_nominal)
    pred = operating_point(v, f)
    # flows at the measured pc
    K = swirl_K(v)
    if p_ring_ox:
        mo_est = v.cd_n2o * area(v.d_n2o) * dyer_flux(p_ox, p_ring_ox, T_ox)
    else:
        mo_est = _n2o_side(v, f, pc)[0]
    if p_ring_fu:
        me_est = v.cd_eth * area(v.d_eth) * math.sqrt(2 * RHO_ETH * max(p_fu - p_ring_fu, 0))
    else:
        me_est = _eth_side(v, f, pc, K)[0]
    mo = mdot_o if mdot_o else mo_est
    me = mdot_f if mdot_f else me_est
    of = mo / me
    cstar_meas = pc * area(v.d_t) / (mo + me)
    cstar_ideal = combustion(of, pc, T_ox)["cstar"]
    h1 = _n2o_in(round(p_ox, -2), round(T_ox, 2))[1]
    out = dict(pred=pred, pc=pc, mo=mo, me=me, of=of, mo_est=not mdot_o, me_est=not mdot_f,
               cstar=cstar_meas, cstar_ideal=cstar_ideal, eta=cstar_meas / cstar_ideal,
               cd_n2o=None, cd_eth=None, cd_hole=None, x_ring=None, dp_swirl=None, dp_swirl_model=None)
    if p_ring_ox:
        out["x_ring"] = CP.PropsSI("Q", "P", p_ring_ox, "H", h1, N2O)
        if mdot_o:
            out["cd_n2o"] = mdot_o / (area(v.d_n2o) * dyer_flux(p_ox, p_ring_ox, T_ox))
            out["cd_hole"] = mdot_o / (v.n_holes * area(v.d_hole) * hem_flux(p_ring_ox, h1, pc)[0])
    if p_ring_fu:
        out["dp_swirl"] = p_ring_fu - pc
        out["dp_swirl_model"] = K * me ** 2
        if mdot_f:
            out["cd_eth"] = mdot_f / (area(v.d_eth) * math.sqrt(2 * RHO_ETH * max(p_fu - p_ring_fu, 0)))
    return out


# =========================================================================== CLI
def main():
    for v in (MAIN, LOW):
        r = operating_point(v, Feed())
        g = geometry(v)
        s = spray_layout(v, r["me"])
        print(f"{v.name}: pc {r['pc']/1e5:.1f} bar, {r['mdot']*1e3:.1f} g/s (N2O {r['mo']*1e3:.1f}, "
              f"EtOH {r['me']*1e3:.2f}), O/F {r['of']:.2f}, Tc {r['Tc']:.0f} K")
        print(f"   power hot gas / total {r['P_sens']/1e3:.0f} / {r['P_total']/1e3:.0f} kW, "
              f"E2 flow heated to 1000 K {r['e2_heated']*100:.1f} %")
        print(f"   N2O ring {r['p_ring_ox']/1e5:.1f} bar (vapour fraction {r['x_ring']:.2f}), "
              f"swirl dp {r['dp_swirl']/1e5:.1f} bar, cone {s['cone']:.0f} deg, N2O meets sheet at z {s['z_meet']*1e3:.1f} mm")
        print(f"   L* {g['L_star']:.2f} m, CR {g['CR']:.1f}, port/throat {g['port_ratio']:.2f}")


if __name__ == "__main__":
    main()
