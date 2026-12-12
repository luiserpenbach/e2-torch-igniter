# Torch igniter sizing and test evaluation

Streamlit app with two igniter types, chosen at the top of the sidebar:

| Type | Model | Files |
|------|-------|-------|
| **IGN-V6 swirl** | Metering orifices at the torch inlets (Dyer N2O, incompressible ethanol), N2O holes with two-phase HEM flow, ethanol pressure-swirl element (Abramovich / Bazarov), Cantera equilibrium c* with liquid propellant enthalpies, hot-gas / chemical power split | `ign_v6.py`, `app_v6.py` |
| **V1-V4 doublet** | Single unlike doublet: N2O SPI / HEM / Dyer, ethanol SPI, throat sizing, momentum ratio and spray angle | `torch_igniter.py`, `app.py` |

    pip install -r requirements.txt
    streamlit run app.py
    python ign_v6.py               # IGN-V6 main and low-flow design points
    python torch_igniter.py        # doublet design point + N2O temperature sweep

## IGN-V6 tabs

- **Design:** pick the configuration (Main, new E2 heads with the Ø7 port; Low-flow, old heads with the Ø5 port) and change orifices, Cds, injector, chamber and feed in the sidebar. Shows pc, flow, O/F, hot-gas / total power, the share of E2 flow the torch can heat to 1000 K, a chamber side cut with the swirl cone, N2O streams and plugs, the injector face, and the flow, power and spray tables. Warnings for a choking port, liquid N2O at the holes and pc above 25 bar.
- **Off-design:** sweep N2O temperature, feed pressure, N2O metering orifice Cd, E2 back pressure or c* efficiency; feed envelope (90-100 bar, 5-30 C); metering orifice trim map around the current sizes.
- **Test data:** enter or upload runs. CSV columns:
  `run, pc_bar, p_feed_ox_bar, p_feed_fu_bar, p_ring_ox_bar, p_ring_fu_bar, T_ox_C, mdot_ox_gs, mdot_fu_gs`.
  Feed pressures are upstream of the metering orifices; ring pressures are from the ring ports. Ring pressures and flows may be blank. For each run the app gives measured vs model pc, O/F and flow, the c* efficiency, and, where flows and ring pressures are given, the implied Cds of both metering orifices and the N2O holes, the N2O vapour fraction at the holes and the measured vs model swirl dp. Put the measured Cds and c* efficiency back into the sidebar for the next prediction.

The full IGN-V6 sizing study (power requirement, envelope, trim, drawings) is the notebook in `../ign_v6_sizing/`.

## Doublet notes

c*(O/F) comes from rocketcea if installed, otherwise from `CEA_TABLE` in torch_igniter.py
(V1 report values, replace with h2cea). Test CSV columns:
`run, pc_bar, p_ox_bar, p_fu_bar, T_ox_C, mdot_ox_gs, mdot_fu_gs` (flows may be blank).
