"""
IGN-V6 swirl torch igniter -- Streamlit pages, called from app.py when "IGN-V6 swirl" is selected.

Tabs
  Design      operating point, power, chamber side cut and injector-face spray layout
  Off-design  sweep one input; feed envelope; metering orifice trim map
  Test data   enter or upload measured runs and compare them with the model
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ign_v6 as v6

INK, MUTED, GRID = "#111111", "#8a8f98", "#ececec"
OX, FU, STEEL, CU, SPARK = "#c53030", "#2b6cb0", "#c9ced6", "#e0a96d", "#d69e2e"


def style(fig, h=420):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=50, r=20, t=40, b=40),
                      font=dict(size=12, color=INK), legend=dict(orientation="h", y=-0.18),
                      paper_bgcolor="white", plot_bgcolor="white")
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#d0d0d0")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#d0d0d0")
    return fig


# =========================================================================== cached model calls
@st.cache_data(show_spinner=False)
def c_point(v, f, pback=None, cd_n2o=None):
    return v6.operating_point(v, f, pback=pback, cd_n2o=cd_n2o)


@st.cache_data(show_spinner="Computing the feed envelope ...")
def c_envelope(v, f, ps, Ts):
    rows = []
    for p in ps:
        for T in Ts:
            r = v6.operating_point(v, replace(f, p_ox=p * 1e5, p_fu=p * 1e5, T_ox=T + 273.15))
            rows.append({"feed [bar]": p, "N2O [C]": T, "pc [bar]": r["pc"] / 1e5, "flow [g/s]": r["mdot"] * 1e3,
                         "O/F": r["of"], "N2O vapour fraction": r["x_ring"], "total power [kW]": r["P_total"] / 1e3})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Computing the trim map ...")
def c_trim(v, f, dns, des):
    of, pc = {}, {}
    for de in des:
        col = f"EtOH Ø{de:.2f}"
        of[col], pc[col] = [], []
        for dn in dns:
            r = v6.operating_point(replace(v, d_n2o=dn * 1e-3, d_eth=de * 1e-3), f)
            of[col].append(r["of"])
            pc[col].append(r["pc"] / 1e5)
    idx = [f"N2O Ø{d:.2f}" for d in dns]
    return pd.DataFrame(of, index=idx), pd.DataFrame(pc, index=idx)


@st.cache_data(show_spinner="Sweeping ...")
def c_sweep(v, f, name, values):
    out = []
    for x in values:
        if name == "Feed pressure [bar]":
            r = v6.operating_point(v, replace(f, p_ox=x * 1e5, p_fu=x * 1e5))
        elif name == "N2O temperature [C]":
            r = v6.operating_point(v, replace(f, T_ox=x + 273.15))
        elif name == "N2O metering orifice Cd":
            r = v6.operating_point(v, f, cd_n2o=x)
        elif name == "E2 back pressure [bar]":
            r = v6.operating_point(v, f, pback=x * 1e5)
        else:
            r = v6.operating_point(v, replace(f, eta=x))
        r["x"] = x
        out.append(r)
    return out


# =========================================================================== drawing
def side_cut(v: v6.V6, lay: dict) -> go.Figure:
    steel, disc, port, z_disc, z_end = v6.contour(v)
    R, w, Rn = v.D_ch / 2e-3, v.wall * 1e3, v.d_swirl / 2e-3
    fig = go.Figure()

    def poly(pts, fill, line, name, show):
        xs, ys = zip(*(pts + [pts[0]]))
        fig.add_scatter(x=xs, y=ys, fill="toself", fillcolor=fill, line=dict(color=line, width=1),
                        mode="lines", name=name, showlegend=show, hoverinfo="skip")

    for k, s in enumerate((1, -1)):
        body = [(z, s * r) for z, r in steel] + [(z_disc, s * (steel[-1][1] + w)), (steel[2][0], s * (steel[2][1] + w)),
                                                 (steel[1][0], s * (R + w)), (-8, s * (R + w)), (-8, 0), (0, 0)]
        poly(body, STEEL, "#59606b", "316L body", k == 0)
        dpts = [(z, s * r) for z, r in disc] + [(z_end, s * 18), (z_disc, s * 18)]
        poly(dpts, CU, "#8a5a2b", "CuCrZr throat disc", k == 0)
        rp = port[0][1]
        poly([(port[0][0], s * rp), (port[1][0], s * rp), (port[1][0], s * (rp + 4)), (port[0][0], s * (rp + 4))],
             "#e8eaee", "#59606b", "E2 ignition port", k == 0)
        zw = lay["z_wall"] * 1e3
        fig.add_scatter(x=[0, zw], y=[s * Rn, s * R], mode="lines", line=dict(color=FU, width=3),
                        name=f"ethanol cone {lay['cone']:.0f} deg", showlegend=k == 0)
        rh, th, zm = v.r_hole * 1e3, math.radians(v.hole_angle), lay["z_meet"] * 1e3
        z2 = 1.6 * zm
        fig.add_scatter(x=[0, z2], y=[s * rh, s * (rh - z2 * math.tan(th))], mode="lines+markers",
                        line=dict(color=OX, width=3), marker=dict(symbol=["circle", "arrow"], size=[1, 12], angleref="previous"),
                        name="N2O streams (turned into the cut)", showlegend=k == 0)
        fig.add_scatter(x=[zm], y=[s * lay["r_meet"] * 1e3], mode="markers", marker=dict(color=OX, size=9),
                        name="N2O meets sheet", showlegend=k == 0)
        pz, re_ = v.plug_z * 1e3, R + v.plug_recess * 1e3
        poly([(pz - 1.5, s * re_), (pz + 1.5, s * re_), (pz + 1.5, s * (R + w + 6)), (pz - 1.5, s * (R + w + 6))],
             "#7f7f7f", "#333", "spark plug", k == 0)
        fig.add_scatter(x=[pz], y=[s * re_], mode="markers", marker=dict(symbol="star", size=14, color=SPARK,
                        line=dict(color="#333", width=1)), name="electrode", showlegend=k == 0)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="r [mm]")
    fig.update_xaxes(title="z from injector face [mm]", range=[-10, z_end + 25])
    fig.update_layout(title="Side cut")
    return style(fig, 420)


def face_view(v: v6.V6, lay: dict, holes_az) -> go.Figure:
    fig = go.Figure()
    t = np.linspace(0, 2 * np.pi, 120)
    R = v.D_ch / 2e-3

    def circ(r, **kw):
        fig.add_scatter(x=r * np.cos(t), y=r * np.sin(t), mode="lines", hoverinfo="skip", **kw)

    circ(R, line=dict(color="#59606b"), name="chamber", showlegend=False)
    circ(v.D_swirl_ch / 2e-3, line=dict(color=FU, dash="dash", width=1), name="swirl chamber")
    circ(lay["r_meet"] * 1e3, line=dict(color=OX, dash="dot", width=1.5), name="N2O meets sheet")
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(color=FU, size=12), name="swirl nozzle")
    for az in holes_az:
        a = math.radians(az)
        x, y = v.r_hole * 1e3 * math.cos(a), v.r_hole * 1e3 * math.sin(a)
        fig.add_annotation(x=0.55 * x, y=0.55 * y, ax=x, ay=y, xref="x", yref="y", axref="x", ayref="y",
                           arrowhead=2, arrowcolor=OX, showarrow=True, text="")
        fig.add_scatter(x=[x], y=[y], mode="markers", marker=dict(color=OX, size=10), showlegend=False, hoverinfo="skip")
    rp = R + v.plug_recess * 1e3
    fig.add_scatter(x=[rp, -rp], y=[0, 0], mode="markers", marker=dict(symbol="star", size=16, color=SPARK,
                    line=dict(color="#333", width=1)), name="spark plugs")
    lim = R + 4
    fig.update_xaxes(range=[-lim, lim], visible=False)
    fig.update_yaxes(range=[-lim, lim], scaleanchor="x", scaleratio=1, visible=False)
    fig.update_layout(title="Injector face")
    return style(fig, 420)


# =========================================================================== page
def render():
    sb = st.sidebar
    preset = sb.selectbox("Configuration", list(v6.PRESETS), help="Main: new E2 heads with the Ø7 port. "
                          "Low-flow: old E2 heads with the Ø5 port.")
    b = v6.PRESETS[preset]
    k = preset  # widget keys per preset, so switching preset restores its values
    mm = lambda x: x * 1e3

    sb.markdown("### Metering orifices")
    c1, c2 = sb.columns(2)
    d_n2o = c1.number_input("N2O [mm]", 0.2, 1.5, mm(b.d_n2o), 0.01, format="%.2f", key=k + "dn")
    d_eth = c2.number_input("EtOH [mm]", 0.1, 1.0, mm(b.d_eth), 0.01, format="%.2f", key=k + "de")
    cd_n2o = c1.number_input("Cd N2O (Dyer)", 0.5, 1.1, b.cd_n2o, 0.01, key=k + "cdn")
    cd_eth = c2.number_input("Cd EtOH", 0.4, 1.0, b.cd_eth, 0.01, key=k + "cde")

    with sb.expander("Injector", expanded=False):
        c1, c2 = st.columns(2)
        n_holes = c1.number_input("N2O holes", 1, 8, b.n_holes, 1, key=k + "nh")
        d_hole = c2.number_input("Hole Ø [mm]", 0.5, 2.0, mm(b.d_hole), 0.05, key=k + "dh")
        r_hole = c1.number_input("Hole radius [mm]", 2.0, 10.0, mm(b.r_hole), 0.1, key=k + "rh")
        hole_angle = c2.number_input("Hole angle [deg]", 0.0, 60.0, b.hole_angle, 1.0, key=k + "ha")
        cd_hole = c1.number_input("Cd holes (HEM)", 0.4, 1.0, b.cd_hole, 0.01, key=k + "cdh")
        d_swirl = c2.number_input("Swirl nozzle [mm]", 0.5, 2.0, mm(b.d_swirl), 0.05, key=k + "dsw")
        swirl_arm = c1.number_input("Inlet arm [mm]", 1.0, 6.0, mm(b.swirl_arm), 0.1, key=k + "arm")
        d_in = c2.number_input("Inlet Ø [mm]", 0.5, 2.0, mm(b.d_swirl_inlet), 0.05, key=k + "din")
        D_sw = c1.number_input("Swirl chamber Ø [mm]", 2.0, 12.0, mm(b.D_swirl_ch), 0.1, key=k + "Dsw")
        plug_z = c2.number_input("Plug plane z [mm]", 1.0, 10.0, mm(b.plug_z), 0.5, key=k + "pz")

    with sb.expander("Chamber and throat", expanded=False):
        c1, c2 = st.columns(2)
        d_t = c1.number_input("Throat [mm]", 2.0, 8.0, mm(b.d_t), 0.05, key=k + "dt")
        d_port = c2.number_input("E2 port [mm]", 3.0, 10.0, mm(b.d_port), 0.5, key=k + "dp")
        D_ch = c1.number_input("Chamber Ø [mm]", 8.0, 40.0, mm(b.D_ch), 0.5, key=k + "Dch")
        L_ch = c2.number_input("Cylinder length [mm]", 10.0, 150.0, mm(b.L_ch), 1.0, key=k + "Lch")
        d_exit = c1.number_input("Steel exit [mm]", 5.0, 20.0, mm(b.d_exit), 0.5, key=k + "dx")
        wall = c2.number_input("Wall [mm]", 1.0, 6.0, mm(b.wall), 0.5, key=k + "w")

    sb.markdown("### Feed")
    c1, c2 = sb.columns(2)
    p_ox = c1.number_input("N2O feed [bar]", 40.0, 150.0, 95.0, 1.0, key=k + "pox")
    p_fu = c2.number_input("EtOH feed [bar]", 40.0, 150.0, 95.0, 1.0, key=k + "pfu")
    T_ox = c1.number_input("N2O temp [C]", -10.0, 35.0, 15.0, 1.0, key=k + "Tox")
    eta = c2.number_input("c* efficiency", 0.5, 1.0, 0.85, 0.01, key=k + "eta")

    v = replace(b, d_n2o=d_n2o * 1e-3, d_eth=d_eth * 1e-3, cd_n2o=cd_n2o, cd_eth=cd_eth, n_holes=int(n_holes),
                d_hole=d_hole * 1e-3, r_hole=r_hole * 1e-3, hole_angle=hole_angle, cd_hole=cd_hole,
                d_swirl=d_swirl * 1e-3, swirl_arm=swirl_arm * 1e-3, d_swirl_inlet=d_in * 1e-3, D_swirl_ch=D_sw * 1e-3,
                plug_z=plug_z * 1e-3, d_t=d_t * 1e-3, d_port=d_port * 1e-3, D_ch=D_ch * 1e-3, L_ch=L_ch * 1e-3,
                d_exit=d_exit * 1e-3, wall=wall * 1e-3)
    f = v6.Feed(p_ox=p_ox * 1e5, p_fu=p_fu * 1e5, T_ox=T_ox + 273.15, eta=eta)

    st.markdown("## IGN-V6 swirl torch igniter")
    st.caption("Metering orifices at the torch inlets set the flows; N2O flashes and enters through the holes "
               "two-phase; ethanol through a pressure-swirl element. c* from Cantera equilibrium (liquid N2O and "
               "ethanol enthalpies).")
    try:
        r = c_point(v, f)
    except ValueError as ex:
        st.error(f"No operating point for these inputs ({ex}). Check that the N2O holes are large enough: "
                 "if the N2O manifold rises above the vapour pressure the N2O arrives liquid.")
        return
    g = v6.geometry(v)
    lay = v6.spray_layout(v, r["me"])
    tab_d, tab_o, tab_t = st.tabs(["Design", "Off-design", "Test data"])

    # ------------------------------------------------------------------ design
    with tab_d:
        m = st.columns(6)
        m[0].metric("Chamber pressure", f"{r['pc'] / 1e5:.1f} bar")
        m[1].metric("Total flow", f"{r['mdot'] * 1e3:.1f} g/s")
        m[2].metric("O/F", f"{r['of']:.2f}")
        m[3].metric("Hot-gas / total power", f"{r['P_sens'] / 1e3:.0f} / {r['P_total'] / 1e3:.0f} kW")
        m[4].metric("E2 flow heated to 1000 K", f"{r['e2_heated'] * 100:.1f} %",
                    help="Share of 1 kg/s E2 propellant (O/F 4) the hot gas can bring to 1000 K. An estimate, "
                         "not a validated ignition threshold. Target about 8 %.")
        m[5].metric("Port / throat area", f"{g['port_ratio']:.2f}", help="Keep at or above 1.64 so the port does not choke.")
        if g["port_ratio"] < v6.PORT_THROAT_AREA_MIN:
            st.warning("The E2 port is less than 1.64 times the throat area: the port may become the throat.")
        if r["x_ring"] < 0:
            st.warning("The N2O reaches the holes as liquid (manifold above vapour pressure). Enlarge the holes.")
        if r["pc"] > 25e5:
            st.warning("Chamber pressure above the 25 bar limit.")

        left, right = st.columns([2.2, 1])
        left.plotly_chart(side_cut(v, lay), width="stretch")
        n = int(n_holes)
        az0 = 90 if n == 2 else 45
        right.plotly_chart(face_view(v, lay, [az0 + i * 360 / n for i in range(n)]), width="stretch")

        c1, c2, c3 = st.columns(3)
        c1.markdown("**Flows**")
        c1.dataframe(pd.DataFrame([
            ("N2O / EtOH flow", f"{r['mo'] * 1e3:.2f} / {r['me'] * 1e3:.2f} g/s"),
            ("N2O ring pressure", f"{r['p_ring_ox'] / 1e5:.1f} bar"),
            ("N2O vapour fraction at the holes", f"{r['x_ring']:.2f}"),
            ("N2O vapour pressure", f"{r['psat'] / 1e5:.1f} bar"),
            ("Hole dp / pc", f"{(r['p_ring_ox'] - r['pc']) / r['pc']:.2f}"),
            ("Hole exit velocity", f"{r['v_hole']:.0f} m/s"),
            ("EtOH ring pressure / swirl dp", f"{r['p_ring_fu'] / 1e5:.1f} / {r['dp_swirl'] / 1e5:.1f} bar"),
        ], columns=["", "value"]), hide_index=True, width="stretch")
        c2.markdown("**Combustion and power**")
        c2.dataframe(pd.DataFrame([
            ("Tc (equilibrium)", f"{r['Tc']:.0f} K"),
            ("c* ideal / used", f"{r['cstar_ideal']:.0f} / {r['cstar']:.0f} m/s"),
            ("Hot-gas power", f"{r['P_sens'] / 1e3:.0f} kW"),
            ("Chemical power (H2, CO)", f"{r['P_chem'] / 1e3:.0f} kW"),
            ("Propellant per 1.5 s start", f"{r['mdot'] * 1.5e3:.0f} g"),
            ("L* / contraction ratio", f"{g['L_star']:.2f} m / {g['CR']:.1f}"),
        ], columns=["", "value"]), hide_index=True, width="stretch")
        c3.markdown("**Spray layout**")
        c3.dataframe(pd.DataFrame([
            ("Spray cone / film", f"{lay['cone']:.0f} deg / {r['film'] * 1e3:.2f} mm"),
            ("N2O meets sheet", f"z {lay['z_meet'] * 1e3:.1f} mm, r {lay['r_meet'] * 1e3:.1f} mm"),
            ("Sheet hits wall", f"z {lay['z_wall'] * 1e3:.1f} mm"),
            ("Plug electrode to sheet", f"{lay['plug_clear'] * 1e3:.1f} mm"),
            ("Plug plane upstream of wall hit", f"{lay['plug_upstream'] * 1e3:.1f} mm"),
            ("Momentum ratio N2O / EtOH", f"{r['mo'] * r['v_hole'] / (r['me'] * r['u_sheet']):.1f}"),
        ], columns=["", "value"]), hide_index=True, width="stretch")

    # ------------------------------------------------------------------ off-design
    with tab_o:
        c1, c2, c3 = st.columns([2, 1, 1])
        pname = c1.selectbox("Sweep", ["N2O temperature [C]", "Feed pressure [bar]", "N2O metering orifice Cd",
                                       "E2 back pressure [bar]", "c* efficiency"])
        rng = {"N2O temperature [C]": (0.0, 30.0), "Feed pressure [bar]": (80.0, 110.0),
               "N2O metering orifice Cd": (0.7, 0.97), "E2 back pressure [bar]": (15.0, 30.0),
               "c* efficiency": (0.7, 0.95)}[pname]
        lo = c2.number_input("from", value=rng[0], key="sw_lo")
        hi = c3.number_input("to", value=rng[1], key="sw_hi")
        xs = tuple(np.linspace(lo, hi, 7).round(3))
        res = c_sweep(v, f, pname, xs)
        fig = make_subplots(rows=2, cols=2, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=("Chamber pressure [bar]", "O/F", "Flow [g/s]", "Power [kW]"))
        fig.add_scatter(x=xs, y=[q["pc"] / 1e5 for q in res], line=dict(color=INK), name="pc", row=1, col=1)
        fig.add_hline(y=25, line=dict(color=OX, dash="dash", width=1), row=1, col=1)
        fig.add_scatter(x=xs, y=[q["of"] for q in res], line=dict(color=INK), name="O/F", row=1, col=2)
        fig.add_hrect(y0=3.0, y1=3.5, fillcolor="green", opacity=0.08, line_width=0, row=1, col=2)
        fig.add_scatter(x=xs, y=[q["mo"] * 1e3 for q in res], line=dict(color=OX), name="N2O", row=2, col=1)
        fig.add_scatter(x=xs, y=[q["me"] * 1e3 for q in res], line=dict(color=FU), name="EtOH", row=2, col=1)
        fig.add_scatter(x=xs, y=[q["P_total"] / 1e3 for q in res], line=dict(color=INK), name="total power", row=2, col=2)
        fig.add_scatter(x=xs, y=[q["P_sens"] / 1e3 for q in res], line=dict(color=INK, dash="dot"), name="hot-gas power", row=2, col=2)
        fig.update_xaxes(title=pname, row=2)
        st.plotly_chart(style(fig, 560), width="stretch")

        st.markdown("**Feed envelope** (both feeds at the same pressure)")
        env = c_envelope(v, f, (90.0, 95.0, 100.0), (5.0, 15.0, 30.0))
        st.dataframe(env.round(2), hide_index=True, width="stretch")

        st.markdown("**Metering orifice trim map** at the sidebar feed: O/F (left) and pc in bar (right)")
        dns = tuple(round(d_n2o + s, 2) for s in (-0.02, 0.0, 0.02))
        des = tuple(round(d_eth + s, 2) for s in (-0.02, 0.0, 0.02))
        of_map, pc_map = c_trim(v, f, dns, des)
        c1, c2 = st.columns(2)
        c1.dataframe(of_map.round(2), width="stretch")
        c2.dataframe(pc_map.round(1), width="stretch")

    # ------------------------------------------------------------------ test data
    with tab_t:
        st.markdown(
            "Enter measured steady runs or upload a CSV with the same columns. Feed pressures are measured "
            "upstream of the metering orifices; ring pressures come from the ring ports (test articles). "
            "Ring pressures and flows are optional: a missing flow is estimated from the metering orifice "
            f"with the sidebar Cds. The throat is the sidebar throat (**{d_t:.2f} mm**); enter the measured one.")
        cols = ["run", "pc_bar", "p_feed_ox_bar", "p_feed_fu_bar", "p_ring_ox_bar", "p_ring_fu_bar",
                "T_ox_C", "mdot_ox_gs", "mdot_fu_gs"]
        up = st.file_uploader("CSV", type="csv", key="v6csv")
        if up is not None:
            df0 = pd.read_csv(up)
        else:
            df0 = pd.DataFrame([["example-1", 19.5, 95.0, 95.0, 24.5, 24.8, 15.0, 27.0, 8.4],
                                ["example-2", 22.0, 95.0, 95.0, None, None, 6.0, None, None]], columns=cols)
        df = st.data_editor(df0, num_rows="dynamic", width="stretch", key="v6tests")

        def opt(x, s=1.0):
            return float(x) * s if pd.notna(x) and x != "" else None

        out = []
        for _, row in df.iterrows():
            try:
                e = v6.evaluate_test(v, pc=float(row.pc_bar) * 1e5, p_ox=float(row.p_feed_ox_bar) * 1e5,
                                     p_fu=float(row.p_feed_fu_bar) * 1e5, T_ox=float(row.T_ox_C) + 273.15,
                                     p_ring_ox=opt(row.p_ring_ox_bar, 1e5), p_ring_fu=opt(row.p_ring_fu_bar, 1e5),
                                     mdot_o=opt(row.mdot_ox_gs, 1e-3), mdot_f=opt(row.mdot_fu_gs, 1e-3),
                                     eta_nominal=eta)
            except Exception:  # incomplete or infeasible row
                continue
            p = e["pred"]
            out.append(dict(
                run=row.run, pc_meas=e["pc"] / 1e5, pc_model=p["pc"] / 1e5, pc_err_pct=(e["pc"] / p["pc"] - 1) * 100,
                of_meas=e["of"], of_model=p["of"], mdot_meas=(e["mo"] + e["me"]) * 1e3, mdot_model=p["mdot"] * 1e3,
                flows_estimated=("ox " if e["mo_est"] else "") + ("fu" if e["me_est"] else ""),
                cstar_meas=e["cstar"], cstar_ideal=e["cstar_ideal"], eta_cstar=e["eta"],
                cd_n2o_orifice=e["cd_n2o"], cd_eth_orifice=e["cd_eth"], cd_n2o_holes=e["cd_hole"],
                x_ring=e["x_ring"], swirl_dp_meas=e["dp_swirl"] / 1e5 if e["dp_swirl"] else None,
                swirl_dp_model=e["dp_swirl_model"] / 1e5 if e["dp_swirl_model"] else None))
        if not out:
            st.info("No complete rows yet.")
            return
        res_df = pd.DataFrame(out)
        st.dataframe(res_df.round(3), hide_index=True, width="stretch")
        st.caption("eta_cstar = measured c* / ideal c* at the measured O/F. cd_* = discharge coefficient that "
                   "reproduces the measured flow (needs the flow and the ring pressure). x_ring = N2O vapour "
                   "fraction at the holes. swirl_dp_model = swirl theory at the measured ethanol flow.")
        c1, c2 = st.columns(2)
        f1 = go.Figure()
        lim = [0, max(res_df.pc_meas.max(), res_df.pc_model.max()) * 1.15]
        f1.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=MUTED, dash="dash"), name="1:1")
        f1.add_scatter(x=res_df.pc_model, y=res_df.pc_meas, mode="markers+text", text=res_df.run,
                       textposition="top center", marker=dict(color=INK, size=9), name="runs")
        f1.update_xaxes(title="Model pc [bar]")
        f1.update_yaxes(title="Measured pc [bar]")
        f1.update_layout(title="Chamber pressure")
        c1.plotly_chart(style(f1, 380), width="stretch")
        f2 = go.Figure()
        f2.add_bar(x=res_df.run, y=res_df.eta_cstar, marker_color=INK, name="c* efficiency")
        f2.add_hline(y=eta, line=dict(color=OX, dash="dash"), annotation_text="nominal")
        f2.update_yaxes(title="c* efficiency [-]", range=[0, 1.1])
        f2.update_layout(title="c* efficiency")
        c2.plotly_chart(style(f2, 380), width="stretch")
        cd_cols = ["cd_n2o_orifice", "cd_eth_orifice", "cd_n2o_holes"]
        if res_df[cd_cols].notna().any().any():
            f3 = go.Figure()
            for c, col, ref in zip(cd_cols, (OX, FU, MUTED), (cd_n2o, cd_eth, cd_hole)):
                f3.add_bar(x=res_df.run, y=res_df[c], name=c, marker_color=col)
            f3.update_layout(title="Implied discharge coefficients", barmode="group")
            st.plotly_chart(style(f3, 360), width="stretch")
        st.download_button("Download results CSV", res_df.to_csv(index=False), "ign_v6_test_comparison.csv")
