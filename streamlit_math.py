"""Math model tab — Wang 2015 equation/diagram explainer for Streamlit.

Renders four sub-sections:
  1. Block diagram of the coupled subsystems (Mermaid)
  2. State vector layout (table)
  3. Equation set, grouped by subsystem, with paper cross-refs (st.latex)
  4. Parameter reference (table built from the dataclass fields)

Pulled into streamlit_app.py via `streamlit_math.render_math_tab()`.
"""

from __future__ import annotations

from dataclasses import fields

import pandas as pd
import streamlit as st

from labor_sim.parameters import (
    CardiovascularParams,
    MetabolicParams,
    Parameters,
    RegulationParams,
)


# --------------------------------------------------------------------------- #
# Section 1 — Architecture diagram
# --------------------------------------------------------------------------- #


# Graphviz DOT — rendered natively by st.graphviz_chart (client-side; no graphviz
# binary or extra package needed). ASCII labels so it renders on any font.
_DOT_BLOCK_DIAGRAM = r"""
digraph model {
  rankdir=TB;
  bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#eef3f8",
        fontname="Helvetica", fontsize=10, color="#8fa3b5"];
  edge [fontname="Helvetica", fontsize=8, color="#5a6b7b"];

  subgraph cluster_mat {
    label="Maternal circulation (Eqs 1-10)"; fontname="Helvetica"; fontsize=11;
    style="rounded,filled"; fillcolor="#fbeeee"; color="#c0392b";
    Mh [label="Heart_m"]; Ma [label="Artery p_m,a"];
    Mv [label="Vein p_m,v"]; UT [label="Uterine / IVS p_ut"];
    Mh -> Ma; Ma -> Mv; Ma -> UT [label="R_ivs"]; UT -> Mv; Mv -> Mh;
  }

  subgraph cluster_fet {
    label="Fetal circulation + metabolism (Eqs 11-31)"; fontname="Helvetica"; fontsize=11;
    style="rounded,filled"; fillcolor="#eef7ee"; color="#2a7d34";
    Fh [label="Heart_f"]; Fa [label="Artery p_a"]; Fc [label="Cerebral p_c"];
    Fv [label="Vein p_v"]; UM [label="Umbilical p_um"];
    Fh -> Fa; Fa -> Fc [label="R_c,a"]; Fa -> Fv [label="R_nc"];
    Fa -> UM [label="R_um,a"]; UM -> Fv; Fc -> Fv; Fv -> Fh;
  }

  subgraph cluster_reg {
    label="Neural regulation (Eqs 32-51)"; fontname="Helvetica"; fontsize=11;
    style="rounded,filled"; fillcolor="#eef0f7"; color="#34495e";
    BARO [label="Baroreceptor f_br"]; CHEMO [label="Chemoreceptor f_cr"];
    SYM [label="Sympathetic (a/b)"]; VAG [label="Vagal f_va"];
    HRP [label="Heart period\nT = T_0 + dT_s + dT_va"];
    BARO -> SYM; CHEMO -> SYM; CHEMO -> VAG; SYM -> HRP; VAG -> HRP;
  }

  UT -> UM [label="placental diffusion (O2/CO2)", penwidth=2, color="#8e44ad"];
  UT -> UM [label="occluder R_um,a(t)", style=dashed, color="#c0392b"];
  Fa -> BARO [label="p_a, P_O2, P_CO2", style=dashed];
  HRP -> Fh [label="modulates", style=dashed];
  SYM -> Fa [label="modulates", style=dashed];
}
"""


# --------------------------------------------------------------------------- #
# Section 2 — State vector
# --------------------------------------------------------------------------- #


_STATE_TABLE = [
    # Cardiovascular (Eqs 1–10)
    ("CV",  0, "V_h_f",   "ml",      "Fetal heart volume"),
    ("CV",  1, "V_h_m",   "ml",      "Maternal heart volume"),
    ("CV",  2, "p_m_a",   "mmHg",    "Maternal arterial pressure"),
    ("CV",  3, "p_m_v",   "mmHg",    "Maternal venous pressure"),
    ("CV",  4, "p_ut",    "mmHg",    "Uterine / intervillous space pressure"),
    ("CV",  5, "p_a",     "mmHg",    "Fetal arterial pressure (pulsatile)"),
    ("CV",  6, "p_v",     "mmHg",    "Fetal venous pressure"),
    ("CV",  7, "p_c",     "mmHg",    "Fetal cerebral pressure"),
    ("CV",  8, "p_um",    "mmHg",    "Umbilical compartment pressure"),
    # Metabolic O2/CO2 (Eqs 11–23)
    ("Met", 9,  "O2_ivs", "ml O2/ml", "Intervillous space O2 concentration"),
    ("Met", 10, "O2_um",  "ml O2/ml", "Umbilical O2 concentration"),
    ("Met", 11, "O2_c",   "ml O2/ml", "Cerebral O2 concentration"),
    ("Met", 12, "O2_nc",  "ml O2/ml", "Fetal systemic O2 concentration"),
    ("Met", 13, "CO2_um", "ml CO2/ml","Umbilical CO2 concentration"),
    ("Met", 14, "CO2_c",  "ml CO2/ml","Cerebral CO2 concentration"),
    ("Met", 15, "CO2_nc", "ml CO2/ml","Fetal systemic CO2 concentration"),
    # Glycolysis / pH (Eqs 27–31)
    ("Gly", 16, "GL_nc",  "mM",      "Systemic glucose"),
    ("Gly", 17, "PY_nc",  "mM",      "Systemic pyruvate"),
    ("Gly", 18, "LA_nc",  "mM",      "Systemic lactate"),
    ("Gly", 19, "H_nc",   "nM",      "Systemic H⁺ (→ pH = −log₁₀)"),
    # Neural regulation (Eqs 32–51)
    ("Reg", 20, "R_c_a",   "mmHg·s/ml", "Cerebral arterial resistance (autoregulated)"),
    ("Reg", 21, "DT_va",   "s",         "Vagal contribution to heart period"),
    ("Reg", 22, "DT_s",    "s",         "Sympathetic contribution to heart period"),
    ("Reg", 23, "f_br",    "1/s",       "Baroreceptor afferent firing rate"),
    ("Reg", 24, "f_cr",    "1/s",       "Chemoreceptor afferent firing rate"),
    ("Reg", 25, "p_a_bar", "mmHg",      "MABP (low-pass-filtered p_a)"),
    ("Reg", 26, "f_sa_o",  "1/s",       "α-sympathetic offset (Eq 48)"),
    ("Reg", 27, "f_sb_o",  "1/s",       "β-sympathetic offset (Eq 48)"),
]


# --------------------------------------------------------------------------- #
# Section 3 — Equations
# --------------------------------------------------------------------------- #


def _render_equations() -> None:
    st.markdown("### Cardiovascular (Eqs 1–10)")
    st.markdown("Lumped electrical-circuit analog. Pressures ↔ voltages, flows ↔ currents.")
    st.latex(r"C_i \frac{dp_i}{dt} = q_{\text{in}} - q_{\text{out}} \qquad \text{(Eq 3)}")
    st.latex(
        r"\frac{dV_h}{dt} = \mathbb{1}_{p_h < p_v}\, q_v - \mathbb{1}_{p_h > p_a}\, q_a "
        r"\qquad \text{(Eq 4)}"
    )
    st.latex(
        r"p_h = a_h (V_h - b_h)^2 + (c_h(t) V_h - d_h)\, g_h(t) \qquad \text{(Eq 5)}"
    )
    st.caption(
        "Activation $g_h(t) = f_h(t)/f_h(t_p)$. Heart-rate-dependent constants from "
        "Olufsen 2004: peak time $t_p(H)$ (Eq 8), peak amplitude $p_p(H)$ (Eq 9), "
        "valve closure $\\beta_h(H) = (n+m)/n \\cdot t_p$ (Eq 10). Algebraic identity: "
        "$f_h(t_p) = p_p$ exactly, so $g_h$ normalises cleanly to $[0,1]$."
    )

    st.markdown("### Oxygen transport (Eqs 11–17)")
    st.latex(
        r"\frac{d([O_2]_{ivs} V_{ivs})}{dt} = q_{ivs}\,([O_2]_{m,a} - [O_2]_{ivs}) - S_{O_2,d}"
        r"\qquad \text{(Eq 11)}"
    )
    st.latex(
        r"\frac{d([O_2]_{um} V_{um})}{dt} = q_{um,a}([O_2]_a - [O_2]_{um}) + S_{O_2,d}"
        r"\qquad \text{(Eq 12)}"
    )
    st.latex(
        r"\frac{d([O_2]_i V_i)}{dt} = q_i([O_2]_a - [O_2]_i) - O_{met,i}\quad i\in\{c, nc\}"
        r"\qquad \text{(Eqs 13–14)}"
    )
    st.latex(
        r"[O_2]_a = \frac{[O_2]_{um} q_{um,a} + [O_2]_c q_{c,a} + [O_2]_{nc} q_{nc}}{q_a}"
        r"\qquad \text{(Eq 15)}"
    )
    st.latex(r"S_{O_2,d} = D\,(P_{O_2,ivs} - P_{O_2,um}) \qquad \text{(Eq 16)}")
    st.latex(
        r"[O_2] = \frac{\alpha_b\,\mathrm{Hb}(P^3 + c_2 P)}{P^3 + c_2 P + c_1}"
        r" + \beta_d\, P \qquad \text{(Eq 17, rearranged for stability)}"
    )
    st.caption(
        "Hypoxic switch on metabolic uptake (paragraph after Eq 17): "
        "$O_{met} = O_{met,0}$ when $[O_2] \\ge [O_2]_{th}$; else "
        "$O_{met} = O_{met,0} + K_{th}([O_2] - [O_2]_{th})$, clamped to ≥ 0."
    )
    st.caption(
        "**Deviation in this implementation** — `S_O2_d` and `S_CO2_d` are "
        "additionally gated by `q_um_a / q_um_baseline` so that placental "
        "exchange collapses when the cord is occluded. Wang's published "
        "Eq 16 has the diffusion unconditional, which prevented CO₂ retention "
        "and O₂ depletion during UCO. See `metabolic.py` for the gate."
    )

    st.markdown("### Carbon dioxide & pH (Eqs 18–23)")
    st.latex(
        r"\frac{d([CO_2]_{um} V_{um})}{dt} = q_{um,a}([CO_2]_a - [CO_2]_{um})"
        r" + D_{CO_2}(P_{CO_2,ivs} - P_{CO_2,um}) \qquad \text{(Eq 18)}"
    )
    st.latex(
        r"\frac{d([CO_2]_i V_i)}{dt} = q_i([CO_2]_a - [CO_2]_i) + M_i + M_{pH}\delta_{i,nc}"
        r"\qquad \text{(Eqs 19–20)}"
    )
    st.latex(
        r"M_{pH} = 0.1\,\frac{([H^+] - 40)^2}{1 + ([H^+] - 40)^2} \qquad \text{(Eq 22)}"
    )
    st.latex(r"[CO_2] = K_{CO_2}\,P_{CO_2} + k_{CO_2} \qquad \text{(Eq 23)}")

    st.markdown("### Glycolysis & H⁺ dynamics (Eqs 27–31)")
    st.caption(
        "Simplified Cabrera 1998 / D'Angelo & Papelier 2005 pathway. "
        "Only the fetal systemic compartment has dynamic concentrations; "
        "cerebral and umbilical [GL], [PY], [LA] are held constant per "
        "Wang §below Eq 29."
    )
    st.latex(
        r"V\,\frac{d[GL]}{dt} = q([GL]_a - [GL]) + K_1 - K_2[GL] \qquad \text{(Eq 27)}"
    )
    st.latex(
        r"V\,\frac{d[PY]}{dt} = q([PY]_a - [PY]) + K_3[GL] - K_4[PY] + K_5[LA] "
        r"\qquad \text{(Eq 28)}"
    )
    st.latex(
        r"V\,\frac{d[LA]}{dt} = q([LA]_a - [LA]) + K_6[PY] - K_5[LA] + K_{10}[H^+]"
        r"\qquad \text{(Eq 30)}"
    )
    st.latex(
        r"V\,\frac{d[H^+]}{dt} = q([H^+]_a - [H^+]) + K_7[LA] + K_8[CO_2] - K_9"
        r"\qquad \text{(Eq 31)}"
    )
    st.caption(
        "**Deviations from Table 3** (retuning for active lactate acidemia and baseline-pH stability): "
        "`K_7 = 0.5` (was 55×10⁻⁶) so the lactate channel of acidemia is "
        "actually active; `K_9 = 2.27` (was 15) so baseline pH stays at 7.40 "
        "with the new K_7; `K_CO2 = 0.0024 / k_CO2 = 0.072` (Khoo 1982 units, "
        "Table 3 published 0.244 / 0.007 gives unphysical [CO₂])."
    )

    st.markdown("### Neural regulation (Eqs 32–51)")
    st.latex(
        r"\frac{dR_{c,a}}{dt} = \frac{R^*_{c,a} - R_{c,a}}{\tau_{Rc}} \qquad \text{(Eq 32)}"
    )
    st.latex(
        r"\Delta c = G_c \ln\!\left(\frac{f_{s\beta} - f_{s,\min} + f_{s,1}}{f_{s,1}}\right)"
        r"\qquad \text{(Eq 34, contractility)}"
    )
    st.latex(
        r"\frac{d\Delta T_{va}}{dt} = \frac{-\Delta T_{va} + \bar G_{T,va}(f_{va} - f_{va,\text{base}})}"
        r"{\tau_{T,va}} \qquad \text{(Eq 37)}"
    )
    st.latex(
        r"\frac{d\Delta T_s}{dt} = \frac{-\Delta T_s + \bar G_{T,s}(f_s - f_{s,\text{base}})"
        r" + G'_{T,s}(f_s - f_{s,\text{base}})}{\tau_{T,s}} \qquad \text{(Eq 38)}"
    )
    st.latex(
        r"T_{\text{cardiac}} = T_0 + \Delta T_s + \Delta T_{va}"
        r"\qquad \text{(clamped to physiologic UCO range [0.24, 1.5] s)}"
    )
    st.caption(
        "**Deviation from Eq 38**: Wang's published form uses `f_s_0 = 16.11` "
        "(Table 2 sigmoid asymptote) as the perturbation reference. That conflated "
        "two distinct uses of the same symbol — in Eq 38 the reference is the "
        "*baseline* f_s, not the sigmoid asymptote. Using the asymptote drove "
        "ΔT_s to −0.66 s at rest, pinning T at the clamp (FHR = 200 bpm). "
        "Fixed by referencing the baseline value (see `regulation.py`)."
    )


# --------------------------------------------------------------------------- #
# Section 4 — Parameter reference
# --------------------------------------------------------------------------- #


def _parameter_table() -> pd.DataFrame:
    rows = []
    for ns_name, cls in [
        ("CV (Table 1)", CardiovascularParams),
        ("Met (Table 3)", MetabolicParams),
        ("Reg (Table 2)", RegulationParams),
    ]:
        instance = cls()
        for f in fields(cls):
            val = getattr(instance, f.name)
            rows.append(
                {
                    "subsystem": ns_name,
                    "field": f.name,
                    "default": val,
                    "type": f.type if isinstance(f.type, str) else str(f.type),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #


def render_math_tab() -> None:
    st.markdown(
        "### Wang et al. 2015 — the coupled-ODE model under the hood\n"
        "28 state variables, four sub-systems, a Hammond-style placental "
        "occluder, and a neural feedback loop. Original MATLAB → Python port "
        "(see [github.com/martinfrasch/fetaltwin](https://github.com/martinfrasch/fetaltwin))."
    )

    st.markdown("---")
    st.markdown("### Architecture diagram")
    st.graphviz_chart(_DOT_BLOCK_DIAGRAM, use_container_width=True)
    st.caption(
        "Maternal blood feeds the intervillous space via R_ivs. The occluder "
        "(R_um as a function of t) gates fetal-side cord flow. Fetal arterial "
        "pressure feeds the regulation block, which modulates contractility, "
        "resistance, and heart period back into the CV circuit."
    )

    st.markdown("---")
    st.markdown("### State vector (28 elements)")
    st.dataframe(
        pd.DataFrame(
            _STATE_TABLE,
            columns=["subsystem", "idx", "name", "unit", "description"],
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.markdown("### Equation set")
    _render_equations()

    st.markdown("---")
    st.markdown("### Parameter reference")
    st.caption(
        "Defaults shipped in `labor_sim.parameters`. Where the value deviates "
        "from Wang's published Table 1/2/3, the docstring in `parameters.py` "
        "documents the reason and the magnitude of the deviation."
    )
    st.dataframe(_parameter_table(), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown(
        "### Further reading\n"
        "- Wang Q, Gold N, Frasch MG, Huang H, Thiriet M, Wang X. "
        "*Mathematical Model of Cardiovascular and Metabolic Responses to "
        "Umbilical Cord Occlusions in Fetal Sheep.* Bull Math Biol "
        "**77**(12), 2264–2293 (2015). doi:10.1007/s11538-015-0122-4.\n"
        "- van Willigen et al., *A Multiscale Mathematical Model for the Fetal "
        "Blood Circulation of the Second Half of Pregnancy.* Int J Numer Methods "
        "Biomed Eng **40**, e3877 (2024). Complementary 0D+1D fetal-growth model.\n"
        "- See the project README and the accompanying paper for build status and the "
        "retuning notes (lactate amplification, regulation gain signs)."
    )
