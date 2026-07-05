"""Metabolic subsystem — Wang et al. 2015 Eqs 11–23.

Implements O2 transport and Hb-O2 binding (Eqs 11–17), the hypoxic switch
on metabolic uptake (paragraph after Eq 17), and CO2 transport with pH
coupling (Eqs 18–23).

The metabolic-layer state slice is 7 concentrations: [O2]_{ivs,um,c,nc} and
[CO2]_{um,c,nc}. P_O2_ivs is constant in maternal feed; P_CO2_ivs is
held at 40 mmHg per §2.2 of the paper.

Tissue volumes V_i for the metabolic mass-balance are NOT published in
the paper. We use reasonable defaults below and treat them as configurable
constants; the steady-state PO2/PCO2 depend on V only through transient
time-constants, not equilibrium values.
"""

from __future__ import annotations

from dataclasses import dataclass

from .parameters import MetabolicParams


# --- Compartment tissue volumes (ml) — not in Wang's tables; see module doc.
V_IVS: float = 200.0     # intervillous space
V_UM: float = 10.0       # umbilical cord compartment
V_C: float = 30.0        # fetal cerebral compartment
V_NC: float = 2500.0     # fetal systemic compartment


# --------------------------------------------------------------------------- #
# Hb–O2 binding curve (Eq 17) and its inverse
# --------------------------------------------------------------------------- #


def o2_concentration(P_O2: float, Hb: float, c_1: float, c_2: float, p: MetabolicParams) -> float:
    """Eq 17: [O2] = a_b * Hb * (P³ + c2*P) / (P³ + c2*P + c1) + β_d * P.

    The published form is `a_b Hb / (1 + c1 * (P^3 + c2*P)^{-1}) + β_d P`
    which is algebraically identical and numerically less stable near P=0.
    """
    P = max(P_O2, 1e-6)
    num = P**3 + c_2 * P
    return p.a_b * Hb * num / (num + c_1) + p.beta_d * P


def _d_o2_dP(P_O2: float, Hb: float, c_1: float, c_2: float, p: MetabolicParams) -> float:
    P = max(P_O2, 1e-6)
    denom_sq = (P**3 + c_2 * P + c_1) ** 2
    return p.a_b * Hb * (3 * P * P + c_2) * c_1 / denom_sq + p.beta_d


def po2_from_o2(
    O2: float, Hb: float, c_1: float, c_2: float, p: MetabolicParams, *, tol: float = 1e-7
) -> float:
    """Invert Eq 17 to recover P_O2 from concentration.

    Uses Newton iteration with bisection fallback. Robust on [0, 200 mmHg].
    """
    # Clamp [O2] to valid range
    O2_clamped = max(O2, 1e-6)

    # Newton with safeguards
    P = 25.0  # initial guess near typical fetal/placental values
    for _ in range(30):
        f = o2_concentration(P, Hb, c_1, c_2, p) - O2_clamped
        if abs(f) < tol:
            return P
        df = _d_o2_dP(P, Hb, c_1, c_2, p)
        if df <= 0:
            break
        step = f / df
        P_new = P - step
        if P_new <= 0 or P_new > 500:
            break
        P = P_new

    # Bisection fallback
    lo, hi = 1e-3, 500.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if o2_concentration(mid, Hb, c_1, c_2, p) > O2_clamped:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            return mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- #
# Hypoxic switch on metabolic uptake (paragraph after Eq 17)
# --------------------------------------------------------------------------- #


def metabolic_uptake(O2_local: float, O_met_0: float, p: MetabolicParams) -> float:
    """O_met = O_met,0                  for [O2] ≥ [O2]_th
            = O_met,0 + K_th([O2]-[O2]_th)  for [O2] < [O2]_th    (clamped ≥ 0).

    The piecewise form is kept; if the stiff solver complains at the breakpoint,
    smooth via tanh around [O2]_th in a later phase.

    Note: an earlier attempt (2026-05-20, branch v2-tune-A-D, option D) clamped
    the floor at 0.7·O_met_0 to keep CO2 production active under deep hypoxia.
    That violated mass balance (O2_nc went negative because O_met kept draining
    a non-existent substrate). The non-aerobic CO2 production from acid
    buffering is already captured by the M_pH term in Eq 20.
    """
    if O2_local >= p.O2_th:
        return O_met_0
    return max(O_met_0 + p.K_th * (O2_local - p.O2_th), 0.0)


# --------------------------------------------------------------------------- #
# CO2 ↔ PCO2 linear relation (Eq 23) and pH coupling (Eq 22)
# --------------------------------------------------------------------------- #


def co2_concentration(P_CO2: float, p: MetabolicParams) -> float:
    """Eq 23: [CO2] = K_CO2 * P_CO2 + k_CO2."""
    return p.K_CO2 * P_CO2 + p.k_CO2


def pco2_from_co2(CO2: float, p: MetabolicParams) -> float:
    """Inverse of Eq 23."""
    return (CO2 - p.k_CO2) / p.K_CO2


def m_ph(H_plus: float) -> float:
    """Eq 22: M_pH = 0.1 * (([H+] - 40)^2) / (1 + ([H+] - 40)^2).

    H_plus in nM. At baseline H_plus = 40 nM, M_pH = 0.
    """
    delta = H_plus - 40.0
    return 0.1 * delta * delta / (1.0 + delta * delta)


# --------------------------------------------------------------------------- #
# Metabolic RHS — Eqs 11–14 and 18–20 with mixing Eqs 15 & 21
# --------------------------------------------------------------------------- #


@dataclass
class MetDerivatives:
    dO2_ivs: float
    dO2_um: float
    dO2_c: float
    dO2_nc: float
    dCO2_um: float
    dCO2_c: float
    dCO2_nc: float


def met_rhs(
    *,
    O2_ivs: float,
    O2_um: float,
    O2_c: float,
    O2_nc: float,
    CO2_um: float,
    CO2_c: float,
    CO2_nc: float,
    q_ivs: float,      # maternal flow into IVS
    q_um_a: float,     # fetal arterial flow into umbilical compartment
    q_c_a: float,      # fetal arterial flow into cerebral compartment
    q_nc: float,       # fetal arterial flow into systemic compartment
    H_plus: float = 40.0,    # nM — pH coupling (constant in the metabolic layer, dynamic in the glycolysis/pH layer)
    metab_suppress: float = 0.0,   # CV3b — fractional O2-consumption suppression (hypometabolism)
    p: MetabolicParams,
) -> MetDerivatives:
    """Assemble the metabolic RHS for one state evaluation.

    Flows are passed in from the cardiovascular subsystem; this keeps the
    metabolic module decoupled from the CV state layout.
    """

    # --- Fetal arterial mixing (Eqs 15 & 21) -------------------------------
    q_a_total = q_um_a + q_c_a + q_nc
    # Guard against zero flow (during full occlusion) — concentrations frozen.
    if q_a_total > 1e-9:
        O2_a = (O2_um * q_um_a + O2_c * q_c_a + O2_nc * q_nc) / q_a_total
        CO2_a = (CO2_um * q_um_a + CO2_c * q_c_a + CO2_nc * q_nc) / q_a_total
    else:
        O2_a = O2_um  # fallback — should not happen in the metabolic layer (occlusion is added by the UCO layer)
        CO2_a = CO2_um

    # --- Partial pressures via inverse-Eq-17 and Eq 23 ---------------------
    # IVS uses maternal Hb; fetal compartments use fetal Hb.
    P_O2_ivs = po2_from_o2(O2_ivs, p.Hb_m, p.c_1_m, p.c_2_m, p)
    P_O2_um = po2_from_o2(O2_um, p.Hb_f, p.c_1_f, p.c_2_f, p)
    P_O2_c = po2_from_o2(O2_c, p.Hb_f, p.c_1_f, p.c_2_f, p)
    P_O2_nc = po2_from_o2(O2_nc, p.Hb_f, p.c_1_f, p.c_2_f, p)

    P_CO2_um = pco2_from_co2(CO2_um, p)
    P_CO2_c = pco2_from_co2(CO2_c, p)
    P_CO2_nc = pco2_from_co2(CO2_nc, p)

    # --- Placental diffusion (Eqs 16) and CO2 analogue ---------------------
    # NOTE: Wang's Eq 16 has S_O2_d = D * ΔP unconditional on cord flow. In
    # practice, when the umbilical cord is occluded (q_um_a → 0) no fresh
    # blood reaches the placental capillary bed, so effective exchange
    # collapses. We gate the diffusion by q_um_a / q_baseline to make UCO
    # actually cause CO2 retention and O2 starvation. FLAG: deviation from
    # the literal published equation.
    q_um_baseline = 3.8           # ml/s — typical baseline cord arterial flow
    flow_gate = max(min(q_um_a / q_um_baseline, 1.0), 0.0)
    S_O2_d = flow_gate * p.D_O2 * (P_O2_ivs - P_O2_um)
    S_CO2_d = flow_gate * p.D_CO2 * (p.P_CO2_ivs - P_CO2_um)

    # --- Metabolic uptake (hypoxic switch on local [O2]) -------------------
    O_met_c = metabolic_uptake(O2_c, p.O_met_c_0, p)
    O_met_nc = metabolic_uptake(O2_nc, p.O_met_nc_0, p)
    # CV3b hypometabolism — chemoreflex-gated suppression of O2 consumption (protective).
    if metab_suppress != 0.0:
        _f = 1.0 - metab_suppress
        O_met_c *= _f
        O_met_nc *= _f

    # --- CO2 production rate from O2 consumption (§ near Eq 23) ------------
    M_c = p.K_M * O_met_c
    M_nc = p.K_M * O_met_nc
    # V2.3: M_pH (Eq 22, CO2 from H+ buffering) is REMOVED. The phenomenology
    # is replaced by the explicit HCO3⁻ buffer reaction in glycolysis.py
    # (CO2 + H2O ⇌ H+ + HCO3⁻). Acidemia now drives CO2 retention via the
    # buffer running in reverse (consumes HCO3⁻ and H+, produces CO2) rather
    # than the bolt-on Eq-22 term. m_ph() is preserved for back-compat.

    # --- Mass balances (Eqs 11–14 with constant V) -------------------------
    dO2_ivs = (q_ivs * (p.O2_m_a - O2_ivs) - S_O2_d) / V_IVS
    dO2_um = (q_um_a * (O2_a - O2_um) + S_O2_d) / V_UM
    dO2_c = (q_c_a * (O2_a - O2_c) - O_met_c) / V_C
    dO2_nc = (q_nc * (O2_a - O2_nc) - O_met_nc) / V_NC

    # CO2 (Eqs 18–20). M_pH removed in V2.3 — buffer chemistry now sourced
    # in glycolysis._buffer_rate_mM_per_s, which adds/removes CO2 implicitly
    # through the HCO3⁻ pool.
    dCO2_um = (q_um_a * (CO2_a - CO2_um) + S_CO2_d) / V_UM
    dCO2_c = (q_c_a * (CO2_a - CO2_c) + M_c) / V_C
    dCO2_nc = (q_nc * (CO2_a - CO2_nc) + M_nc) / V_NC

    return MetDerivatives(
        dO2_ivs=dO2_ivs,
        dO2_um=dO2_um,
        dO2_c=dO2_c,
        dO2_nc=dO2_nc,
        dCO2_um=dCO2_um,
        dCO2_c=dCO2_c,
        dCO2_nc=dCO2_nc,
    )
