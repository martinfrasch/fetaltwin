"""State vector layout for the labor_sim model.

The state is stored as a plain numpy array so it can be passed to scipy
solvers; this module supplies pack/unpack helpers and small typed views
(`CVState`, `MetState`) for readability in the RHS.

Ordering is fixed and must not be reordered after the first run, because
checkpoints / cached reference traces depend on the column layout.

Layout
------
Cardiovascular layer: 9 cardiovascular states (indices 0–8).
Metabolic layer: + 7 metabolic states (indices 9–15) — 4 [O2] + 3 [CO2].
Glycolysis/pH layer: + 4 glycolysis states (PY, LA, H+, plus optionally GL_nc). (TBD.)
Neural-regulation layer: + neural-regulation states. (TBD.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

# --- Cardiovascular-layer slice (indices 0..8) ---
CV_STATE_NAMES: Final[tuple[str, ...]] = (
    "V_h_f",   # 0 — fetal heart volume          (ml)
    "V_h_m",   # 1 — maternal heart volume       (ml)
    "p_m_a",   # 2 — maternal arterial pressure  (mmHg)
    "p_m_v",   # 3 — maternal venous pressure    (mmHg)
    "p_ut",    # 4 — uterine / IVS pressure      (mmHg)
    "p_a",     # 5 — fetal arterial pressure     (mmHg)
    "p_v",     # 6 — fetal venous pressure       (mmHg)
    "p_c",     # 7 — fetal cerebral pressure     (mmHg)
    "p_um",    # 8 — umbilical pressure          (mmHg)
)

CV_N: Final[int] = len(CV_STATE_NAMES)

# --- Metabolic-layer slice (indices 9..15) ---
# Concentrations are "venous-side" / compartment-exit values; the fetal
# arterial mix [O2]_a, [CO2]_a are computed from these via Eqs 15 / 21.
MET_STATE_NAMES: Final[tuple[str, ...]] = (
    "O2_ivs",     #  9 — intervillous space O2 concentration (ml O2 / ml blood)
    "O2_um",      # 10 — umbilical compartment O2            (ml O2 / ml blood)
    "O2_c",       # 11 — cerebral compartment O2             (ml O2 / ml blood)
    "O2_nc",      # 12 — fetal systemic compartment O2       (ml O2 / ml blood)
    "CO2_um",     # 13 — umbilical compartment CO2           (ml CO2 / ml blood)
    "CO2_c",      # 14 — cerebral compartment CO2            (ml CO2 / ml blood)
    "CO2_nc",     # 15 — fetal systemic compartment CO2      (ml CO2 / ml blood)
)
MET_N: Final[int] = len(MET_STATE_NAMES)

# --- Glycolysis/pH-layer slice (indices 16..19) ---
# Only the fetal systemic ("nc") compartment is dynamic per Wang §below Eq 29
# ("Constant concentrations for GL, PY, LA are imposed in cerebral and
# umbilical cord compartments"). H+ is added per Eq 31 with the lactate
# deprotonation term carried in Eq 30.
GLY_STATE_NAMES: Final[tuple[str, ...]] = (
    "GL_nc",      # 16 — systemic glucose      (mM)
    "PY_nc",      # 17 — systemic pyruvate     (mM)
    "LA_nc",      # 18 — systemic lactate      (mM)
    "H_nc",       # 19 — systemic H+           (nM)
)
GLY_N: Final[int] = len(GLY_STATE_NAMES)

# --- Neural-regulation-layer slice (indices 20..27) ---
REG_STATE_NAMES: Final[tuple[str, ...]] = (
    "R_c_a",      # 20 — cerebral arterial resistance, autoregulated (mmHg·s/ml)
    "DT_va",      # 21 — ΔT_va, vagal contribution to heart period (s)
    "DT_s",       # 22 — ΔT_s,  sympathetic contribution to heart period (s)
    "f_br",       # 23 — baroreceptor afferent firing rate (1/s)
    "f_cr",       # 24 — chemoreceptor afferent firing rate (1/s)
    "p_a_bar",    # 25 — MABP (low-pass-filtered fetal arterial pressure, mmHg)
    "f_sa_o",     # 26 — α-sympathetic offset (1/s, Eq 48)
    "f_sb_o",     # 27 — β-sympathetic offset (1/s, Eq 48)
)
REG_N: Final[int] = len(REG_STATE_NAMES)

# --- V2.3 explicit-buffer slice (index 28). Appended at end so existing
# CV/MET/GLY/REG indices are unchanged — preserves CSV column order and any
# cached reference traces from earlier phases.
BUF_STATE_NAMES: Final[tuple[str, ...]] = (
    "HCO3_nc",    # 28 — systemic bicarbonate concentration (mM)
)
BUF_N: Final[int] = len(BUF_STATE_NAMES)

# --- V2.4 vagal-exhaustion slice (index 29). Appended at end like BUF.
# f_va_noise is NOT a state — it's an exogenous OU process driven by seed
# and pre-generated for the run duration. theta_vagal_exh IS a state.
VAR_STATE_NAMES: Final[tuple[str, ...]] = (
    "theta_vagal_exh",  # 29 — vagal exhaustion fraction ∈ [0, 1]
)
VAR_N: Final[int] = len(VAR_STATE_NAMES)

# --- V2.8 cardiac-phase accumulator (index 30). Appended at end like BUF/VAR.
# phi_card integrates dφ/dt = 1/T_period, advancing exactly 1.0 per cardiac
# cycle. The beat detector (cardiovascular.make_fetal_beat_event) fires on φ
# crossing integers — robust to a time-varying heart period. It replaces the
# old `(t % T_f)` phase, whose floor(t/T_f) ≈ thousands-of-cycles multiplier
# turned tiny T_f changes into many spurious sub-cycle "beats" on long runs
# with vagal modulation (the RR-corruption bug found 2026-05-28).
PHASE_STATE_NAMES: Final[tuple[str, ...]] = (
    "phi_card",   # 30 — cardiac phase accumulator (cycles)
)
PHASE_N: Final[int] = len(PHASE_STATE_NAMES)

# --- V2.8 fast vagal heart-period slice (index 31). Appended at end so the
# phi_card index (30, hard-coded in both RHS backends) is unchanged.
# The vagal effect on heart period is split into a slow tonic component
# (DT_va, index 21, tau_T_va = 6 s) and this fast phasic component, driven by
# the exogenous OU vagal noise through a short time constant (tau_T_va_fast).
# The 6 s tonic filter low-passes the noise away, collapsing beat-to-beat
# RMSSD to ~0.04 ms; routing the noise through a faster pathway restores
# physiologic HRV (~8-15 ms) — RSA-like vagal modulation acts near beat-to-beat,
# distinct from the slow integrated tone. T_period = T_0 + DT_s + DT_va +
# DT_va_fast.
FAST_VAGAL_STATE_NAMES: Final[tuple[str, ...]] = (
    "DT_va_fast",  # 31 — ΔT_va,fast, phasic vagal contribution to heart period (s)
)
FAST_VAGAL_N: Final[int] = len(FAST_VAGAL_STATE_NAMES)

# --- C3 chemoreflex-onset lag slice (index 32). Appended at end so phi_card (30)
# and DT_va_fast (31) hard-coded indices are unchanged. First-order lag of the
# peripheral-chemoreflex bradycardia drive: d(chemo_drive)/dt = (target - chemo_drive)
# / tau_chemo_lag, where target = G_chemo_brady·σ(P_O2_a). Models the chemoreflex
# transport+neural latency so the baroreflex acts first (0-4 s) and the chemo nadir
# lands at 4-6 s — enabling the baro→chemo two-phase (saddle) variable deceleration
# (Lear & Gunn). tau_chemo_lag=0 → state inert, instantaneous (V3.0 behaviour).
CHEMO_STATE_NAMES: Final[tuple[str, ...]] = (
    "chemo_drive",  # 32 — lagged peripheral-chemoreflex bradycardia drive (1/s)
)
CHEMO_N: Final[int] = len(CHEMO_STATE_NAMES)

# --- C3b rate-sensitive baroreflex slice (index 33). Appended at end so prior
# hard-coded indices (phi_card 30, DT_va_fast 31, chemo_drive 32) are unchanged.
# A FAST low-pass of the instantaneous arterial pressure p_a (tau ~3 s via
# psi_baro_fast): d(p_a_bar_fast)/dt = psi_baro_fast·(p_a − p_a_bar_fast). The phasic
# baroreflex drive is then max(0, p_a_bar_fast − p_a_bar) — the gap between this fast
# mean and the slow 20 s MABP p_a_bar — positive while pressure is RISING
# (occlusion-onset hypertension), →0 as the slow mean catches up at plateau. Unlike the
# level-based acute baro it WITHDRAWS, so the early baro dip recovers before the (lagged)
# chemo nadir → the bimodal/saddle variable deceleration (Lear & Gunn). (Pulse ripple on
# the tau-3 s filter is ~0.2 mmHg — the 2.3 Hz pulse is attenuated ~40×.)
BARO_FAST_STATE_NAMES: Final[tuple[str, ...]] = (
    "p_a_bar_fast",  # 33 — fast-filtered arterial pressure for the phasic (rate) baroreflex (mmHg)
)
BARO_FAST_N: Final[int] = len(BARO_FAST_STATE_NAMES)

# --- C4 β-adrenergic overshoot slice (index 34). Appended after C3b so prior hard-coded
# indices (…, chemo_drive 32, p_a_bar_fast 33) are unchanged. A β-adrenergic
# heart-period-SHORTENING effector that builds during occlusion-hypoxia and decays
# slowly after release: d(beta_adren)/dt = (target − beta_adren)/tau_beta_adren, target
# = G_beta_adren·σ(low P_O2_a). Because it decays slower than the vagal withdrawal, after
# the occlusion releases (vagus gone, β still elevated) the net effect SHORTENS the period
# → the transient post-occlusion FHR OVERSHOOT above baseline (Galinsky 2016: attenuated
# parasympathetic + increased β-adrenergic). G_beta_adren=0 → off (V3.0 behaviour).
BETA_STATE_NAMES: Final[tuple[str, ...]] = (
    "beta_adren",  # 34 — β-adrenergic heart-period-shortening effector (s)
)
BETA_N: Final[int] = len(BETA_STATE_NAMES)

# --- CV1 cumulative-hypoxia decompensation reserve (index 35). Appended after BETA so
# prior hard-coded indices (…, p_a_bar_fast 33, beta_adren 34) are unchanged. D_cv is a
# slow "decompensation burden" that ACCUMULATES with acute hypoxia (hypox_act, high during
# each UCO) and RECOVERS between occlusions: dD_cv/dt = k_cv_acc·hypox_act·(1−D_cv) −
# k_cv_rec·D_cv. With short inter-UCO time (1:2.5) the burden ratchets up; with long recovery
# (1:5) it clears — reproducing why 1:2.5 decompensates while 1:5 compensates (Lear/Gunn),
# driven by cumulative myocardial hypoxia rather than a pH threshold. It then drives
# cv_decomp = clamp(G_cv_decomp·max(chi_pH, D_cv)) (C5 coupling unchanged). k_cv_acc=0 →
# D_cv≡0 → legacy pH-gated C5; G_cv_decomp=0 → byte-identical V3.0.
DECOMP_STATE_NAMES: Final[tuple[str, ...]] = (
    "D_cv",  # 35 — cumulative-hypoxia CV-decompensation burden ∈ [0, 1]
)
DECOMP_N: Final[int] = len(DECOMP_STATE_NAMES)

# --- CV3 cerebral brain-injury burden (index 36). Appended after D_cv so prior
# hard-coded indices are unchanged. B_inj is the BRAIN-INJURY readout — the clinically
# relevant predictand (HI injury), decoupled from acidemia. It accumulates when CEREBRAL
# O2 (O2_c, index 11) falls below an injury threshold — which happens when cerebral
# perfusion fails, i.e. during cardiovascular DECOMPENSATION (low MABP → low cerebral
# flow), buffered by cerebral autoregulation until that is overwhelmed. So B_inj tracks
# hypotension/decompensation (Lear: hypotension is the strongest predictor of HI injury),
# NOT pH. dB_inj/dt = k_brain_inj·hypox_c·(1−B_inj) − k_brain_rec·B_inj. k_brain_inj=0 →
# B_inj≡0 → byte-identical V3.x.
INJURY_STATE_NAMES: Final[tuple[str, ...]] = (
    "B_inj",  # 36 — cumulative cerebral brain-injury burden ∈ [0, 1]
)
INJURY_N: Final[int] = len(INJURY_STATE_NAMES)

# --- CV3 slow MABP filter (index 37). Appended after B_inj. A multi-minute low-pass of
# p_a_bar (tau_map_slow ≈ 180 s) = the SUSTAINED cerebral perfusion pressure. p_a_bar and
# even instantaneous MABP dip below the autoregulation limit on every UCO (transient), so
# B_inj must key off this slow average, which the long inter-UCO recovery dominates: it
# stays ~33 mmHg for compensated 1:5 but falls to ~15 for decompensated 1:2.5 — cleanly
# separating injury from transient dips. Used only by the CV3 readout (k_brain_inj gate).
SLOWMAP_STATE_NAMES: Final[tuple[str, ...]] = (
    "MABP_slow",  # 37 — slow (multi-minute) MABP average = sustained cerebral perfusion pressure
)
SLOWMAP_N: Final[int] = len(SLOWMAP_STATE_NAMES)

# --- CV3c myocardial-fatigue state (index 38). Appended after MABP_slow. F_card ∈ [0,1]
# accumulates with CARDIAC WORK under hypoxia (∝ heart rate × hypox_act) and recovers slowly;
# it adds to the BP-defense failure (combined with cv_decomp → depresses contractility). This
# encodes the protective role of the UCO bradycardia: slowing the heart cuts myocardial O2
# DEMAND → less fatigue → preserved contractility. Vagotomy (no bradycardia → higher HR) drives
# MORE fatigue → worse decompensation/injury — fixing the vagotomy direction (Lear). k_card_fat=0
# → F_card≡0 → byte-identical.
CARDFAT_STATE_NAMES: Final[tuple[str, ...]] = (
    "F_card",  # 38 — myocardial fatigue ∈ [0, 1] (0 = healthy)
)
CARDFAT_N: Final[int] = len(CARDFAT_STATE_NAMES)

STATE_NAMES: Final[tuple[str, ...]] = (
    CV_STATE_NAMES + MET_STATE_NAMES + GLY_STATE_NAMES + REG_STATE_NAMES
    + BUF_STATE_NAMES + VAR_STATE_NAMES + PHASE_STATE_NAMES
    + FAST_VAGAL_STATE_NAMES + CHEMO_STATE_NAMES + BARO_FAST_STATE_NAMES
    + BETA_STATE_NAMES + DECOMP_STATE_NAMES + INJURY_STATE_NAMES + SLOWMAP_STATE_NAMES
    + CARDFAT_STATE_NAMES
)
STATE_N: Final[int] = len(STATE_NAMES)
STATE_INDEX: Final[dict[str, int]] = {name: i for i, name in enumerate(STATE_NAMES)}

# Backwards-compat alias used by cardiovascular-layer code.
CV_INDEX: Final[dict[str, int]] = {name: i for i, name in enumerate(CV_STATE_NAMES)}


@dataclass
class CVState:
    """Typed view of the cardiovascular slice of the state vector.

    Field order MUST match CV_STATE_NAMES. Construction is cheap; this is the
    convention used inside `rhs(t, y)` rather than indexing the ndarray
    repeatedly.
    """

    V_h_f: float
    V_h_m: float
    p_m_a: float
    p_m_v: float
    p_ut: float
    p_a: float
    p_v: float
    p_c: float
    p_um: float

    @classmethod
    def from_array(cls, y: np.ndarray) -> "CVState":
        return cls(*y[:CV_N])

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.V_h_f,
                self.V_h_m,
                self.p_m_a,
                self.p_m_v,
                self.p_ut,
                self.p_a,
                self.p_v,
                self.p_c,
                self.p_um,
            ],
            dtype=float,
        )


@dataclass
class MetState:
    """Typed view of the metabolic slice of the state vector."""

    O2_ivs: float
    O2_um: float
    O2_c: float
    O2_nc: float
    CO2_um: float
    CO2_c: float
    CO2_nc: float

    @classmethod
    def from_array(cls, y: np.ndarray) -> "MetState":
        return cls(*y[CV_N : CV_N + MET_N])

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.O2_ivs,
                self.O2_um,
                self.O2_c,
                self.O2_nc,
                self.CO2_um,
                self.CO2_c,
                self.CO2_nc,
            ],
            dtype=float,
        )


@dataclass
class GlyState:
    """Typed view of the glycolysis / pH slice."""

    GL_nc: float
    PY_nc: float
    LA_nc: float
    H_nc: float

    @classmethod
    def from_array(cls, y: np.ndarray) -> "GlyState":
        start = CV_N + MET_N
        return cls(*y[start : start + GLY_N])

    def to_array(self) -> np.ndarray:
        return np.array([self.GL_nc, self.PY_nc, self.LA_nc, self.H_nc], dtype=float)


@dataclass
class RegState:
    """Typed view of the neural-regulation slice."""

    R_c_a: float
    DT_va: float
    DT_s: float
    f_br: float
    f_cr: float
    p_a_bar: float
    f_sa_o: float
    f_sb_o: float

    @classmethod
    def from_array(cls, y: np.ndarray) -> "RegState":
        start = CV_N + MET_N + GLY_N
        return cls(*y[start : start + REG_N])

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.R_c_a,
                self.DT_va,
                self.DT_s,
                self.f_br,
                self.f_cr,
                self.p_a_bar,
                self.f_sa_o,
                self.f_sb_o,
            ],
            dtype=float,
        )


@dataclass
class BufState:
    """Typed view of the V2.3 explicit-buffer slice."""

    HCO3_nc: float

    @classmethod
    def from_array(cls, y: np.ndarray) -> "BufState":
        start = CV_N + MET_N + GLY_N + REG_N
        return cls(*y[start : start + BUF_N])

    def to_array(self) -> np.ndarray:
        return np.array([self.HCO3_nc], dtype=float)


@dataclass
class VarState:
    """V2.4 vagal-exhaustion slice."""

    theta_vagal_exh: float

    @classmethod
    def from_array(cls, y: np.ndarray) -> "VarState":
        start = CV_N + MET_N + GLY_N + REG_N + BUF_N
        return cls(*y[start : start + VAR_N])

    def to_array(self) -> np.ndarray:
        return np.array([self.theta_vagal_exh], dtype=float)


def initial_state() -> np.ndarray:
    """First-pass initial conditions covering CV + metabolic.

    Refined by the steady-state pre-roll during validation. CV pressures and
    volumes from the cardiovascular layer (see notes there). Metabolic initial values use Table 4
    targets converted to concentration via the partial-pressure relation
    (Eq 17 / 23) at typical Hb / PCO2 values:
      * PO2 ≈ 18 mmHg umbilical → [O2]_um ≈ 0.08 (sheep fetal)
      * PO2 ≈ 12 mmHg cerebral  → [O2]_c  ≈ 0.04
      * PO2 ≈ 23 mmHg IVS       → [O2]_ivs ≈ 0.13 (maternal Hb)
      * PCO2 ≈ 48 mmHg         → [CO2]   ≈ K_CO2 * 48 + k_CO2 ≈ 0.018
    """
    cv = CVState(
        V_h_f=6.5,
        V_h_m=8.0,
        p_m_a=80.0,
        p_m_v=4.0,
        p_ut=20.0,
        p_a=52.5,
        p_v=3.0,
        p_c=15.0,
        p_um=30.0,
    ).to_array()
    # [CO2] initial values: 0.0024 * PCO2 + 0.072 (Khoo 1982 form).
    # PCO2 ≈ 48 mmHg → [CO2] ≈ 0.187 ml/ml.
    met = MetState(
        O2_ivs=0.13,
        O2_um=0.08,
        O2_c=0.04,
        O2_nc=0.05,
        CO2_um=0.187,
        CO2_c=0.190,
        CO2_nc=0.190,
    ).to_array()
    # Glycolysis initial values — baseline (Table 3 arterial values).
    gly = GlyState(
        GL_nc=1.0,    # mM
        PY_nc=0.12,   # mM
        LA_nc=0.8,    # mM
        H_nc=40.0,    # nM   (→ pH ≈ 7.40)
    ).to_array()
    # Neural regulation initial values — at baseline / no perturbation.
    reg = RegState(
        R_c_a=10.485,    # R_c,a,0 from Table 2 (baseline cerebral resistance)
        DT_va=0.0,       # ΔT_va = 0 at baseline (T = T_0)
        DT_s=0.0,        # ΔT_s  = 0 at baseline
        f_br=25.0,       # f_br_n (Table 2)
        f_cr=11.0,       # f_cr_n (Table 2)
        p_a_bar=50.0,    # near fetal MABP target
        f_sa_o=-0.68,    # f_sa_o = f_sa,o (Table 2)
        f_sb_o=-0.68,    # same baseline offset for f_sβ
    ).to_array()
    # V2.3 explicit buffer — start at physiologic bicarbonate.
    buf = BufState(HCO3_nc=24.0).to_array()
    # V2.4 vagal exhaustion — fully recovered at simulation start.
    var = VarState(theta_vagal_exh=0.0).to_array()
    # V2.8 cardiac phase — start at 0 (cycle onset).
    phase = np.array([0.0], dtype=float)
    # V2.8 fast vagal HP component — 0 at baseline (no phasic deflection).
    fast_vagal = np.array([0.0], dtype=float)
    # C3 chemoreflex-onset lag — ~0 at baseline (chemo brady inactive at normoxia;
    # the pre-roll settles it to its small baseline target G·σ(P_O2_a_baseline)).
    chemo = np.array([0.0], dtype=float)
    # C3b fast-filtered arterial pressure — start at the p_a_bar baseline so the phasic
    # baro (p_a_bar_fast − p_a_bar) is ~0 at rest and fires only on the UCO pressure rise.
    baro_fast = np.array([50.0], dtype=float)
    # C4 β-adrenergic effector — 0 at baseline (no hypoxic β-activation at rest).
    beta = np.array([0.0], dtype=float)
    # CV1 decompensation reserve — 0 at baseline (no accumulated hypoxic burden).
    decomp = np.array([0.0], dtype=float)
    # CV3 cerebral brain-injury burden — 0 at baseline (uninjured).
    injury = np.array([0.0], dtype=float)
    # CV3 slow MABP filter — start at the p_a_bar baseline (50 mmHg).
    map_slow = np.array([50.0], dtype=float)
    # CV3c myocardial fatigue — 0 at baseline (healthy myocardium).
    card_fat = np.array([0.0], dtype=float)
    return np.concatenate(
        [cv, met, gly, reg, buf, var, phase, fast_vagal, chemo, baro_fast, beta,
         decomp, injury, map_slow, card_fat]
    )
