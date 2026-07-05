"""Neural regulation subsystem — Wang et al. 2015 Eqs 32–51.

Provides the cardiovascular control loops: cerebral autoregulation,
chemoreflex, baroreflex, sympathetic α/β + vagal balance, and the
heart-period contributions ΔT_s, ΔT_va.

State (8 elements, indices 20..27 in the global state vector):
  R_c_a, ΔT_va, ΔT_s, f_br, f_cr, p̄_a, f_sα_o, f_sβ_o

Effector outputs (computed each call, NOT state):
  R_c_a_effective, R_nc_effective, C_v_effective, c_h_f_effective, T_period

Notes
-----
* Vagal/sympathetic transmission delays D_T_va, D_T_s are set to 0 (paper
  default). Enabling them requires a DDE solver — deferred to a future release.
* `f_s` and `f_sβ` are notionally the same per Wang Eq 40 (f_s ≡ ln(...) on f_sβ).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .parameters import CardiovascularParams, MetabolicParams, RegulationParams


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _sigmoid_low_high(x: float, low: float, high: float, x_n: float, width: float) -> float:
    """Generic sigmoid: low + (high - low) * sig((x - x_n)/width).

    Used for Eqs 33 (R*_c,a), 36 (ΔR_nc), 41 (f_hy), 44 (f*_br), 45 (f*_cr).
    """
    z = (x - x_n) / width
    # Numerically-stable sigmoid in [low, high]
    if z >= 0:
        e = math.exp(-z)
        return (low * e + high) / (1.0 + e)
    e = math.exp(z)
    return (low + high * e) / (1.0 + e)


def _safe_log_arg(num: float, den: float, eps: float = 1e-6) -> float:
    """Return log(num/den) clipped so we never log a non-positive number."""
    ratio = num / den
    return math.log(max(ratio, eps))


# --------------------------------------------------------------------------- #
# Derivatives container & exported effector outputs
# --------------------------------------------------------------------------- #


@dataclass
class RegDerivatives:
    dR_c_a: float
    dDT_va: float
    dDT_s: float
    df_br: float
    df_cr: float
    dp_a_bar: float
    df_sa_o: float
    df_sb_o: float
    # V2.4 — vagal exhaustion (VAR state, index 29). 0 in pre-V2.4 code paths.
    dtheta_vagal_exh: float = 0.0
    # V2.8 — fast/phasic vagal heart-period component (state index 31). Carries
    # the OU vagal noise through tau_T_va_fast to produce beat-to-beat HRV.
    dDT_va_fast: float = 0.0


@dataclass
class RegOutputs:
    """Effector outputs used by the cardiovascular module."""

    R_c_a_eff: float        # cerebral resistance (mmHg·s/ml)
    R_nc_eff: float         # systemic resistance (mmHg·s/ml)
    C_v_eff: float          # venous compliance   (ml/mmHg)
    c_h_f_eff: float        # fetal contractility (mmHg/ml)
    T_period: float         # fetal cardiac period (s)


# --------------------------------------------------------------------------- #
# Main RHS / effector computation
# --------------------------------------------------------------------------- #


def reg_rhs(
    *,
    # State (regulation slice)
    R_c_a: float,
    DT_va: float,
    DT_s: float,
    f_br: float,
    f_cr: float,
    p_a_bar: float,
    f_sa_o: float,
    f_sb_o: float,
    DT_va_fast: float = 0.0,   # V2.8 — fast vagal HP state (index 31)
    # Couplings from other subsystems
    p_a: float,
    O2_a: float,
    P_O2_a: float,
    P_O2_c: float,
    P_CO2_nc: float,
    # V2.4 — vagal noise + exhaustion
    O2_c: float = 0.108,         # cerebral O2 concentration (ml/ml); drives hypox_indicator
    theta_vagal_exh: float = 0.0,  # exhaustion state ∈ [0, 1]
    f_va_noise: float = 0.0,     # exogenous OU noise (1/s)
    chemo_brady_drive: float = 0.0,  # C2/C3 peripheral-chemoreflex bradycardia (lagged upstream)
    baro_rate_drive: float = 0.0,    # C3b phasic (rate) baroreflex vagal drive (computed upstream)
    cv_decomp: float = 0.0,          # C5 acidemia-driven BP-defense failure ∈[0,1] (computed upstream)
    # Parameters
    cv: CardiovascularParams,
    met: MetabolicParams,
    reg: RegulationParams,
) -> tuple[RegDerivatives, RegOutputs]:
    """Compute regulation derivatives and effector outputs.

    `p_a` is the *instantaneous* fetal arterial pressure (one pulse cycle).
    `p_a_bar` is the low-pass-filtered MABP state and is what the baroreceptor
    sees (Eq 44 uses p̄_a, not p_a).

    V2.4: effective vagal firing `f_va_eff = (f_va + f_va_noise) * (1 - θ_exh)`.
    Heart-period drive uses `f_va_eff` instead of `f_va` so the noise enters
    HRV and the exhaustion state can suppress vagal output under prolonged
    hypoxia.
    """

    # ----- Eq 41: chemoreceptor PO2-driven hypoxia firing rate ------------
    # f_hy = sigmoid_low_high(PO2_c, f_hy_min, f_hy_max, P_O2_c_0, k_hy) − f_va_o
    f_hy_sig = _sigmoid_low_high(
        P_O2_c, reg.f_hy_min, reg.f_hy_max, met.P_O2_c_0, reg.k_hy
    )
    f_hy = f_hy_sig  # Wang subtracts f_va,o which is taken as 0 in this study

    # ----- Eq 39: vagal afferent firing rate ------------------------------
    # f_va = sigmoid(f_br, fva_min, fva_max, f_br_n, k_v) * W_br_va + W_cr_va * f_cr + f_hy
    f_va_baro = _sigmoid_low_high(
        f_br, reg.f_va_min, reg.f_va_max, reg.f_br_n, reg.k_v
    )
    # ----- C2/C3: peripheral-chemoreflex bradycardia + acute baroreflex (Lear & Gunn) -
    # The chemo bradycardia drive is computed upstream (model.py / rhs_numba) so it can
    # be lagged via the chemo_drive state (C3 tau_chemo_lag) for the baro→chemo two-phase
    # saddle; it arrives here as `chemo_brady_drive`. The acute baroreflex term fires on
    # the occlusion-onset arterial-pressure rise above p_baro_acute_ref — the first-3-4 s
    # baro dip Lear describes. Both are additive vagal drive; 0 → V3.0 behaviour.
    f_baro_acute = reg.G_baro_acute * max(p_a_bar - reg.p_baro_acute_ref, 0.0)
    f_va = (reg.W_br_va * f_va_baro + reg.W_cr_va * f_cr + f_hy
            + chemo_brady_drive + f_baro_acute + baro_rate_drive)
    f_va = max(f_va, 0.0)

    # V2.4 — effective vagal output. Stochastic OU forcing + multiplicative
    # exhaustion gain. f_va_eff is what reaches the heart period (Eqs 37, 51)
    # and the heart-period sympathetic gain sigmoid (Eq 50). The raw `f_va`
    # is preserved for the BASELINE bias subtraction in DT_va_drive below.
    # V2.4.g: gain is `max(vagal_exh_floor, 1 - θ)` so f_va_eff never reaches
    # exactly zero — keeps the BDF integrator out of the stiff regime that
    # stalled the 4 h probe at sim t ≈ 150 min when θ → 1.
    theta_clamped = max(min(theta_vagal_exh, 1.0), 0.0)
    vagal_gain = max(reg.vagal_exh_floor, 1.0 - theta_clamped)
    f_va_eff = max((f_va + f_va_noise) * vagal_gain, 0.0)

    # ----- Eq 42: sympathetic α/β firing rates ----------------------------
    # f_sα(sβ) = f_s_inf + (f_s_0 - f_s_inf) * exp(k_s * argument)
    arg_sa = -reg.W_br_sa * f_br + reg.W_cr_sa * f_cr - f_sa_o
    arg_sb = -reg.W_br_sb * f_br + reg.W_cr_sb * f_cr - f_sb_o
    # Cap the exponent argument to avoid overflow (k_s*arg can grow)
    f_sa_raw = reg.f_s_inf + (reg.f_s_0 - reg.f_s_inf) * math.exp(
        max(min(reg.k_s * arg_sa, 50.0), -50.0)
    )
    f_sb_raw = reg.f_s_inf + (reg.f_s_0 - reg.f_s_inf) * math.exp(
        max(min(reg.k_s * arg_sb, 50.0), -50.0)
    )
    # Clamp to [f_s_min, f_s_max] per text
    f_sa = max(min(f_sa_raw, reg.f_s_max), 0.0)
    f_sb = max(min(f_sb_raw, reg.f_s_max), 0.0)

    # ----- Eq 40: scalar sympathetic effect f_s --------------------------
    if f_sb < reg.f_s_min:
        f_s = 0.0
    else:
        f_s = _safe_log_arg(f_sb - reg.f_s_min + reg.f_s_1, reg.f_s_1)

    # ----- Eq 34: contractility effector --------------------------------
    delta_c = reg.G_c * f_s

    # ----- Eq 35: venous-compliance effector ----------------------------
    if f_sa < reg.f_s_min:
        delta_Cv = 0.0
    else:
        delta_Cv = reg.G_va * _safe_log_arg(
            f_sa - reg.f_s_min + reg.f_s_1, reg.f_s_1
        )

    # ----- Eq 36: systemic-resistance effector --------------------------
    # C5: severe acidemia (cv_decomp→1) fails the sympathetic vasoconstriction —
    # the ΔR_nc boost collapses back toward baseline (loss of BP defense).
    cv_decomp_c = max(min(cv_decomp, 1.0), 0.0)
    delta_R_nc = _sigmoid_low_high(
        f_sa, reg.R_nc_min, reg.R_nc_max, reg.f_sa_n, reg.k_Rnc
    )
    R_nc_eff = cv.R_nc_0 + delta_R_nc * (1.0 - cv_decomp_c)

    # ----- Eq 33: cerebral autoregulation set-point ---------------------
    R_star = _sigmoid_low_high(
        O2_a, reg.R_c_a_min, reg.R_c_a_max, met.O2_a_n, reg.k_c
    )

    # ----- Heart-period gains (Eqs 50, 51) -----------------------------
    # V2.4: sigmoid driven by f_va_eff (vagal output with noise + exhaustion)
    # so noise and exhaustion feed into the sympathetic-gain modulation too.
    G_T_s_dyn = reg.delta_G_T * math.exp(
        max(min((f_va_eff - reg.f_va_min) / reg.tau_gs_param, 50.0), -50.0)
    ) / (
        1.0
        + math.exp(
            max(min((f_va_eff - reg.f_va_min) / reg.tau_gs_param, 50.0), -50.0)
        )
    )
    # Eq 51: G_T,va = G_T_va_0 + G_T_va_min * sigmoid((f_sβ - f_sβ_n)/τ_gv_param)
    G_T_va_dyn = reg.G_T_va_0 + reg.G_T_va_min * _sigmoid_low_high(
        f_sb, 0.0, 1.0, reg.f_sb_inf, reg.tau_gv_param
    )

    # ----- Eqs 44/45: baroreceptor & chemoreceptor target firing -------
    f_br_star = _sigmoid_low_high(
        p_a_bar, reg.f_br_min, reg.f_br_max, p_a_bar, reg.tau_pr_br
    )
    # Eq 44 uses (p̄_a - p_n)/τ_pr,br; we treat p_n = baseline MABP = p_a_bar at t=0.
    # Above we set x_n = p_a_bar which gives sigmoid value of 0.5 at all times,
    # which collapses regulation. Use a fixed baseline reference instead:
    p_n_baro = 50.0  # mmHg — fetal baseline MABP reference (Table 4 target)
    f_br_star = _sigmoid_low_high(
        p_a_bar, reg.f_br_min, reg.f_br_max, p_n_baro, reg.tau_pr_br
    )
    # Eq 45: chemoreceptor on (PO2_a, PCO2_nc)
    P_CO2_n = met.P_CO2_a_n
    cr_sigmoid = _sigmoid_low_high(
        P_O2_a, reg.f_cr_max, reg.f_cr_min, met.P_O2_a_n, reg.tau_pr_cr
    )
    cr_co2_factor = max(P_CO2_nc / P_CO2_n, 1e-3)
    f_cr_star = cr_sigmoid * (math.log(cr_co2_factor) + 1.0)
    f_cr_star = max(min(f_cr_star, reg.f_cr_max), reg.f_cr_min)

    # ----- Eq 49: sympathetic offset target ----------------------------
    f_sa_o_star = _sigmoid_low_high(
        P_O2_a, reg.f_sa_min, reg.f_sa_max, met.P_O2_a_n, reg.k_pr_s
    )
    f_sb_o_star = f_sa_o_star  # symmetric

    # ----- Derivative computations -------------------------------------
    # NOTE: Eqs 37–38 carry an additive constant (T_va_0) that does not vanish
    # at baseline given the published Table 2 values. We absorb that baseline
    # bias by computing the equilibrium ΔT_va and ΔT_s for a *reference*
    # f_va_baseline / f_s_baseline and subtracting it, so ΔT ≈ 0 at baseline.
    # Tuning the published constants to make this exact is V2 work.
    F_VA_BASELINE = 6.95         # computed at f_br=25, f_cr=11, f_hy=0
    F_S_BASELINE = 1.82          # computed at f_sβ=7.8 (Eq 42 baseline)

    # V2.8 — split the vagal heart-period drive into a slow (tonic) and a fast
    # (phasic) pathway. The TONIC drive uses the *deterministic* vagal output
    # (f_va, no noise) and feeds the slow DT_va state (tau_T_va = 6 s), which
    # carries the integrated baro/chemoreflex vagal tone. Subtracting
    # F_VA_BASELINE keeps bias-cancellation correct: at baseline f_va_noise = 0,
    # theta = 0, so f_va_tonic = f_va and DT_va_slow_drive ≈ 0 as before.
    f_va_tonic = max(f_va * vagal_gain, 0.0)
    DT_va_slow_drive = G_T_va_dyn * (f_va_tonic - F_VA_BASELINE)
    # The PHASIC drive carries ONLY the exogenous OU noise (signed), feeding the
    # fast DT_va_fast state (tau_T_va_fast ≈ 0.4 s). The 6 s tonic filter would
    # otherwise low-pass the noise away, collapsing beat-to-beat RMSSD. The same
    # exhaustion gain applies, so vagal exhaustion suppresses phasic HRV too —
    # producing the RMSSD-fall-leads-MABP-collapse signature.
    DT_va_fast_drive = G_T_va_dyn * (f_va_noise * vagal_gain)
    # NOTE: Eq 38 has two terms that drive ΔT_s:
    #   Ḡ_T,s * f_s   and   G'_T,s * (f_s - f_s,0)
    # Both use `f_s_0` in the paper but with different meanings:
    #   - In Eq 42 / Table 2, `f_s,0 = 16.11` is a sigmoid asymptote constant.
    #   - In Eq 38, `f_s,0` is the BASELINE f_s reference for the perturbation.
    # The earlier neural-regulation implementation conflated them, using Table 2's 16.11 in
    # both places. That made the G'_T,s term contribute -0.66 to ΔT_s at
    # baseline, pinning T below the floor → FHR clamped at 200 bpm 99 % of
    # the time. Using F_S_BASELINE for both terms makes ΔT_s = 0 at baseline.
    DT_s_drive = (
        G_T_s_dyn * (f_s - F_S_BASELINE)
        + reg.G_prime_T_s * (f_s - F_S_BASELINE)
    )

    dR_c_a = (R_star - R_c_a) / reg.tau_Rc
    dDT_va = (-DT_va + DT_va_slow_drive) / reg.tau_T_va
    dDT_va_fast = (-DT_va_fast + DT_va_fast_drive) / reg.tau_T_va_fast
    dDT_s = (-DT_s + DT_s_drive) / reg.tau_T_s
    df_br = (f_br_star - f_br) / reg.tau_n_br
    df_cr = (f_cr_star - f_cr) / reg.tau_n_cr
    dp_a_bar = reg.psi * (p_a - p_a_bar)
    df_sa_o = (f_sa_o_star - f_sa_o) / reg.tau_s
    df_sb_o = (f_sb_o_star - f_sb_o) / reg.tau_s

    # V2.4 — vagal exhaustion dynamics.
    # hypox_indicator = max(0, (O2_th_exh - O2_c) / O2_th_exh) ∈ [0, 1]
    # accumulates θ under sustained cerebral hypoxia; k_rec relaxes it back
    # toward zero at normoxia.
    hypox_indicator = max(0.0, (reg.O2_th_exh - O2_c) / reg.O2_th_exh)
    dtheta_vagal_exh = (
        reg.k_exh * hypox_indicator * (1.0 - theta_clamped)
        - reg.k_rec * theta_clamped
    )

    # ----- Effector outputs to CV --------------------------------------
    # Heart period (Eq before 37): T = T_0 + ΔT_s + ΔT_va.
    # Physiologic fetal range during UCO experiments is much wider than at
    # rest: tachycardia to 250 bpm during overshoot is well documented, and
    # severe decelerations can drop FHR to 40-60 bpm. Clamp at [0.24, 1.5] s
    # = [40, 250] bpm to allow that full range while still protecting the
    # solver from numerically degenerate periods.
    T_period = max(min(reg.T_0 + DT_s + DT_va + DT_va_fast, 1.5), 0.24)

    # Modulated venous compliance and contractility, clamped.
    # C5: severe acidemia (cv_decomp→1) depresses the whole fetal contractility —
    # myocardial pump failure on top of the lost vasoconstriction → terminal hypotension.
    C_v_eff = max(min(cv.C_v + delta_Cv, 10.0), 0.5)
    c_h_f_eff = max(min((cv.c_h_f + delta_c) * (1.0 - cv_decomp_c), 3.0), 0.1)

    derivs = RegDerivatives(
        dR_c_a=dR_c_a,
        dDT_va=dDT_va,
        dDT_s=dDT_s,
        df_br=df_br,
        df_cr=df_cr,
        dp_a_bar=dp_a_bar,
        df_sa_o=df_sa_o,
        df_sb_o=df_sb_o,
        dtheta_vagal_exh=dtheta_vagal_exh,
        dDT_va_fast=dDT_va_fast,
    )
    outputs = RegOutputs(
        R_c_a_eff=R_c_a,        # the state value itself is what CV uses
        R_nc_eff=R_nc_eff,
        C_v_eff=C_v_eff,
        c_h_f_eff=c_h_f_eff,
        T_period=T_period,
    )
    return derivs, outputs
