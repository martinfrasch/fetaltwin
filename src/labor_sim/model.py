"""Top-level RHS assembler.

Cardiovascular layer only.
+ metabolic layer (O2, CO2).
+ glycolysis & pH layer.
+ neural regulation layer (closes the loop on FHR, MABP, contractility, etc).

`rhs(t, y, params)` is a pure function (no globals) suitable for `solve_ivp`.
"""

from __future__ import annotations

import math

import numpy as np

from typing import Callable

from .cardiovascular import cv_rhs
from .glycolysis import gly_rhs
from .metabolic import met_rhs, po2_from_o2, pco2_from_co2
from .parameters import Parameters
from .regulation import reg_rhs, _sigmoid_low_high
from .state import (
    STATE_INDEX,
    BufState,
    CVState,
    GlyState,
    MetState,
    RegState,
    VarState,
)


def _breathing_dt(t: float, theta_clamped: float, reg) -> float:
    """V2.9 — fetal breathing-movement RSA: a direct sinusoidal heart-period
    modulation during episodic breathing bouts, gated by vagal tone.

    Injected directly on the period (not through the tau_T_va_fast pathway, whose
    ~0.4 Hz corner would attenuate the 0.5-1 Hz fetal HF band). Off when
    A_resp=0. The same vagal_gain = max(floor, 1-θ) gate applies, so vagal
    exhaustion suppresses the breathing HF band too.
    """
    if reg.A_resp == 0.0:
        return 0.0
    if (t % reg.resp_period_s) >= reg.resp_bout_s:   # apnea between bouts
        return 0.0
    vagal_gain = max(reg.vagal_exh_floor, 1.0 - theta_clamped)
    return reg.A_resp * vagal_gain * math.sin(2.0 * math.pi * reg.f_resp * t)


def _accel_dt(t: float, hypox_act: float, reg) -> float:
    """Episodic fetal-movement / behavioural-state FHR ACCELERATION as a direct heart-period
    SHORTENING (returns a positive amount to SUBTRACT from the period → FHR rises).

    Movement-coupled, behavioural-state-modulated, and suppressed by hypoxia: within an "active"
    behavioural epoch, raised-cosine acceleration pulses recur every accel_period_s; the amplitude is
    scaled down in the "quiet" epoch and gated by (1−hypox_act) so accelerations VANISH under hypoxia
    (the "loss of accelerations" sign and the CV4b accel:decel ratio reversal). GA-maturation enters
    via A_accel (set by apply_accel_generator). Off when A_accel=0 (byte-identical). Deterministic
    (pure function of t), so it adds no integration state and both backends stay equivalent.
    """
    if reg.A_accel == 0.0:
        return 0.0
    # Behavioural state: active sleep (frequent accels) vs quiet sleep (few). Slow square wave.
    in_active = (t % reg.accel_state_period_s) < reg.accel_active_frac * reg.accel_state_period_s
    state = 1.0 if in_active else reg.accel_quiet_level
    # Episodic acceleration pulse — TRAPEZOID (rise / plateau / fall) so the peak is SUSTAINED long
    # enough to register as a clinical acceleration (≥15 bpm for ≥15 s); a raised cosine only crosses
    # the amplitude threshold near its apex. rise = 25% of the duration → ~50% plateau.
    tp = t % reg.accel_period_s
    if tp >= reg.accel_dur_s:
        return 0.0
    rise = 0.25 * reg.accel_dur_s
    if tp < rise:
        shape = tp / rise
    elif tp > reg.accel_dur_s - rise:
        shape = (reg.accel_dur_s - tp) / rise
    else:
        shape = 1.0
    stress = max(0.0, 1.0 - hypox_act)   # movement/accels suppressed by hypoxia
    return reg.A_accel * state * shape * stress


def rhs(
    t: float,
    y: np.ndarray,
    params: Parameters,
    *,
    R_um_a_eff: float | None = None,
    f_va_noise: float = 0.0,
    ihrv_dev: np.ndarray | None = None,
) -> np.ndarray:
    """Right-hand side of the coupled ODE system.

    `R_um_a_eff` lets a scenario / occluder override the umbilical-artery
    resistance at time t. If None, the Table 1 baseline R_um_a is used.

    `f_va_noise` is the V2.4 exogenous vagal noise sample at time t (zero
    when no noise source is wired). Backends evaluate the noise process
    once per RHS call and pass the scalar in via this kwarg.
    """

    s_cv = CVState.from_array(y)
    s_met = MetState.from_array(y)
    s_gly = GlyState.from_array(y)
    s_reg = RegState.from_array(y)
    s_buf = BufState.from_array(y)   # V2.3 — HCO3_nc
    s_var = VarState.from_array(y)   # V2.4 — theta_vagal_exh
    DT_va_fast = y[STATE_INDEX["DT_va_fast"]]  # V2.8 — fast vagal HP (index 31)

    # ----- Pre-compute metabolic-derived signals for regulation -----------
    # Mixed arterial O2 (Eq 15) requires flows — we compute it after CV runs.
    # However regulation only needs scalar partial pressures derivable from
    # current state, so we compute these first using the current concentrations.
    P_O2_c = po2_from_o2(
        s_met.O2_c, params.met.Hb_f, params.met.c_1_f, params.met.c_2_f, params.met
    )
    P_CO2_nc = pco2_from_co2(s_met.CO2_nc, params.met)

    # Mixed arterial [O2] / PO2 — need flows. We'll first compute regulation
    # with a *baseline-state* estimate of O2_a (mix of compartment O2s),
    # then run CV with regulator outputs, then run metabolic with the actual
    # flows. Note: the regulator's chemoreceptor uses these only weakly so
    # using last-step mixing is acceptable.
    O2_a_3 = (s_met.O2_um + s_met.O2_c + s_met.O2_nc) / 3.0
    # Tier-1: flow-weighted arterial O2 (matches metabolic.py mixing) so regulation
    # senses the real arterial desaturation during UCO instead of the crude /3 proxy.
    _fw = params.reg.arterial_o2_fw
    if _fw != 0.0:
        R_um_use = R_um_a_eff if R_um_a_eff is not None else params.cv.R_um_a
        q_um = max((s_cv.p_a - s_cv.p_um) / R_um_use, 0.0)
        q_ca = max((s_cv.p_a - s_cv.p_c) / max(s_reg.R_c_a, 1e-9), 0.0)
        q_nc = max((s_cv.p_a - s_cv.p_v) / params.cv.R_nc_0, 0.0)
        q_tot = q_um + q_ca + q_nc
        if q_tot > 1e-9:
            O2_a_fw = (s_met.O2_um * q_um + s_met.O2_c * q_ca + s_met.O2_nc * q_nc) / q_tot
            O2_a_est = _fw * O2_a_fw + (1.0 - _fw) * O2_a_3
        else:
            O2_a_est = O2_a_3
    else:
        O2_a_est = O2_a_3
    P_O2_a_est = po2_from_o2(
        O2_a_est, params.met.Hb_f, params.met.c_1_f, params.met.c_2_f, params.met
    )

    # ----- C2/C3: peripheral-chemoreflex bradycardia drive + onset lag ----
    # Instantaneous target = G·σ(P_O2_a, high-at-low-PO2). With tau_chemo_lag>0 the
    # chemo_drive state (index 32) first-order-lags it so the chemoreflex onset is
    # delayed (transport+neural latency) and the baroreflex acts first → baro→chemo
    # saddle. tau=0 → state inert, instantaneous (V3.0 behaviour).
    hypox_act = _sigmoid_low_high(
        P_O2_a_est, 1.0, 0.0, params.reg.P_O2_a_chemo_n, params.reg.k_chemo_brady
    )
    chemo_target = params.reg.G_chemo_brady * hypox_act
    if params.reg.tau_chemo_lag > 0.0:
        chemo_drive_state = y[STATE_INDEX["chemo_drive"]]
        d_chemo_drive = (chemo_target - chemo_drive_state) / params.reg.tau_chemo_lag
        chemo_brady_drive = chemo_drive_state
    else:
        d_chemo_drive = 0.0
        chemo_brady_drive = chemo_target

    # C3b: phasic (rate) baroreflex — fast (tau~3 s) mean of p_a minus the slow 20 s MABP.
    # Positive while pressure is RISING (occlusion onset), withdraws as the slow mean
    # catches up → the early baro dip recovers before the lagged chemo nadir (saddle).
    p_a_bar_fast = y[STATE_INDEX["p_a_bar_fast"]]
    baro_rate_drive = params.reg.G_baro_rate * max(p_a_bar_fast - s_reg.p_a_bar, 0.0)
    d_p_a_bar_fast = params.reg.psi_baro_fast * (s_cv.p_a - p_a_bar_fast)

    # ----- C4: β-adrenergic post-occlusion overshoot effector (state 34) ----
    # Builds during occlusion-hypoxia (same hypox_act as the chemoreflex), decays with
    # tau_beta_adren > the vagal recovery, so after release it transiently SHORTENS the
    # heart period → FHR overshoot above baseline. G_beta_adren=0 → state inert.
    beta_adren = y[STATE_INDEX["beta_adren"]]
    if params.reg.G_beta_adren != 0.0:
        beta_target = params.reg.G_beta_adren * hypox_act
        d_beta_adren = (beta_target - beta_adren) / params.reg.tau_beta_adren
    else:
        d_beta_adren = 0.0

    # ----- C5 + CV1: late-stage CV decompensation drive (terminal hypotension) ----
    # cv_decomp depresses the sympathetic BP-defense in reg_rhs. Two triggers (OR):
    #   * χ_pH — legacy pH gate (severe acidemia), and
    #   * D_cv — CV1 cumulative-hypoxia reserve (index 35): accumulates with hypox_act
    #     during each UCO, recovers between (k_cv_acc=0 → D_cv≡0 → legacy pH-only).
    # G_cv_decomp=0 → cv_decomp=0 → byte-identical V3.0 behaviour.
    D_cv = y[STATE_INDEX["D_cv"]]
    if params.reg.k_cv_acc != 0.0:
        rec_gate = 1.0 - params.reg.cv_rec_reox * hypox_act   # CV1b: recovery needs reoxygenation
        d_D_cv = (params.reg.k_cv_acc * hypox_act * (1.0 - D_cv)
                  - params.reg.k_cv_rec * D_cv * rec_gate)
    else:
        d_D_cv = 0.0
    if params.reg.G_cv_decomp != 0.0:
        chi_decomp = min(max(
            (s_gly.H_nc - params.reg.H_cv_decomp_n) / params.reg.k_cv_decomp, 0.0), 1.0)
        thr = params.reg.cv_decomp_thresh
        if thr <= 0.0:
            reserve_drive = D_cv
        else:
            reserve_drive = min(max((D_cv - thr) / (1.0 - thr), 0.0), 1.0)
        drive = chi_decomp if chi_decomp > reserve_drive else reserve_drive  # max(χ_pH, ramp(D_cv))
        cv_decomp = min(max(params.reg.G_cv_decomp * drive, 0.0), 1.0)
    else:
        cv_decomp = 0.0

    # CV3c: myocardial fatigue — accumulates with cardiac work (HR ∝ T_0/T_period) under
    # hypoxia; folds into the BP-defense failure. Bradycardia (low HR) spares it; vagotomy
    # (higher HR) depletes it → worse decompensation (fixes the vagotomy direction).
    F_card = y[STATE_INDEX["F_card"]]
    if params.reg.k_card_fat != 0.0:
        T_period_fat = min(max(params.reg.T_0 + s_reg.DT_s + s_reg.DT_va + DT_va_fast, 0.24), 1.5)
        hr_norm = params.reg.T_0 / T_period_fat
        if params.reg.card_fat_myo != 0.0:
            # CV3d — myocardial O2 balance: demand ∝ HR, supply ∝ arterial PO2 (coronary perfusion).
            demand = params.reg.G_myo_demand * hr_norm
            supply = P_O2_a_est / params.reg.myo_o2_ref
            myo_drive = demand - supply
            if myo_drive < 0.0:
                myo_drive = 0.0
        else:
            myo_drive = hr_norm * hypox_act      # CV3c legacy driver
        d_F_card = (params.reg.k_card_fat * myo_drive * (1.0 - F_card)
                    - params.reg.k_card_rec * F_card)
    else:
        d_F_card = 0.0
    # Fold the myocardial-reserve fatigue into the BP-defense failure whenever reserve is
    # present — INDEPENDENT of whether fatigue is actively accumulating (k_card_fat). This lets
    # a FROZEN initial F_card (a pre-depleted reserve set at t=0, k_card_fat=0) still depress
    # BP defense. Byte-identical when F_card == 0 (the fold is
    # identity: 1−(1−cv)(1−0) = cv), so default/healthy runs are unchanged.
    if params.reg.G_card * F_card != 0.0:
        cv_decomp = min(max(1.0 - (1.0 - cv_decomp) * (1.0 - params.reg.G_card * F_card), 0.0), 1.0)

    # ----- CV3: cerebral brain-injury burden (the HI-injury predictand) ----
    # Accumulates when cerebral O2 (O2_c) falls below the injury threshold — which the
    # cerebral autoregulation defends until decompensation drops cerebral perfusion. So
    # B_inj tracks hypotension/decompensation, not pH. k_brain_inj=0 → B_inj≡0.
    # Slow MABP filter (sustained cerebral perfusion pressure) — averages out transient
    # per-UCO dips so only sustained hypotension drives injury.
    MABP_slow = y[STATE_INDEX["MABP_slow"]]
    _tau_map = params.reg.tau_map_up if s_reg.p_a_bar > MABP_slow else params.reg.tau_map_slow
    d_MABP_slow = (s_reg.p_a_bar - MABP_slow) / _tau_map   # upper-envelope: fast up, slow down
    B_inj = y[STATE_INDEX["B_inj"]]
    if params.reg.k_brain_inj != 0.0:
        thr_b = params.reg.brain_inj_map_thr
        inj_drive = max(0.0, (thr_b - MABP_slow) / thr_b)   # sustained MABP below autoregulation limit
        d_B_inj = params.reg.k_brain_inj * inj_drive * (1.0 - B_inj) - params.reg.k_brain_rec * B_inj
    else:
        d_B_inj = 0.0

    # ----- Regulation derivatives + effector outputs ----------------------
    reg_d, reg_out = reg_rhs(
        R_c_a=s_reg.R_c_a,
        DT_va=s_reg.DT_va,
        DT_s=s_reg.DT_s,
        f_br=s_reg.f_br,
        f_cr=s_reg.f_cr,
        p_a_bar=s_reg.p_a_bar,
        f_sa_o=s_reg.f_sa_o,
        f_sb_o=s_reg.f_sb_o,
        DT_va_fast=DT_va_fast,             # V2.8 — fast vagal HP state
        p_a=s_cv.p_a,
        O2_a=O2_a_est,
        P_O2_a=P_O2_a_est,
        P_O2_c=P_O2_c,
        P_CO2_nc=P_CO2_nc,
        O2_c=s_met.O2_c,                   # V2.4 — drives hypox_indicator
        theta_vagal_exh=s_var.theta_vagal_exh,  # V2.4 — exhaustion state
        f_va_noise=f_va_noise,             # V2.4 — exogenous OU noise sample
        chemo_brady_drive=chemo_brady_drive,  # C2/C3 — lagged chemo bradycardia
        baro_rate_drive=baro_rate_drive,   # C3b — phasic (rate) baroreflex
        cv_decomp=cv_decomp,               # C5 — acidemia-driven BP-defense failure
        cv=params.cv,
        met=params.met,
        reg=params.reg,
    )

    # ----- Cardiovascular with regulated effectors -----------------------
    # V2.9: add the fetal breathing-movement RSA term to the regulated period
    # and re-clamp. reg_out.T_period already = clamp(T_0+ΔT_s+ΔT_va+ΔT_va_fast);
    # breathing is a direct (unfiltered) modulation on top. T_eff drives BOTH the
    # CV pump rate and the phi_card beat-timing derivative so they stay coherent.
    theta_clamped = max(min(s_var.theta_vagal_exh, 1.0), 0.0)
    dt_breath = _breathing_dt(t, theta_clamped, params.reg)
    # C4 β-adrenergic effector SHORTENS the period (subtract before clamp). The reservoir
    # charges on hypox_act but its EXPRESSION is gated by (1 - beta_gate·hypox_act): during
    # occlusion (hypox_act≈1) it is suppressed so it does not blunt the vagal decel; on release
    # (hypox_act→0) the still-elevated reservoir discharges → post-release overshoot.
    # beta_gate=0 → ungated (V3.0 C4 behaviour).
    beta_effect = beta_adren * (1.0 - params.reg.beta_gate * hypox_act)
    accel_dt = _accel_dt(t, hypox_act, params.reg)   # episodic movement accelerations SHORTEN the period
    T_eff = min(max(reg_out.T_period + dt_breath - beta_effect - accel_dt, 0.24), 1.5)
    # Intrinsic-HRV surrogate: the regulated period T_eff is the
    # autonomic/Wang OVERLAY; the intrinsic pacemaker modulates it per BEAT by a
    # pre-generated AR(2) deviation indexed by floor(phi_card). T_final = T_eff·(1 +
    # ihrv_gain·dev_k). OFF when ihrv_gain=0 or ihrv_dev is None (V2.9 behaviour).
    if params.reg.ihrv_gain != 0.0 and ihrv_dev is not None and ihrv_dev.size:
        beat_k = int(y[STATE_INDEX["phi_card"]])
        if 0 <= beat_k < ihrv_dev.size:
            T_eff = min(max(T_eff * (1.0 + params.reg.ihrv_gain * ihrv_dev[beat_k]),
                            0.24), 1.5)
    H_f = 1.0 / T_eff                    # ← regulated fetal heart rate
    H_m = params.cv.H_m                  # maternal unchanged

    cv_d, flows = cv_rhs(
        t,
        V_h_f=s_cv.V_h_f,
        V_h_m=s_cv.V_h_m,
        p_m_a=s_cv.p_m_a,
        p_m_v=s_cv.p_m_v,
        p_ut=s_cv.p_ut,
        p_a=s_cv.p_a,
        p_v=s_cv.p_v,
        p_c=s_cv.p_c,
        p_um=s_cv.p_um,
        H_f=H_f,
        H_m=H_m,
        params=params.cv,
        R_c_a_eff=reg_out.R_c_a_eff,
        R_nc_eff=reg_out.R_nc_eff,
        C_v_eff=reg_out.C_v_eff,
        c_h_f_eff=reg_out.c_h_f_eff,
        R_um_a_eff=R_um_a_eff,
    )

    # ----- Metabolic with actual flows -----------------------------------
    # CV3b: chemoreflex-gated hypometabolism — the protective bradycardia suppresses O2
    # consumption. Gated on chemo_brady_drive so vagotomy (G_chemo_brady=0) removes it.
    if params.reg.k_hypometab != 0.0:
        metab_suppress = min(params.reg.k_hypometab * chemo_brady_drive, params.reg.hypometab_max)
    else:
        metab_suppress = 0.0
    met_d = met_rhs(
        O2_ivs=s_met.O2_ivs,
        O2_um=s_met.O2_um,
        O2_c=s_met.O2_c,
        O2_nc=s_met.O2_nc,
        CO2_um=s_met.CO2_um,
        CO2_c=s_met.CO2_c,
        CO2_nc=s_met.CO2_nc,
        q_ivs=flows.q_ivs,
        q_um_a=flows.q_um_a,
        q_c_a=flows.q_c_a,
        q_nc=flows.q_nc,
        H_plus=s_gly.H_nc,
        metab_suppress=metab_suppress,
        p=params.met,
    )

    gly_d = gly_rhs(
        GL_nc=s_gly.GL_nc,
        PY_nc=s_gly.PY_nc,
        LA_nc=s_gly.LA_nc,
        H_nc=s_gly.H_nc,
        HCO3_nc=s_buf.HCO3_nc,    # V2.3: bicarbonate state
        CO2_nc=s_met.CO2_nc,
        O2_nc=s_met.O2_nc,        # V2.2: drives hypoxic switch on LDH shunt
        q_nc=flows.q_nc,
        p=params.met,
    )

    dydt = np.concatenate(
        [
            cv_d.to_array(),
            np.array(
                [
                    met_d.dO2_ivs,
                    met_d.dO2_um,
                    met_d.dO2_c,
                    met_d.dO2_nc,
                    met_d.dCO2_um,
                    met_d.dCO2_c,
                    met_d.dCO2_nc,
                ],
                dtype=float,
            ),
            np.array(
                [gly_d.dGL_nc, gly_d.dPY_nc, gly_d.dLA_nc, gly_d.dH_nc],
                dtype=float,
            ),
            np.array(
                [
                    reg_d.dR_c_a,
                    reg_d.dDT_va,
                    reg_d.dDT_s,
                    reg_d.df_br,
                    reg_d.df_cr,
                    reg_d.dp_a_bar,
                    reg_d.df_sa_o,
                    reg_d.df_sb_o,
                ],
                dtype=float,
            ),
            np.array([gly_d.dHCO3_nc], dtype=float),   # V2.3 buffer slice
            np.array([reg_d.dtheta_vagal_exh], dtype=float),  # V2.4 VAR slice
            # V2.8/V2.9 cardiac-phase accumulator: dφ/dt = 1/T_eff, so φ advances
            # exactly 1.0 per cardiac cycle. T_eff includes the fast vagal
            # component AND the V2.9 breathing RSA term, and uses the same clamp
            # as the CV pump (and the Numba RHS), so beat timing tracks HRV and
            # the backends agree to machine eps.
            np.array([1.0 / T_eff], dtype=float),
            # V2.8 fast vagal HP slice (index 31) — appended last, after phase.
            np.array([reg_d.dDT_va_fast], dtype=float),
            # C3 chemoreflex-onset lag slice (index 32).
            np.array([d_chemo_drive], dtype=float),
            # C3b fast-filtered arterial pressure slice (index 33).
            np.array([d_p_a_bar_fast], dtype=float),
            # C4 β-adrenergic overshoot slice (index 34).
            np.array([d_beta_adren], dtype=float),
            # CV1 cumulative-hypoxia decompensation reserve slice (index 35).
            np.array([d_D_cv], dtype=float),
            # CV3 cerebral brain-injury burden slice (index 36).
            np.array([d_B_inj], dtype=float),
            # CV3 slow MABP filter slice (index 37).
            np.array([d_MABP_slow], dtype=float),
            # CV3c myocardial-fatigue slice (index 38).
            np.array([d_F_card], dtype=float),
        ]
    )
    return dydt
