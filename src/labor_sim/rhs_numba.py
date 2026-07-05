"""V2.6 — Numba-JIT reimplementation of the coupled-ODE right-hand side.

Numba `nopython` mode cannot consume the dataclass-based parameter / state /
derivative objects the pure-Python `model.rhs` uses, so this module is a
self-contained translation of the *same math* (cardiovascular Eqs 1–10,
metabolic 11–23, glycolysis/anaerobic/HCO3⁻ buffer 27–31, neural regulation
32–51, plus the V2 extensions) operating on:

  * the flat state vector `y` (35 elements, layout from `state.py`)
  * the flat parameter array `p` (`Parameters.to_array()`, layout from
    `parameters.PARAM_INDEX`)
  * scalar `R_um_a` (occluder-resolved umbilical resistance at time t) and
    `f_va_noise` (OU vagal-noise sample at time t), both resolved in Python
    by the backend and passed in.

Correctness is pinned by `tests/test_backend_equivalence.py`: the Numba
trajectory must match the pure-Python one within rtol=1e-4 over a 60 s
baseline run. If you edit `model.rhs` / any subsystem, mirror it here.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .parameters import PARAM_INDEX as _PI

# --- Parameter index constants (compile-time ints baked into the njit RHS) ---
# CV
_A_H = _PI["cv.a_h"]; _B_H = _PI["cv.b_h"]; _C_H_F = _PI["cv.c_h_f"]
_C_H_M = _PI["cv.c_h_m"]; _D_H_F = _PI["cv.d_h_f"]; _D_H_M = _PI["cv.d_h_m"]
_N = _PI["cv.n"]; _M = _PI["cv.m"]; _T_MAX = _PI["cv.t_max"]; _T_MIN = _PI["cv.t_min"]
_THETA = _PI["cv.theta"]; _NU = _PI["cv.nu"]; _H_M = _PI["cv.H_m"]
_C_M_A = _PI["cv.C_m_a"]; _C_M_V = _PI["cv.C_m_v"]; _C_A = _PI["cv.C_a"]
_C_V = _PI["cv.C_v"]; _C_UM = _PI["cv.C_um"]; _C_C = _PI["cv.C_c"]; _C_UT = _PI["cv.C_ut"]
_R_M_A = _PI["cv.R_m_a"]; _R_M_V = _PI["cv.R_m_v"]; _R_M = _PI["cv.R_m"]
_R_IVS = _PI["cv.R_ivs"]; _R_UT = _PI["cv.R_ut"]; _R_A = _PI["cv.R_a"]; _R_V = _PI["cv.R_v"]
_R_UM_A = _PI["cv.R_um_a"]; _R_UM_V = _PI["cv.R_um_v"]; _R_NC_0 = _PI["cv.R_nc_0"]
_R_C_V = _PI["cv.R_c_v"]
# MET
_A_B = _PI["met.a_b"]; _BETA_D = _PI["met.beta_d"]; _HB_M = _PI["met.Hb_m"]; _HB_F = _PI["met.Hb_f"]
_C1_M = _PI["met.c_1_m"]; _C2_M = _PI["met.c_2_m"]; _C1_F = _PI["met.c_1_f"]; _C2_F = _PI["met.c_2_f"]
_O2_M_A = _PI["met.O2_m_a"]; _O2_TH = _PI["met.O2_th"]; _K_TH = _PI["met.K_th"]
_OMET_C0 = _PI["met.O_met_c_0"]; _OMET_NC0 = _PI["met.O_met_nc_0"]
_K_CO2 = _PI["met.K_CO2"]; _LIL_K_CO2 = _PI["met.k_CO2"]; _D_CO2 = _PI["met.D_CO2"]; _D_O2 = _PI["met.D_O2"]
_P_CO2_IVS = _PI["met.P_CO2_ivs"]; _K_M_MET = _PI["met.K_M"]
_GL_A = _PI["met.GL_a"]; _LA_A = _PI["met.LA_a"]; _PY_A = _PI["met.PY_a"]; _H_A = _PI["met.H_a"]
_K1 = _PI["met.K_1"]; _K2 = _PI["met.K_2"]; _K3 = _PI["met.K_3"]; _K4 = _PI["met.K_4"]
_K5 = _PI["met.K_5"]; _K6 = _PI["met.K_6"]; _K7 = _PI["met.K_7"]; _K8 = _PI["met.K_8"]
_K9 = _PI["met.K_9"]; _K10 = _PI["met.K_10"]
_O2_AN_TH = _PI["met.O2_an_th"]; _V_MAX_AN = _PI["met.V_max_an"]; _SIG_AN_D = _PI["met.sigma_an_delta"]
_ALPHA_P = _PI["met.alpha_P"]; _KM_GL_AN = _PI["met.Km_gl_an"]
_K_BUF = _PI["met.k_buf"]; _K_A_EFF = _PI["met.K_a_eff"]
_ALPHA_CO2_BUF = _PI["met.alpha_CO2_buf"]; _MCT = _PI["met.mct_factor"]
_K_LA_CLEAR = _PI["met.k_la_clear"]
_H_LA_CLEAR_50 = _PI["met.H_la_clear_50"]; _N_LA_CLEAR = _PI["met.n_la_clear"]
# REG
_R_NC_MIN = _PI["reg.R_nc_min"]; _R_NC_MAX = _PI["reg.R_nc_max"]
_R_C_A_MIN = _PI["reg.R_c_a_min"]; _R_C_A_MAX = _PI["reg.R_c_a_max"]
_REG_T0 = _PI["reg.T_0"]
_F_BR_MIN = _PI["reg.f_br_min"]; _F_BR_MAX = _PI["reg.f_br_max"]
_F_CR_MIN = _PI["reg.f_cr_min"]; _F_CR_MAX = _PI["reg.f_cr_max"]
_F_HY_MIN = _PI["reg.f_hy_min"]; _F_HY_MAX = _PI["reg.f_hy_max"]
_G_CHEMO_BRADY = _PI["reg.G_chemo_brady"]            # C2 peripheral-chemoreflex brady
_K_HYPOMETAB = _PI["reg.k_hypometab"]; _HYPOMETAB_MAX = _PI["reg.hypometab_max"]  # CV3b
_P_O2_A_CHEMO_N = _PI["reg.P_O2_a_chemo_n"]; _K_CHEMO_BRADY = _PI["reg.k_chemo_brady"]
_ARTERIAL_O2_FW = _PI["reg.arterial_o2_fw"]          # Tier-1 flow-weighted arterial O2
_G_BETA_ADREN = _PI["reg.G_beta_adren"]; _TAU_BETA_ADREN = _PI["reg.tau_beta_adren"]  # C4 overshoot
_BETA_GATE = _PI["reg.beta_gate"]                   # C4 vagal-withdrawal gate on β expression
_TAU_CHEMO_LAG = _PI["reg.tau_chemo_lag"]            # C3 chemo onset lag
_G_BARO_ACUTE = _PI["reg.G_baro_acute"]; _P_BARO_ACUTE_REF = _PI["reg.p_baro_acute_ref"]
_G_BARO_RATE = _PI["reg.G_baro_rate"]; _PSI_BARO_FAST = _PI["reg.psi_baro_fast"]  # C3b phasic baro
_F_SA_MIN = _PI["reg.f_sa_min"]; _F_SA_MAX = _PI["reg.f_sa_max"]
_F_S_MIN = _PI["reg.f_s_min"]; _F_S_MAX = _PI["reg.f_s_max"]
_F_VA_MIN = _PI["reg.f_va_min"]; _F_VA_MAX = _PI["reg.f_va_max"]
_F_S_0 = _PI["reg.f_s_0"]; _F_S_INF = _PI["reg.f_s_inf"]
_F_CR_N = _PI["reg.f_cr_n"]; _F_BR_N = _PI["reg.f_br_n"]; _F_S_1 = _PI["reg.f_s_1"]
_F_SA_N = _PI["reg.f_sa_n"]; _F_SB_INF = _PI["reg.f_sb_inf"]
_TAU_PR_BR = _PI["reg.tau_pr_br"]; _TAU_PR_CR = _PI["reg.tau_pr_cr"]; _TAU_RC = _PI["reg.tau_Rc"]
_TAU_N_CR = _PI["reg.tau_n_cr"]; _TAU_N_BR = _PI["reg.tau_n_br"]
_TAU_T_S = _PI["reg.tau_T_s"]; _TAU_T_VA = _PI["reg.tau_T_va"]; _TAU_S = _PI["reg.tau_s"]
_TAU_T_VA_FAST = _PI["reg.tau_T_va_fast"]  # V2.8 — fast/phasic vagal HP pathway
_A_RESP = _PI["reg.A_resp"]; _F_RESP = _PI["reg.f_resp"]            # V2.9 breathing
_RESP_BOUT_S = _PI["reg.resp_bout_s"]; _RESP_PERIOD_S = _PI["reg.resp_period_s"]
_A_ACCEL = _PI["reg.A_accel"]; _ACCEL_PERIOD_S = _PI["reg.accel_period_s"]   # acceleration generator
_ACCEL_DUR_S = _PI["reg.accel_dur_s"]; _ACCEL_STATE_PERIOD_S = _PI["reg.accel_state_period_s"]
_ACCEL_ACTIVE_FRAC = _PI["reg.accel_active_frac"]; _ACCEL_QUIET_LEVEL = _PI["reg.accel_quiet_level"]
_IHRV_GAIN = _PI["reg.ihrv_gain"]                                   # intrinsic HRV
_K_RNC = _PI["reg.k_Rnc"]; _K_PR_S = _PI["reg.k_pr_s"]; _K_C = _PI["reg.k_c"]; _K_HY = _PI["reg.k_hy"]
_K_S = _PI["reg.k_s"]; _K_V = _PI["reg.k_v"]
_W_CR_VA = _PI["reg.W_cr_va"]; _W_BR_VA = _PI["reg.W_br_va"]
_W_BR_SB = _PI["reg.W_br_sb"]; _W_CR_SB = _PI["reg.W_cr_sb"]
_W_BR_SA = _PI["reg.W_br_sa"]; _W_CR_SA = _PI["reg.W_cr_sa"]
_G_T_VA_0 = _PI["reg.G_T_va_0"]; _G_T_VA_MIN = _PI["reg.G_T_va_min"]
_G_PRIME_T_S = _PI["reg.G_prime_T_s"]; _DELTA_G_T = _PI["reg.delta_G_T"]
_TAU_GS_P = _PI["reg.tau_gs_param"]; _TAU_GV_P = _PI["reg.tau_gv_param"]
_G_C = _PI["reg.G_c"]; _G_VA = _PI["reg.G_va"]; _REG_PSI = _PI["reg.psi"]
_G_CV_DECOMP = _PI["reg.G_cv_decomp"]; _H_CV_DECOMP_N = _PI["reg.H_cv_decomp_n"]
_K_CV_DECOMP = _PI["reg.k_cv_decomp"]                # C5 acidemia → BP-defense failure
_K_CV_ACC = _PI["reg.k_cv_acc"]; _K_CV_REC = _PI["reg.k_cv_rec"]  # CV1 hypoxia-reserve
_CV_DECOMP_THRESH = _PI["reg.cv_decomp_thresh"]      # CV1 burden→effect threshold
_K_CARD_FAT = _PI["reg.k_card_fat"]; _K_CARD_REC = _PI["reg.k_card_rec"]; _G_CARD = _PI["reg.G_card"]  # CV3c
_CARD_FAT_MYO = _PI["reg.card_fat_myo"]; _MYO_O2_REF = _PI["reg.myo_o2_ref"]; _G_MYO_DEMAND = _PI["reg.G_myo_demand"]  # CV3d
_CV_REC_REOX = _PI["reg.cv_rec_reox"]                # CV1b reoxygenation-gated recovery
_K_BRAIN_INJ = _PI["reg.k_brain_inj"]; _K_BRAIN_REC = _PI["reg.k_brain_rec"]
_BRAIN_INJ_MAP_THR = _PI["reg.brain_inj_map_thr"]    # CV3 cerebral brain-injury readout
_TAU_MAP_SLOW = _PI["reg.tau_map_slow"]              # CV3 slow MABP envelope decay
_TAU_MAP_UP = _PI["reg.tau_map_up"]                  # CV3 slow MABP envelope rise
_SIGMA_VAGAL = _PI["reg.sigma_vagal"]  # (unused in RHS — noise is exogenous)
_K_EXH = _PI["reg.k_exh"]; _K_REC = _PI["reg.k_rec"]; _O2_TH_EXH = _PI["reg.O2_th_exh"]
_VAGAL_FLOOR = _PI["reg.vagal_exh_floor"]
_MET_P_O2_A_N = _PI["met.P_O2_a_n"]; _MET_P_O2_C0 = _PI["met.P_O2_c_0"]
_MET_O2_A_N = _PI["met.O2_a_n"]; _MET_P_CO2_A_N = _PI["met.P_CO2_a_n"]

# Compartment tissue volumes (ml) — module constants in metabolic.py / glycolysis.py
_V_IVS = 200.0
_V_UM = 10.0
_V_C = 30.0
_V_NC = 2500.0
_Q_UM_BASELINE = 3.8

# Baseline-bias references (from regulation.py reg_rhs)
_F_VA_BASELINE = 6.95
_F_S_BASELINE = 1.82
_P_N_BARO = 50.0


@njit(cache=True, fastmath=False)
def _sigmoid_low_high(x, low, high, x_n, width):
    z = (x - x_n) / width
    if z >= 0.0:
        e = math.exp(-z)
        return (low * e + high) / (1.0 + e)
    e = math.exp(z)
    return (low + high * e) / (1.0 + e)


@njit(cache=True, fastmath=False)
def _safe_log_arg(num, den):
    ratio = num / den
    if ratio < 1e-6:
        ratio = 1e-6
    return math.log(ratio)


@njit(cache=True, fastmath=False)
def _o2_conc(P, Hb, c1, c2, a_b, beta_d):
    if P < 1e-6:
        P = 1e-6
    num = P * P * P + c2 * P
    return a_b * Hb * num / (num + c1) + beta_d * P


@njit(cache=True, fastmath=False)
def _po2_from_o2(O2, Hb, c1, c2, a_b, beta_d):
    tol = 1e-7
    O2c = O2 if O2 > 1e-6 else 1e-6
    # Newton with safeguards
    P = 25.0
    for _ in range(30):
        f = _o2_conc(P, Hb, c1, c2, a_b, beta_d) - O2c
        if abs(f) < tol:
            return P
        denom_sq = (P * P * P + c2 * P + c1)
        denom_sq = denom_sq * denom_sq
        df = a_b * Hb * (3.0 * P * P + c2) * c1 / denom_sq + beta_d
        if df <= 0.0:
            break
        P_new = P - f / df
        if P_new <= 0.0 or P_new > 500.0:
            break
        P = P_new
    # Bisection fallback
    lo = 1e-3
    hi = 500.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _o2_conc(mid, Hb, c1, c2, a_b, beta_d) > O2c:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            return mid
    return 0.5 * (lo + hi)


@njit(cache=True, fastmath=False)
def _g_h(t_in_cycle, H, n, m, t_max, t_min, theta, nu):
    t_p = t_min + (theta ** nu) / (H ** nu + theta ** nu) * (t_max - t_min)
    beta = (n + m) / n * t_p
    if t_in_cycle <= 0.0 or t_in_cycle >= beta:
        return 0.0
    num = (t_in_cycle ** n) * ((beta - t_in_cycle) ** m)
    den = (n ** n) * (m ** m) * ((beta / (n + m)) ** (n + m))
    return num / den


@njit(cache=True, fastmath=False)
def _heart_pressure(V_h, t_in_cycle, H, c_h, d_h, a_h, b_h, n, m, t_max, t_min, theta, nu):
    g = _g_h(t_in_cycle, H, n, m, t_max, t_min, theta, nu)
    passive = a_h * (V_h - b_h) * (V_h - b_h)
    active = (c_h * V_h - d_h) * g
    return passive + active


@njit(cache=True, fastmath=False)
def _valve(p_in, p_out, R):
    if p_in <= p_out:
        return 0.0
    return (p_in - p_out) / R


@njit(cache=True, fastmath=False)
def rhs_numba(t, y, p, R_um_a, f_va_noise, ihrv_dev):
    """Numba RHS. `R_um_a` and `f_va_noise` are pre-resolved scalars."""
    dydt = np.empty(39, dtype=np.float64)

    # ----- unpack state -----
    V_h_f = y[0]; V_h_m = y[1]; p_m_a = y[2]; p_m_v = y[3]; p_ut = y[4]
    p_a = y[5]; p_v = y[6]; p_c = y[7]; p_um = y[8]
    O2_ivs = y[9]; O2_um = y[10]; O2_c = y[11]; O2_nc = y[12]
    CO2_um = y[13]; CO2_c = y[14]; CO2_nc = y[15]
    GL_nc = y[16]; PY_nc = y[17]; LA_nc = y[18]; H_nc = y[19]
    R_c_a = y[20]; DT_va = y[21]; DT_s = y[22]; f_br = y[23]; f_cr = y[24]
    p_a_bar = y[25]; f_sa_o = y[26]; f_sb_o = y[27]
    HCO3_nc = y[28]; theta_vagal_exh = y[29]
    DT_va_fast = y[31]   # V2.8 — fast/phasic vagal HP state (index 31; 30 = phi_card)
    chemo_drive_state = y[32]   # C3 — lagged chemo bradycardia drive (index 32)
    p_a_bar_fast = y[33]        # C3b — fast-filtered arterial pressure for phasic baroreflex (index 33)
    beta_adren = y[34]          # C4 — β-adrenergic overshoot effector (index 34)
    D_cv = y[35]                # CV1 — cumulative-hypoxia decompensation reserve (index 35)
    B_inj = y[36]               # CV3 — cerebral brain-injury burden (index 36)
    MABP_slow = y[37]           # CV3 — slow MABP filter (sustained perfusion pressure, index 37)
    F_card = y[38]              # CV3c — myocardial fatigue (index 38)

    # ----- frequently used params -----
    a_b = p[_A_B]; beta_d = p[_BETA_D]
    Hb_f = p[_HB_F]; c1_f = p[_C1_F]; c2_f = p[_C2_F]
    Hb_m = p[_HB_M]; c1_m = p[_C1_M]; c2_m = p[_C2_M]

    # ----- metabolic-derived scalars for regulation -----
    P_O2_c = _po2_from_o2(O2_c, Hb_f, c1_f, c2_f, a_b, beta_d)
    P_CO2_nc = (CO2_nc - p[_LIL_K_CO2]) / p[_K_CO2]
    O2_a_3 = (O2_um + O2_c + O2_nc) / 3.0
    # Tier-1: flow-weighted arterial O2 (matches metabolic.py) so regulation senses
    # real UCO desaturation (umbilical flow→0 drops the stagnant high-O2 term out).
    _fw = p[_ARTERIAL_O2_FW]
    if _fw != 0.0:
        q_um = (p_a - p_um) / R_um_a
        if q_um < 0.0:
            q_um = 0.0
        q_ca = (p_a - p_c) / (R_c_a if R_c_a > 1e-9 else 1e-9)
        if q_ca < 0.0:
            q_ca = 0.0
        q_nc = (p_a - p_v) / p[_R_NC_0]
        if q_nc < 0.0:
            q_nc = 0.0
        q_tot = q_um + q_ca + q_nc
        if q_tot > 1e-9:
            O2_a_fw = (O2_um * q_um + O2_c * q_ca + O2_nc * q_nc) / q_tot
            O2_a_est = _fw * O2_a_fw + (1.0 - _fw) * O2_a_3
        else:
            O2_a_est = O2_a_3
    else:
        O2_a_est = O2_a_3
    P_O2_a_est = _po2_from_o2(O2_a_est, Hb_f, c1_f, c2_f, a_b, beta_d)

    # ================= regulation (Eqs 32–51 + V2.4) =================
    f_hy = _sigmoid_low_high(P_O2_c, p[_F_HY_MIN], p[_F_HY_MAX], p[_MET_P_O2_C0], p[_K_HY])
    f_va_baro = _sigmoid_low_high(f_br, p[_F_VA_MIN], p[_F_VA_MAX], p[_F_BR_N], p[_K_V])
    # C2/C3 — peripheral-chemoreflex bradycardia (high-at-low-PO2) with onset lag via
    # the chemo_drive state, + acute baroreflex on the occlusion-onset BP rise.
    hypox_act = _sigmoid_low_high(
        P_O2_a_est, 1.0, 0.0, p[_P_O2_A_CHEMO_N], p[_K_CHEMO_BRADY]
    )
    chemo_target = p[_G_CHEMO_BRADY] * hypox_act
    if p[_TAU_CHEMO_LAG] > 0.0:
        d_chemo_drive = (chemo_target - chemo_drive_state) / p[_TAU_CHEMO_LAG]
        chemo_brady_drive = chemo_drive_state
    else:
        d_chemo_drive = 0.0
        chemo_brady_drive = chemo_target
    # C4 β-adrenergic overshoot effector (state 33).
    if p[_G_BETA_ADREN] != 0.0:
        d_beta_adren = (p[_G_BETA_ADREN] * hypox_act - beta_adren) / p[_TAU_BETA_ADREN]
    else:
        d_beta_adren = 0.0
    f_baro_acute = p[_G_BARO_ACUTE] * (p_a_bar - p[_P_BARO_ACUTE_REF])
    if f_baro_acute < 0.0:
        f_baro_acute = 0.0
    # C3b phasic (rate) baroreflex: fast mean of p_a minus slow MABP; fires while pressure
    # rising, withdraws at plateau.
    baro_rate_drive = p[_G_BARO_RATE] * (p_a_bar_fast - p_a_bar)
    if baro_rate_drive < 0.0:
        baro_rate_drive = 0.0
    d_p_a_bar_fast = p[_PSI_BARO_FAST] * (p_a - p_a_bar_fast)
    f_va = (p[_W_BR_VA] * f_va_baro + p[_W_CR_VA] * f_cr + f_hy
            + chemo_brady_drive + f_baro_acute + baro_rate_drive)
    if f_va < 0.0:
        f_va = 0.0
    theta_cl = theta_vagal_exh
    if theta_cl < 0.0:
        theta_cl = 0.0
    elif theta_cl > 1.0:
        theta_cl = 1.0
    vagal_gain = p[_VAGAL_FLOOR]
    if (1.0 - theta_cl) > vagal_gain:
        vagal_gain = 1.0 - theta_cl
    f_va_eff = (f_va + f_va_noise) * vagal_gain
    if f_va_eff < 0.0:
        f_va_eff = 0.0

    k_s = p[_K_S]; f_s_inf = p[_F_S_INF]; f_s_0c = p[_F_S_0]; f_s_max = p[_F_S_MAX]
    arg_sa = -p[_W_BR_SA] * f_br + p[_W_CR_SA] * f_cr - f_sa_o
    arg_sb = -p[_W_BR_SB] * f_br + p[_W_CR_SB] * f_cr - f_sb_o
    e_sa = k_s * arg_sa
    if e_sa > 50.0:
        e_sa = 50.0
    elif e_sa < -50.0:
        e_sa = -50.0
    e_sb = k_s * arg_sb
    if e_sb > 50.0:
        e_sb = 50.0
    elif e_sb < -50.0:
        e_sb = -50.0
    f_sa_raw = f_s_inf + (f_s_0c - f_s_inf) * math.exp(e_sa)
    f_sb_raw = f_s_inf + (f_s_0c - f_s_inf) * math.exp(e_sb)
    f_sa = f_sa_raw
    if f_sa > f_s_max:
        f_sa = f_s_max
    elif f_sa < 0.0:
        f_sa = 0.0
    f_sb = f_sb_raw
    if f_sb > f_s_max:
        f_sb = f_s_max
    elif f_sb < 0.0:
        f_sb = 0.0

    f_s_min = p[_F_S_MIN]; f_s_1 = p[_F_S_1]
    if f_sb < f_s_min:
        f_s = 0.0
    else:
        f_s = _safe_log_arg(f_sb - f_s_min + f_s_1, f_s_1)

    # C5 + CV1: CV decompensation depresses the BP defenders. Two triggers (OR-combined):
    # χ(H_nc) legacy pH gate, and the CV1 cumulative-hypoxia reserve D_cv. D_cv accumulates
    # with hypox_act during each UCO and recovers between (k_cv_acc=0 → D_cv≡0 → legacy).
    # G_cv_decomp=0 → cv_decomp=0 → byte-identical V3.0 behaviour.
    if p[_K_CV_ACC] != 0.0:
        d_D_cv = (p[_K_CV_ACC] * hypox_act * (1.0 - D_cv)
                  - p[_K_CV_REC] * D_cv * (1.0 - p[_CV_REC_REOX] * hypox_act))
    else:
        d_D_cv = 0.0

    # CV3: slow MABP filter (sustained perfusion pressure) + cerebral brain-injury burden —
    # injury accrues only while the SUSTAINED MABP is below the autoregulation lower limit
    # (transient per-UCO dips are averaged out by the slow filter).
    _tau_map = p[_TAU_MAP_UP] if p_a_bar > MABP_slow else p[_TAU_MAP_SLOW]
    d_MABP_slow = (p_a_bar - MABP_slow) / _tau_map   # upper-envelope: fast up, slow down
    if p[_K_BRAIN_INJ] != 0.0:
        thr_b = p[_BRAIN_INJ_MAP_THR]
        inj_drive = (thr_b - MABP_slow) / thr_b
        if inj_drive < 0.0:
            inj_drive = 0.0
        d_B_inj = p[_K_BRAIN_INJ] * inj_drive * (1.0 - B_inj) - p[_K_BRAIN_REC] * B_inj
    else:
        d_B_inj = 0.0
    if p[_G_CV_DECOMP] != 0.0:
        chi_decomp = (H_nc - p[_H_CV_DECOMP_N]) / p[_K_CV_DECOMP]
        if chi_decomp < 0.0:
            chi_decomp = 0.0
        elif chi_decomp > 1.0:
            chi_decomp = 1.0
        thr = p[_CV_DECOMP_THRESH]
        if thr <= 0.0:
            reserve_drive = D_cv
        else:
            reserve_drive = (D_cv - thr) / (1.0 - thr)
            if reserve_drive < 0.0:
                reserve_drive = 0.0
            elif reserve_drive > 1.0:
                reserve_drive = 1.0
        drive = chi_decomp if chi_decomp > reserve_drive else reserve_drive  # max(χ_pH, ramp(D_cv))
        cv_decomp = p[_G_CV_DECOMP] * drive
        if cv_decomp > 1.0:
            cv_decomp = 1.0
        elif cv_decomp < 0.0:
            cv_decomp = 0.0
    else:
        cv_decomp = 0.0

    # CV3c: myocardial fatigue — cardiac work (HR ∝ T_0/T_period) under hypoxia. Folds into
    # the BP-defense failure; bradycardia spares it, vagotomy (higher HR) depletes it.
    if p[_K_CARD_FAT] != 0.0:
        _Tpf = p[_REG_T0] + DT_s + DT_va + DT_va_fast
        if _Tpf > 1.5:
            _Tpf = 1.5
        elif _Tpf < 0.24:
            _Tpf = 0.24
        hr_norm = p[_REG_T0] / _Tpf
        if p[_CARD_FAT_MYO] != 0.0:
            # CV3d — myocardial O2 balance: demand ∝ HR, supply ∝ arterial PO2 (coronary perfusion).
            myo_drive = p[_G_MYO_DEMAND] * hr_norm - P_O2_a_est / p[_MYO_O2_REF]
            if myo_drive < 0.0:
                myo_drive = 0.0
        else:
            myo_drive = hr_norm * hypox_act      # CV3c legacy driver
        d_F_card = p[_K_CARD_FAT] * myo_drive * (1.0 - F_card) - p[_K_CARD_REC] * F_card
    else:
        d_F_card = 0.0
    # Fold reserve into BP-defense whenever present (a frozen initial F_card = pre-depleted reserve),
    # independent of k_card_fat. Byte-identical when F_card == 0 (fold is identity). Mirrors model.py.
    if p[_G_CARD] * F_card != 0.0:
        cv_decomp = 1.0 - (1.0 - cv_decomp) * (1.0 - p[_G_CARD] * F_card)
        if cv_decomp > 1.0:
            cv_decomp = 1.0
        elif cv_decomp < 0.0:
            cv_decomp = 0.0

    delta_c = p[_G_C] * f_s
    if f_sa < f_s_min:
        delta_Cv = 0.0
    else:
        delta_Cv = p[_G_VA] * _safe_log_arg(f_sa - f_s_min + f_s_1, f_s_1)

    delta_R_nc = _sigmoid_low_high(f_sa, p[_R_NC_MIN], p[_R_NC_MAX], p[_F_SA_N], p[_K_RNC])
    R_nc_eff = p[_R_NC_0] + delta_R_nc * (1.0 - cv_decomp)   # C5 vasoconstriction failure

    R_star = _sigmoid_low_high(O2_a_est, p[_R_C_A_MIN], p[_R_C_A_MAX], p[_MET_O2_A_N], p[_K_C])

    tau_gs_p = p[_TAU_GS_P]
    g_arg = (f_va_eff - p[_F_VA_MIN]) / tau_gs_p
    if g_arg > 50.0:
        g_arg = 50.0
    elif g_arg < -50.0:
        g_arg = -50.0
    eg = math.exp(g_arg)
    G_T_s_dyn = p[_DELTA_G_T] * eg / (1.0 + eg)
    G_T_va_dyn = p[_G_T_VA_0] + p[_G_T_VA_MIN] * _sigmoid_low_high(
        f_sb, 0.0, 1.0, p[_F_SB_INF], p[_TAU_GV_P]
    )

    f_br_star = _sigmoid_low_high(p_a_bar, p[_F_BR_MIN], p[_F_BR_MAX], _P_N_BARO, p[_TAU_PR_BR])
    P_CO2_n = p[_MET_P_CO2_A_N]
    cr_sigmoid = _sigmoid_low_high(P_O2_a_est, p[_F_CR_MAX], p[_F_CR_MIN], p[_MET_P_O2_A_N], p[_TAU_PR_CR])
    cr_co2_factor = P_CO2_nc / P_CO2_n
    if cr_co2_factor < 1e-3:
        cr_co2_factor = 1e-3
    f_cr_star = cr_sigmoid * (math.log(cr_co2_factor) + 1.0)
    if f_cr_star > p[_F_CR_MAX]:
        f_cr_star = p[_F_CR_MAX]
    elif f_cr_star < p[_F_CR_MIN]:
        f_cr_star = p[_F_CR_MIN]

    f_sa_o_star = _sigmoid_low_high(P_O2_a_est, p[_F_SA_MIN], p[_F_SA_MAX], p[_MET_P_O2_A_N], p[_K_PR_S])
    f_sb_o_star = f_sa_o_star

    # V2.8 — split vagal heart-period drive into slow (tonic) + fast (phasic).
    # Slow uses the deterministic vagal output; fast carries only the OU noise.
    f_va_tonic = f_va * vagal_gain
    if f_va_tonic < 0.0:
        f_va_tonic = 0.0
    DT_va_slow_drive = G_T_va_dyn * (f_va_tonic - _F_VA_BASELINE)
    DT_va_fast_drive = G_T_va_dyn * (f_va_noise * vagal_gain)
    DT_s_drive = G_T_s_dyn * (f_s - _F_S_BASELINE) + p[_G_PRIME_T_S] * (f_s - _F_S_BASELINE)

    dydt[20] = (R_star - R_c_a) / p[_TAU_RC]
    dydt[21] = (-DT_va + DT_va_slow_drive) / p[_TAU_T_VA]
    dydt[22] = (-DT_s + DT_s_drive) / p[_TAU_T_S]
    dydt[31] = (-DT_va_fast + DT_va_fast_drive) / p[_TAU_T_VA_FAST]
    dydt[32] = d_chemo_drive   # C3 chemoreflex-onset lag
    dydt[33] = d_p_a_bar_fast  # C3b fast-filtered arterial pressure (phasic baroreflex)
    dydt[34] = d_beta_adren    # C4 β-adrenergic overshoot effector
    dydt[35] = d_D_cv          # CV1 cumulative-hypoxia decompensation reserve
    dydt[36] = d_B_inj         # CV3 cerebral brain-injury burden
    dydt[37] = d_MABP_slow     # CV3 slow MABP filter
    dydt[38] = d_F_card        # CV3c myocardial fatigue
    dydt[23] = (f_br_star - f_br) / p[_TAU_N_BR]
    dydt[24] = (f_cr_star - f_cr) / p[_TAU_N_CR]
    dydt[25] = p[_REG_PSI] * (p_a - p_a_bar)
    dydt[26] = (f_sa_o_star - f_sa_o) / p[_TAU_S]
    dydt[27] = (f_sb_o_star - f_sb_o) / p[_TAU_S]

    O2_th_exh = p[_O2_TH_EXH]
    hypox_ind = (O2_th_exh - O2_c) / O2_th_exh
    if hypox_ind < 0.0:
        hypox_ind = 0.0
    dydt[29] = p[_K_EXH] * hypox_ind * (1.0 - theta_cl) - p[_K_REC] * theta_cl

    # effector outputs
    T_period = p[_REG_T0] + DT_s + DT_va + DT_va_fast
    if T_period > 1.5:
        T_period = 1.5
    elif T_period < 0.24:
        T_period = 0.24
    # V2.9 fetal breathing RSA: direct (unfiltered) period modulation during
    # episodic bouts, gated by vagal tone. Off when A_resp=0. Mirrors model._breathing_dt.
    dt_breath = 0.0
    if p[_A_RESP] != 0.0 and (t % p[_RESP_PERIOD_S]) < p[_RESP_BOUT_S]:
        dt_breath = p[_A_RESP] * vagal_gain * math.sin(2.0 * math.pi * p[_F_RESP] * t)
    # C4 β-adrenergic: reservoir charges on hypox_act, expression gated by
    # (1 - beta_gate·hypox_act) so it discharges only on vagal withdrawal (release).
    beta_effect = beta_adren * (1.0 - p[_BETA_GATE] * hypox_act)
    # Acceleration generator: episodic movement accelerations SHORTEN the period (FHR rises), gated
    # by (1−hypox_act) so they vanish under hypoxia. Off when A_accel=0. Mirrors model._accel_dt.
    accel_dt = 0.0
    if p[_A_ACCEL] != 0.0:
        _tp = t % p[_ACCEL_PERIOD_S]
        if _tp < p[_ACCEL_DUR_S]:
            _state = 1.0 if (t % p[_ACCEL_STATE_PERIOD_S]) < p[_ACCEL_ACTIVE_FRAC] * p[_ACCEL_STATE_PERIOD_S] else p[_ACCEL_QUIET_LEVEL]
            _rise = 0.25 * p[_ACCEL_DUR_S]   # trapezoid: rise / plateau / fall (sustained peak)
            if _tp < _rise:
                _shape = _tp / _rise
            elif _tp > p[_ACCEL_DUR_S] - _rise:
                _shape = (p[_ACCEL_DUR_S] - _tp) / _rise
            else:
                _shape = 1.0
            _stress = 1.0 - hypox_act
            if _stress < 0.0:
                _stress = 0.0
            accel_dt = p[_A_ACCEL] * _state * _shape * _stress
    T_eff = T_period + dt_breath - beta_effect - accel_dt   # accel + β-adrenergic shorten the period
    if T_eff > 1.5:
        T_eff = 1.5
    elif T_eff < 0.24:
        T_eff = 0.24
    # Intrinsic-HRV surrogate: per-BEAT AR(2) deviation indexed
    # by floor(phi_card). T_eff·(1 + ihrv_gain·dev_k). Off when gain=0 / empty array.
    if p[_IHRV_GAIN] != 0.0 and ihrv_dev.shape[0] > 0:
        beat_k = int(y[30])
        if 0 <= beat_k < ihrv_dev.shape[0]:
            T_eff = T_eff * (1.0 + p[_IHRV_GAIN] * ihrv_dev[beat_k])
            if T_eff > 1.5:
                T_eff = 1.5
            elif T_eff < 0.24:
                T_eff = 0.24
    # V2.8/V2.9 cardiac-phase accumulator: dφ/dt = 1/T_eff (φ advances 1.0/cycle).
    dydt[30] = 1.0 / T_eff
    C_v_eff = p[_C_V] + delta_Cv
    if C_v_eff > 10.0:
        C_v_eff = 10.0
    elif C_v_eff < 0.5:
        C_v_eff = 0.5
    c_h_f_eff = (p[_C_H_F] + delta_c) * (1.0 - cv_decomp)   # C5 myocardial pump failure
    if c_h_f_eff > 3.0:
        c_h_f_eff = 3.0
    elif c_h_f_eff < 0.1:
        c_h_f_eff = 0.1

    # ================= cardiovascular (Eqs 1–10) =================
    H_f = 1.0 / T_eff
    H_m_val = p[_H_M]
    T_f = 1.0 / H_f
    T_m = 1.0 / H_m_val
    t_cyc_f = t % T_f
    t_cyc_m = t % T_m

    a_h = p[_A_H]; b_h = p[_B_H]
    n = p[_N]; m = p[_M]; t_max = p[_T_MAX]; t_min = p[_T_MIN]; theta = p[_THETA]; nu = p[_NU]
    p_h_f = _heart_pressure(V_h_f, t_cyc_f, H_f, c_h_f_eff, p[_D_H_F], a_h, b_h, n, m, t_max, t_min, theta, nu)
    p_h_m = _heart_pressure(V_h_m, t_cyc_m, H_m_val, p[_C_H_M], p[_D_H_M], a_h, b_h, n, m, t_max, t_min, theta, nu)

    q_f_out = _valve(p_h_f, p_a, p[_R_A])
    q_f_in = _valve(p_v, p_h_f, p[_R_V])
    q_c_a = (p_a - p_c) / R_c_a
    q_nc = (p_a - p_v) / R_nc_eff
    q_um_a = (p_a - p_um) / R_um_a
    q_c_v = (p_c - p_v) / p[_R_C_V]
    q_um_v = (p_um - p_v) / p[_R_UM_V]

    q_m_out = _valve(p_h_m, p_m_a, p[_R_M_A])
    q_m_in = _valve(p_m_v, p_h_m, p[_R_M_V])
    q_m_shunt = (p_m_a - p_m_v) / p[_R_M]
    q_ivs = (p_m_a - p_ut) / p[_R_IVS]
    q_ut = (p_ut - p_m_v) / p[_R_UT]

    dydt[0] = q_f_in - q_f_out          # dV_h_f
    dydt[1] = q_m_in - q_m_out          # dV_h_m
    dydt[2] = (q_m_out - q_m_shunt - q_ivs) / p[_C_M_A]   # dp_m_a
    dydt[3] = (q_m_shunt + q_ut - q_m_in) / p[_C_M_V]     # dp_m_v
    dydt[4] = (q_ivs - q_ut) / p[_C_UT]                   # dp_ut
    dydt[5] = (q_f_out - q_c_a - q_nc - q_um_a) / p[_C_A] # dp_a
    dydt[6] = (q_nc + q_c_v + q_um_v - q_f_in) / C_v_eff  # dp_v
    dydt[7] = (q_c_a - q_c_v) / p[_C_C]                   # dp_c
    dydt[8] = (q_um_a - q_um_v) / p[_C_UM]                # dp_um

    # ================= metabolic (Eqs 11–23, M_pH removed in V2.3) =================
    q_a_total = q_um_a + q_c_a + q_nc
    if q_a_total > 1e-9:
        O2_a = (O2_um * q_um_a + O2_c * q_c_a + O2_nc * q_nc) / q_a_total
        CO2_a = (CO2_um * q_um_a + CO2_c * q_c_a + CO2_nc * q_nc) / q_a_total
    else:
        O2_a = O2_um
        CO2_a = CO2_um

    P_O2_ivs = _po2_from_o2(O2_ivs, Hb_m, c1_m, c2_m, a_b, beta_d)
    P_O2_um = _po2_from_o2(O2_um, Hb_f, c1_f, c2_f, a_b, beta_d)
    P_CO2_um = (CO2_um - p[_LIL_K_CO2]) / p[_K_CO2]

    flow_gate = q_um_a / _Q_UM_BASELINE
    if flow_gate > 1.0:
        flow_gate = 1.0
    elif flow_gate < 0.0:
        flow_gate = 0.0
    S_O2_d = flow_gate * p[_D_O2] * (P_O2_ivs - P_O2_um)
    S_CO2_d = flow_gate * p[_D_CO2] * (p[_P_CO2_IVS] - P_CO2_um)

    O2_th = p[_O2_TH]; K_th = p[_K_TH]
    O_met_c0 = p[_OMET_C0]
    if O2_c >= O2_th:
        O_met_c = O_met_c0
    else:
        O_met_c = O_met_c0 + K_th * (O2_c - O2_th)
        if O_met_c < 0.0:
            O_met_c = 0.0
    O_met_nc0 = p[_OMET_NC0]
    if O2_nc >= O2_th:
        O_met_nc = O_met_nc0
    else:
        O_met_nc = O_met_nc0 + K_th * (O2_nc - O2_th)
        if O_met_nc < 0.0:
            O_met_nc = 0.0
    # CV3b hypometabolism — chemoreflex-gated suppression of O2 consumption (protective).
    if p[_K_HYPOMETAB] != 0.0:
        metab_suppress = p[_K_HYPOMETAB] * chemo_brady_drive
        if metab_suppress > p[_HYPOMETAB_MAX]:
            metab_suppress = p[_HYPOMETAB_MAX]
        _fm = 1.0 - metab_suppress
        O_met_c *= _fm
        O_met_nc *= _fm
    K_M = p[_K_M_MET]
    M_c = K_M * O_met_c
    M_nc = K_M * O_met_nc

    dydt[9] = (q_ivs * (p[_O2_M_A] - O2_ivs) - S_O2_d) / _V_IVS    # dO2_ivs
    dydt[10] = (q_um_a * (O2_a - O2_um) + S_O2_d) / _V_UM          # dO2_um
    dydt[11] = (q_c_a * (O2_a - O2_c) - O_met_c) / _V_C            # dO2_c
    dydt[12] = (q_nc * (O2_a - O2_nc) - O_met_nc) / _V_NC          # dO2_nc
    dydt[13] = (q_um_a * (CO2_a - CO2_um) + S_CO2_d) / _V_UM       # dCO2_um
    dydt[14] = (q_c_a * (CO2_a - CO2_c) + M_c) / _V_C              # dCO2_c
    dydt[15] = (q_nc * (CO2_a - CO2_nc) + M_nc) / _V_NC            # dCO2_nc

    # ================= glycolysis + anaerobic (GL→2LA+2H) + HCO3 buffer ======
    z = (O2_nc - p[_O2_AN_TH]) / p[_SIG_AN_D]
    if z >= 0.0:
        e = math.exp(-z)
        sigma_hyp = e / (1.0 + e)
    else:
        sigma_hyp = 1.0 / (1.0 + math.exp(z))
    gl_avail = GL_nc / (GL_nc + p[_KM_GL_AN])
    phi_an = p[_V_MAX_AN] * sigma_hyp * gl_avail   # anaerobic glucose-consumption (mM/s)
    # V3.1 — O2-gated, acidosis-suppressed oxidative lactate clearance
    # (see glycolysis.gly_rhs). (mM/s)
    g_acid = 1.0 / (1.0 + (H_nc / p[_H_LA_CLEAR_50]) ** p[_N_LA_CLEAR])
    phi_la_clear = p[_K_LA_CLEAR] * (1.0 - sigma_hyp) * g_acid * (LA_nc - p[_LA_A])

    dydt[16] = (q_nc * (p[_GL_A] - GL_nc) + p[_K1] - p[_K2] * GL_nc) / _V_NC - phi_an   # dGL
    dydt[17] = (q_nc * (p[_PY_A] - PY_nc) + p[_K3] * GL_nc - p[_K4] * PY_nc
                + p[_K5] * LA_nc) / _V_NC                                     # dPY (aerobic only)
    dydt[18] = (q_nc * p[_MCT] * (p[_LA_A] - LA_nc) + p[_K6] * PY_nc
                - p[_K5] * LA_nc + p[_K10] * (H_nc * 1e-9)) / _V_NC + 2.0 * phi_an - phi_la_clear   # dLA

    CO2_M = p[_ALPHA_CO2_BUF] * 1e-3 * P_CO2_nc
    H_M = H_nc * 1e-9
    HCO3_M = HCO3_nc * 1e-3
    buf_rate = p[_K_BUF] * (CO2_M - H_M * HCO3_M / p[_K_A_EFF]) * 1e3
    dydt[19] = (q_nc * (p[_H_A] - H_nc) + p[_K7] * LA_nc + p[_K8] * CO2_nc
                - p[_K9]) / _V_NC + 2.0 * phi_an * 1e6 + buf_rate * 1e6       # dH
    dydt[28] = buf_rate                                                       # dHCO3

    return dydt
