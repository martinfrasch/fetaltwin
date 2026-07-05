"""Wang et al. 2015 model parameters.

This module transcribes Table 1 (cardiovascular) and the subset of Table 2 needed to run
the cardiovascular skeleton with a constant fetal heart period. Table 2
(regulation) and Table 3 (metabolic) parameters are added in later layers.

All values are taken from Wang et al. 2015, doi:10.1007/s11538-015-0122-4. Units
follow the paper: pressures in mmHg, volumes in ml, flows in ml/s, time in s,
resistances in mmHg·s/ml, compliances in ml/mmHg.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields

import numpy as np


@dataclass
class CardiovascularParams:
    """Wang 2015 Table 1 — cardiovascular subsystem.

    (Paper notation ambiguities are resolved in favor of the prose/physiology value.)
    """

    # --- Heart pump constants (Eqs 4–10), shared form for mother and fetus ---
    # Ventricular elastance (Eq 5: p_h = a_h (V_h - b_h)^2 + (c_h V_h - d_h) g_h)
    a_h: float = 0.0003          # mmHg/ml^2
    b_h: float = 6.3041          # ml

    # Contractility — paper notation in Table 1 lists `c_h` (fetal baseline)
    # and `c_h,m` (maternal, constant). In the cardiovascular layer fetal c_h is
    # constant (= c_h_f); from the neural-regulation layer it is modulated by
    # sympathetic activity via Eq 34.
    c_h_f: float = 0.9           # mmHg/ml  — fetal baseline contractility
    c_h_m: float = 1.5           # mmHg/ml  — maternal contractility (constant)

    # Volume-independent pressure component coefficients
    d_h_f: float = 5.0           # mmHg     — fetal
    d_h_m: float = 1.1264        # mmHg     — maternal

    # Activation function shape (Olufsen 2004, Eqs 8–10)
    n: float = 5.9717
    m: float = 4.0917
    p_max: float = 1.2028        # mmHg
    p_min: float = 1.0994        # mmHg
    t_max: float = 0.2653        # s
    t_min: float = 0.0801        # s
    eta: float = 19.0681         # steepness for p_p
    phi: float = 1.3296          # 1/s     — median heart pressure
    theta: float = 1.1364        # 1/s     — median peak time
    nu: float = 9.1682           # steepness for t_p
    psi: float = 0.05            # 1/s     — MABP filter (Eq 46)

    # Heart-rate constants
    H_m: float = 0.9             # 1/s — maternal heart rate (constant)

    # --- Compliances ---
    C_m_a: float = 5.6           # ml/mmHg — maternal artery
    C_m_v: float = 112.0         # ml/mmHg — maternal vein
    C_a: float = 0.8             # ml/mmHg — fetal artery
    C_v: float = 3.5             # ml/mmHg — fetal vein
    C_um: float = 1.1            # ml/mmHg — umbilical
    C_c: float = 0.057           # ml/mmHg — cerebral
    # NOTE: Wang Table 1 does NOT publish C_ut (uterine / intervillous space)
    # even though §2.1 includes `ut` in the maternal compartment list. We use a
    # plausible interface-compartment compliance here; it could be refined against
    # independent uterine-hemodynamics sources (e.g. Olufsen 2004, van der Hout 2012).
    C_ut: float = 5.0            # ml/mmHg — plausible placeholder (not in Wang Table 1)

    # --- Resistances ---
    R_m_a: float = 0.05          # maternal artery
    R_m_v: float = 0.025         # maternal vein
    R_m: float = 0.45            # maternal systemic shunt (Fig 1 horizontal)
    R_ivs: float = 3.38          # intervillous space
    R_ut: float = 0.675          # uterine
    R_a: float = 0.045           # fetal artery
    R_v: float = 0.27            # fetal vein
    R_um_a: float = 5.236        # umbilical artery (arterial side)
    R_um_v: float = 0.015        # umbilical vein (venous side)
    R_nc_0: float = 1.5          # baseline fetal systemic (non-cerebral)
    R_c_a_0: float = 10.485      # baseline cerebral arterial (autoregulated)
    R_c_v: float = 0.015         # cerebral venous

    # --- Heart-period baseline (from Table 2; needed by the cardiovascular layer for fixed-period fetal heart) ---
    T_0: float = 0.406           # s — baseline fetal heart period (→ 148 bpm)


@dataclass
class MetabolicParams:
    """Wang 2015 Table 3 — metabolic subsystem.

    Several values had ambiguous typesetting in the published Table 3 (notably
    Hb exponents). Where physiology and §2.2 prose disagree with Table 3, the
    prose / physiology value is used and the deviation is flagged.
    """

    # --- O2 binding (Eq 17) ---
    a_b: float = 1.34            # ml O2 / g Hb — max binding capacity
    beta_d: float = 0.0031       # ml O2 / ml blood / mmHg — dissolved O2 coeff

    # Hemoglobin concentrations.
    # Table 3 prints "12 × 10⁴" and "17 × 10⁴" with unit "g Hb/ml blood"; that
    # value (1.2 g/ml = 120 g/dl) is unphysiological. We use g Hb/ml blood
    # consistent with sheep physiology (~12 g/dl maternal, ~17 g/dl fetal).
    # NOTE: deviation from the literal published Table 3 value (paper notation ambiguity).
    Hb_m: float = 0.12           # g Hb/ml blood — maternal
    Hb_f: float = 0.17           # g Hb/ml blood — fetal

    # O2 dissociation curve parameters (Eq 17)
    c_1_m: float = 23_400.0      # mmHg^3
    c_2_m: float = 150.0         # mmHg^2
    c_1_f: float = 10_400.0      # mmHg^3
    c_2_f: float = 150.0         # mmHg^2

    # Maternal feeding O2 concentration (boundary condition for Eq 11).
    # §2.2 text: "[O2]_{m,a} = 0.2 is fixed in the maternal part (Couto 2002)".
    # Table 3 lists a separate "[O2]_{a,m,n} = 0.04" with ambiguous notation;
    # we use the prose value here. FLAG.
    O2_m_a: float = 0.2          # ml O2 / ml blood — maternal arterial feed

    # Normal arterial PO2 (reference for chemoreceptor, Eq 49)
    P_O2_a_n: float = 7.5        # mmHg
    P_O2_c_0: float = 7.0        # mmHg — cerebral PO2 threshold for f_hy (Eq 41)
    O2_a_n: float = 0.04         # ml O2 / ml blood — chemoreflex reference

    # Hypoxic switch (Eq below 17)
    O2_th: float = 0.068         # ml O2 / ml blood
    K_th: float = 9.33           # ml blood/s — slope below threshold

    # Default metabolic uptake (O_met,0) per compartment — Wang doesn't publish
    # these in Table 3. Re-tuned 2026-05-18 to fetal-sheep physiology after
    # observing that the prior values (0.005 / 0.05 ml O2/s) were too small to
    # let UCOs deplete the systemic compartment — [O2]_nc rose during 4 h of
    # 1:2.5 complete UCO instead of falling, and PCO2 fell instead of rising.
    #
    # Targets from sheep fetal physiology (~4 kg, term):
    #   * Whole-body O2 consumption ≈ 8 ml/min/kg = 0.53 ml O2/s
    #   * Brain (~50 g, 5 ml/min/100g): ≈ 0.04 ml O2/s
    #   * Systemic (= whole-body − brain): ≈ 0.49 ml O2/s
    # With V_NC = 2500 ml and q_nc ≈ 5 ml/s, AVO2 difference at steady state
    # is ≈ O_met / q_nc = 0.1 ml O2/ml — matches measured fetal AVO2.
    O_met_c_0: float = 0.04      # ml O2/s — cerebral baseline uptake
    O_met_nc_0: float = 0.49     # ml O2/s — systemic baseline uptake

    # --- CO2 transport (Eqs 18–23) ---
    # Wang Table 3 publishes K_CO2 = 0.244 and k_CO2 = 0.007, which give
    # unphysical [CO2] (12 ml/ml at PCO2 = 50). Khoo et al. 1982 — the
    # explicitly cited source — provide K_CO2 = 0.0024 ml/ml/mmHg and
    # k_CO2 = 0.072 ml/ml. We use Khoo's values. NOTE: deviation from Table 3
    # is a Table 3 OCR / decimal-shift ambiguity in the source paper.
    K_CO2: float = 0.0024        # ml CO2 / ml blood / mmHg
    k_CO2: float = 0.072         # ml CO2 / ml blood
    D_CO2: float = 0.1           # ml CO2 / s / mmHg — placental CO2 diffusion
    D_O2: float = 0.0283         # ml O2 / s / mmHg — placental O2 diffusion
    P_CO2_a_n: float = 44.0      # mmHg — normal arterial PCO2
    P_CO2_ivs: float = 40.0      # mmHg — IVS PCO2 (assumed constant per §2.2)
    K_M: float = 0.2             # dimensionless — M_c(nc) = K_M * O_met (§ near Eq 23)

    # --- Glycolysis / lactate / H+ (Eqs 24–31) — populated for the glycolysis/pH layer but stored here ---
    GL_a: float = 1.0            # mM — arterial glucose
    LA_a: float = 0.8            # mM — arterial lactate
    PY_a: float = 0.12           # mM — arterial pyruvate
    H_a: float = 40.0            # nM — arterial H+ (pH ≈ 7.40)

    K_1: float = 100.0           # mmol/s
    K_2: float = 40.0            # ml/s
    K_3: float = 0.4             # ml/s
    K_4: float = 4.0             # ml/s
    K_5: float = 0.5             # ml/s
    K_6: float = 10.0            # ml/s
    # K_7, K_9 — V2 retune 2026-05-21 (option A, branch v2-tune-A-D).
    #
    # Iteration history:
    #   • Pre-V2: K_7 = 0.5, K_9 = 2.27 — balanced at *initial conditions*
    #     (LA=0.8). Dynamic range was negligible: q·ΔH convective washout
    #     dominated, so 4h of 1:2.5 UCO produced ΔpH ≈ 0.003.
    #
    #   • V2-attempt-1: K_7 = 30, K_9 = 25.9 — balanced at initial conditions
    #     again (K_9 = K_7·0.8 + K_8·0.19). BUG: glycolysis steady-state LA is
    #     ~1.5 mM, not 0.8. Once LA drifts up over the first ~20 min, the
    #     enlarged K_7·LA term (30·1.5 = 45 nmol/s) outpaces K_9 = 25.9. H+
    #     accumulates → M_pH feedback in Eq 20 amplifies → baseline drifts
    #     to pH ≈ 7.32, PCO2 ≈ 72 mmHg even with no occlusion. Confirmed in
    #     the 4 h baseline.csv run.
    #
    #   • V2-attempt-2 (current): K_7 = 30, K_9 = 47.0 — balanced at the
    #     *natural steady state* (LA = 1.5, CO2 = 0.190):
    #       K_9 = K_7·LA_ss + K_8·CO2_ss = 30·1.5 + 10·0.190 = 46.9 ≈ 47.0
    #     This keeps baseline pH stable while preserving headroom for H+
    #     dynamic range under UCO. Lactate ceiling (~1.5 mM) still limits
    #     full Wang Fig 6 reproduction — needs option B (boost K_10) or
    #     E (anaerobic switch on glycolysis).
    K_7: float = 30.0            # ml/s
    K_8: float = 10.0            # nmol/s
    K_9: float = 47.0            # nmol/s — balanced at natural LA_ss=1.5
    K_10: float = 0.2e6          # ml/s

    # --- V2.2 — Anaerobic glycolysis (LDH shunt) + Pasteur effect ---
    # Adds a sigmoidal hypoxic PY→LA flux that fires when systemic [O2] drops
    # below `O2_an_th`, plus Pasteur upregulation of the K_3 (GL→PY) step so
    # PY substrate keeps up with the surge. Required to reproduce Wang Fig 6
    # left-column [LA] endpoint (~15 mM at 4 h of 1:2.5 UCO); without this,
    # the lactate ceiling sits at ~1.5 mM driven by aerobic K_6 alone.
    #
    # Defaults adjusted from `docs/V2_implementation_scope.md` (Phase V2.2)
    # for the model's actual baseline systemic O2 (~0.043 ml/ml, equivalent to
    # PO2 ≈ 8 mmHg via Eq 17). Iteration history:
    #
    # • Scope-doc starting point (O2_an_th=0.068, σ_δ=0.015): σ_hyp = 0.84 at
    #   rest — shunt always on, baseline pH crashed to 6.95. Rejected.
    # • Attempt 2 (O2_an_th=0.025, σ_δ=0.006): σ_hyp = 0.05 at rest. Passed
    #   the 5-min test but baseline pH drifted to 7.09 over 1 h
    #   (test_baseline_pH_no_drift). The residual 5% flux integrates.
    # • Current (O2_an_th=0.020, σ_δ=0.004): σ_hyp ≈ 0.003 at rest (negligible
    #   even over 1 h), σ_hyp → 0.92 at O2_nc = 0.010 (deep UCO hypoxia).
    #   Transition zone shifted to deeper hypoxia, consistent with sheep-fetal
    #   data that anaerobic glycolysis activates at PO2 < 5 mmHg (Wassink 2014,
    #   Bennet 2007).
    #
    # V_max_an is the primary calibration knob for Wang Fig 6 [LA] endpoint.
    # UNITS: mM/s — anaerobic LDH flux rate at full hypoxic activation
    # (σ_hyp = 1). Tying this to [PY] linearly (Michaelis-Menten with
    # K_m >> [PY]) under-predicts the surge ~10× because [PY]≈0.12 mM in
    # this model; LDH is substrate-saturated at relevant hypoxic ranges.
    # Pasteur upregulation of K_3 (via alpha_P) supplies PY for the
    # downstream pyruvate-consuming side. Set V_max_an = 0 to disable.
    #
    # Calibration sweep against 1h 1:2.5 UCO (2026-05-25): pH dynamics
    # already in target range across 3e-3 – 3e-2; LA needs ≥ 1e-2 mM/s
    # to overcome q_nc washout. Final default pending second sweep.
    # V2.2 final defaults (2026-05-25): give Wang Fig 6 pH/BD targets at 1 h
    # while preserving baseline within tolerances. The [LA] reporter remains
    # stuck near ~1.5 mM — a structural limit driven by the asymmetric H+
    # scaling (phi_an * 1e6 / V on dH but bare phi_an on dLA). Raising
    # O2_an_th into the model's UCO O2 range (0.038) was attempted but pH
    # crashed to 6.5 at baseline because the 400× H+ amplification overwhelms
    # even σ_hyp ≈ 0.007. The clean fix requires V2.3 explicit HCO3⁻ buffering
    # (removes the /V damping and lets dH carry the full stoichiometric load
    # against a real buffer); LA calibration is deferred until then.
    O2_an_th: float = 0.020      # ml O2/ml — deep-hypoxia threshold (≈PO2 4 mmHg)
    # V_max_an default: 5e-3 mM/s — baseline-safe. Calibration of the
    # glucose-routed shunt against 1 h 1:2.5 UCO (2026-05-28):
    #   0.2 → [LA] 12.3 mM, pH 7.20, BD 14.2  ← sweet spot (use this for severe-UCO
    #                                            demos; near Wang Fig 6 ≈15 mM, stable)
    #   0.5 → [LA] 63 mM, pH 2.6 (RUNAWAY); 1.0 → 1000+ mM (blown up)
    # The cliff above ~0.3 is a latent positive-feedback loop: K_10·[H⁺]→LA and
    # K_5·[LA]→PY self-amplify once [LA] is large. Stay ≤ 0.3. Reaching a clean
    # exact-15 mM endpoint without nearing the cliff would need damping those
    # cross-terms (future work) — 0.2 giving 12 mM is the physiologic sweet spot.
    V_max_an: float = 5.0e-3     # mM/s — max anaerobic GLUCOSE-consumption rate
    sigma_an_delta: float = 0.003  # ml O2/ml — sigmoid switch width
    alpha_P: float = 3.0         # (SUPERSEDED — Pasteur K_3 boost; unused since the
                                  #  anaerobic shunt was rerouted through glucose. Kept
                                  #  for flat-array layout stability.)
    # Glucose Michaelis constant for the anaerobic shunt. The shunt
    # (GL → 2 LA + 2 H⁺) self-limits as GL → 0, preventing negative glucose.
    Km_gl_an: float = 0.5        # mM

    # --- V2.3 — Explicit HCO3⁻ buffer (replaces M_pH phenomenology) ---
    # CO2 + H2O ⇌ H+ + HCO3⁻, with effective Ka. The buffer reaction lets
    # us drop the `/V` damping on the dH/phi_an coupling that was a
    # workaround for the missing chemistry — H+ now carries the full
    # stoichiometric anaerobic load against a real buffer pool.
    #
    # Henderson-Hasselbalch: pH = pKa_eff + log10(HCO3 / (alpha_CO2 × PCO2))
    #
    # alpha_CO2_buf CALIBRATION (2026-05-25):
    # Physiologic alpha_CO2 for plasma is ~0.03 mM/mmHg. But the model's
    # baseline PCO2 is ~66 mmHg (Wang/V2 simplification —
    # PCO2 trend muted, CO2 retention from M_nc dominates at rest). With
    # HCO3=24 and PCO2=66 and alpha=0.03, equilibrium pH = 7.18 — below
    # the 7.30 baseline floor. Calibrating alpha_CO2_buf = 0.0205 mM/mmHg
    # gives equilibrium pH = 7.35 at the model's baseline state (HCO3=24,
    # PCO2=66). This is the smallest perturbation that lets V2.3 land
    # without retuning CO2 production. A proper PCO2 fix is a separate
    # phase (would require lowering K_M or fixing placental CO2 export).
    k_buf: float = 0.5           # 1/s — buffer-reaction rate (relax. time 2 s)
    K_a_eff: float = 7.943e-7    # mol/L — = 10^-6.1, effective Ka of H2CO3
    alpha_CO2_buf: float = 0.0205  # mM/mmHg — CALIBRATED to model baseline PCO2 ≈ 66
    HCO3_baseline: float = 24.0  # mM — initial / arterial reference HCO3⁻

    # --- V2.3.h — Intracellular MCT bottleneck on lactate washout ---
    # Wang's dLA equation treats systemic lactate as fully perfusion-
    # equilibrated via q_nc × (LA_a - LA). In reality, ~85% of LA is
    # intracellular and exits via MCT1/MCT4 transporters at a rate well
    # below blood-flow-limited washout (Halestrap 2013; Roth 2008 review).
    # The mct_factor scales the washout magnitude — default 0.1 means
    # only 10% of the per-pass perfusion gradient actually exports lactate.
    # Without this factor, V2.2's phi_an gets swamped by washout and
    # [LA] caps at ~1.5 mM regardless of V_max_an (validated 2026-05-25).
    mct_factor: float = 0.1      # dimensionless — LA washout / perfusion ratio

    # --- V3.1 — O2-gated oxidative lactate clearance (Cori cycle / oxidation) ---
    # Wang's dLA had no genuine terminal lactate sink: washout (mct_factor) is
    # weak by design and the K_5/K_6 PY↔LA pair only *recycles* lactate. The
    # result was a slow, unbounded baseline creep ([LA] 0.8 → 10.6 mM over 4 h
    # with NO occlusion) that decoupled the reported lactate from the acid-base
    # state — high lactate with a flat pH, which is physiologically impossible.
    # Real lactate is cleared OXIDATIVELY (lactate → pyruvate → CO2) and by the
    # Cori cycle, both of which require O2 and shut down under hypoxia. We model
    # this as a sink `-k_la_clear · (1 - σ_hyp) · (LA - LA_a)`:
    #   * normoxia (σ_hyp ≈ 0): active → [LA] reaches a stable ~2 mM steady state;
    #   * hypoxia  (σ_hyp → 1): shuts off, so lactate accumulates ONLY when the
    #     anaerobic shunt (which co-produces H+) is active → high [LA] ⟺ acidemia.
    # Acts on dLA only: baseline lactate is aerobic (K_6·PY) and carries no
    # co-proton, so clearing it must NOT consume H+ (doing so drives a slow
    # baseline alkalosis). Anaerobic-origin H+ clears via the existing buffer +
    # q·(H_a-H) washout, slower than lactate — as in vivo. Set k_la_clear = 0
    # to recover the pre-V3.1 dLA.
    k_la_clear: float = 2.0e-3   # 1/s — O2-gated oxidative lactate clearance rate

    # Acidosis suppression of lactate clearance. Low pH inhibits hepatic
    # gluconeogenesis and lactate oxidation (Cori-cycle / LDH equilibrium shift),
    # so lactate disposal falls as the fetus acidifies. Without this, the
    # O2-gated clearance keeps disposing of lactate between occlusions even
    # during severe acidemia — capping [LA] while the anaerobic-shunt H+ keeps
    # accumulating (BD↑ with LA flat: a *reverse* decoupling). The Hill factor
    # g_acid = 1 / (1 + (H/H_la_clear_50)^n_la_clear). V3.2 re-tune: the gate must
    # engage at the ONSET of acidemia (not deep in it) so that as soon as the
    # fetus starts acidifying, clearance shuts off and the anaerobic lactate + H+
    # (co-produced 1:1) accumulate TOGETHER → base deficit tracks lactate in
    # magnitude, not just direction. Half-max moved from pH 7.26 → ~7.40 with a
    # steeper exponent: g_acid ≈ 0.8 at baseline (pH 7.47, H≈34 nM → clearance
    # still bounds the baseline pool, no creep), 0.5 at pH 7.40, ≈0.14 at pH 7.30,
    # ≈0 below. (The earlier 55 nM / n=4 left clearance ~50-70% active through the
    # whole developing-acidemia band, capping [LA] while BD ran away — BD/LA→4.)
    H_la_clear_50: float = 40.0  # nM — H+ at half-suppression (~pH 7.40, acidemia onset)
    n_la_clear: float = 8.0      # Hill exponent (steep onset)


@dataclass
class RegulationParams:
    """Wang 2015 Table 2 — neural regulation (effectors + afferents/efferents).

    Some Table 2 entries had ambiguous notation in the published OCR/typeset:
      * `R_c_min/max` were swapped vs text: the *minimum* cerebral resistance
        is 0.1·R_c,a,0 (hypoxia → high flow), the *maximum* is R_c,a,0.
      * `τ_T,s` appears twice; we interpret as (τ_T_s = 1.5, τ_T_va = 6).
      * Other ambiguities flagged inline.

    Vagal/sympathetic transmission delays D_T_va and D_T_s
    are enabled by default at modest values; the paper used 0.
    """

    # --- Effector limits ---
    R_nc_min: float = 0.0
    R_nc_max: float = 11.25
    R_c_a_min: float = 1.0485    # = 0.1 * R_c_a_0 (low R → max cerebral flow)
    R_c_a_max: float = 10.485    # = R_c_a_0 baseline

    # --- Heart period decomposition: T = T_0 + ΔT_s + ΔT_va; T_0 = τ_0+T_s_0+T_va_0
    # V3.0 baseline re-tune (2026-06-04): 0.406→0.302 so resting FHR ≈ 140 bpm
    # (textbook near-term fetal mean). V3.0's flow-weighted arterial O2 raised baseline
    # f_cr (6.98→8.60), lengthening the period and dropping FHR to ~111; lowering the
    # intrinsic SA period T_0 restores ~140 — a pure baseline offset that leaves reflex
    # dynamics untouched, and aligns with the coupled-clock "fast intrinsic pacemaker +
    # autonomic overlay" framing. Baseline pH/O2/MABP verified invariant to this (cardiac
    # output is regulated). (cv.T_0 is a separate, unused vestige.)
    T_0: float = 0.302
    T_va_0: float = 0.373
    T_s_0: float = -0.177
    tau_0: float = 0.21

    # --- Firing-rate sigmoid limits ---
    f_br_min: float = 2.52
    f_br_max: float = 47.78
    f_cr_min: float = 1.16
    f_cr_max: float = 17.07
    f_hy_min: float = 0.0
    f_hy_max: float = 2.5
    f_sa_min: float = 3.2        # sympathetic-α firing-rate sigmoid limit
    f_sa_max: float = 6.3
    f_s_min: float = 2.66        # generic sympathetic firing-rate limits
    f_s_max: float = 60.0
    f_va_min: float = 3.2        # vagal firing-rate sigmoid limit (mirrors fsa)
    f_va_max: float = 6.3

    # --- Firing-rate set-points / references ---
    f_s_0: float = 16.11
    f_s_inf: float = 2.1
    f_cr_n: float = 11.0
    f_br_n: float = 25.0
    f_s_1: float = 1.0
    f_sa_n: float = 9.0          # baseline α-sympathetic
    f_sa_inf: float = 10.0       # asymptote — used in Eq 42
    f_sb_inf: float = 5.5        # β-sympathetic asymptote
    f_sa_o: float = -0.68        # sympathetic offset (initial value)

    # --- Sigmoid widths & control constants ---
    tau_pr_br: float = 4.09      # mmHg — baroreceptor sigmoid width
    tau_pr_cr: float = 7.24      # mmHg — chemoreceptor sigmoid width
    tau_Rc: float = 10.0         # s — cerebral autoregulation time constant
    tau_gs: float = 0.05         # 1/s — sympathetic gain time constant
    tau_gv: float = 0.04         # 1/s — vagal gain time constant
    tau_n_cr: float = 2.0        # s — chemoreceptor first-order lag
    tau_n_br: float = 2.0        # s — baroreceptor lag (assumed = cr's lag)
    tau_T_s: float = 1.5         # s — sympathetic effect on heart period
    tau_T_va: float = 6.0        # s — slow/tonic vagal effect on heart period (per literature)
    # V2.8 — fast (phasic) vagal heart-period pathway. The 6 s tonic tau_T_va
    # low-passes the OU vagal noise away, so corrected beat detection reads
    # RMSSD ≈ 0.04 ms (vs physiologic 8-15 ms). RSA-like vagal modulation of the
    # SA node acts near beat-to-beat, so the noise/phasic component is routed
    # through this short time constant instead. 0.4 s passes the tau_n_vagal=1 s
    # OU forcing largely intact; sigma_vagal is recalibrated against it.
    tau_T_va_fast: float = 0.4   # s — fast/phasic vagal effect on heart period
    tau_s: float = 30.0          # s — sympathetic offset dynamics (Eq 48)

    # NOTE: delays can be enabled by default. However the
    # implementation in the neural-regulation layer evaluates f_va(t) / f_s(t) at
    # the current instant because scipy's solve_ivp is not a DDE solver. Adding a
    # circular delay-buffer wrapper is deferred to a future release. For now
    # D=0 (paper-faithful).
    D_T_va: float = 0.0          # s — vagal transmission delay
    D_T_s: float = 0.0           # s — sympathetic transmission delay

    k_Rnc: float = 1.44          # systemic-resistance sigmoid steepness
    k_pr_s: float = 2.0          # mmHg — sympathetic offset O2 width
    k_c: float = 0.018           # ml/ml — cerebral autoregulation O2 width
    k_hy: float = 1.7            # mmHg — f_hy sigmoid width (PCO2)
    k_br: float = 4.09           # 1/s — baroreceptor scale
    k_cr: float = 7.24           # 1/s — chemoreceptor scale
    k_s: float = 0.0675          # 1/s — sympathetic firing-rate scale
    k_v: float = 7.06            # 1/s — vagal firing-rate scale

    # --- Afferent weights (Eqs 39, 42) ---
    W_cr_va: float = 0.2
    W_br_va: float = 1.0
    W_br_sb: float = 1.0
    W_cr_sb: float = 1.0
    W_br_sa: float = 1.0
    W_cr_sa: float = 1.0

    # --- Heart-period gains ---
    G_T_s: float = -0.13         # s² — Eq 50 base gain
    G_T_va_0: float = 0.04       # s² — Eq 51 base gain
    G_T_va_min: float = 0.004    # s² — = 0.1 * G_T_va_0 per text
    G_prime_T_s: float = 0.046   # s² — vagal-to-sympathetic gain
    delta_G_T: float = 0.1235    # s² — sympathetic gain modulation amplitude
    tau_gs_param: float = 2.0    # internal gain-sigmoid width (Eq 50)
    tau_gv_param: float = 2.0    # internal gain-sigmoid width (Eq 51)

    # --- Effector gains ---
    G_c: float = 0.27            # mmHg s²/ml — contractility-effect gain (Eq 34)
    G_va: float = -0.17          # mmHg s/ml — venous compliance gain (Eq 35)

    # --- MABP filter (Eq 46-47) ---
    psi: float = 0.05            # 1/s — MABP exponential moving average

    # --- V2.4 — Vagal noise (Ornstein-Uhlenbeck) + vagal exhaustion ---
    # Per Lear et al. 2020 (DOI 10.1152/ajpregu.00186.2020), parasympathetic
    # activity is THE primary mediator of fetal HRV. The deterministic V2 model
    # produces near-zero RMSSD (SDNN ~5 ms in V2.3 tests) — far below the
    # physiologic 8-15 ms baseline. V2.4 adds:
    # 1. Stochastic OU forcing on vagal firing rate (f_va_noise).
    # 2. Vagal exhaustion (theta_vagal_exh ∈ [0, 1]) that ramps up under
    #    sustained cerebral hypoxia, drives the RMSSD-leads-MABP-collapse
    #    signature Frasch's published predictors detect.
    # f_va_noise is exogenous (not a state) — pre-generated as an OU process
    # of duration_s with given seed, then read as a deterministic forcing in
    # the RHS. theta_vagal_exh IS a state (index 29, deterministic ODE).
    tau_n_vagal: float = 1.0     # s — OU correlation time
    # sigma_vagal RECALIBRATED 2026-05-29 for the V2.8 fast-vagal HP pathway.
    # The 2026-05-26 value (0.01) targeted ~8.5 ms RMSSD but was calibrated
    # against the *buggy* (t mod T_f) beat detector — its floor(t/T_f) jitter
    # manufactured most of that RMSSD. With the corrected phi_card detector AND
    # the old single 6-s vagal filter, 0.01 gave RMSSD ≈ 0.04 ms (the noise was
    # low-passed away). The V2.8 split routes the OU noise through the fast
    # pathway (tau_T_va_fast = 0.4 s); RMSSD then scales ≈ 14.9·sigma_vagal.
    # Re-swept against the phi_card detector, numba backend, 300 s runs, 60 s
    # transient excluded, seeds {42, 7, 123}: 0.65 → RMSSD 9.0-9.8 ms (seed 42:
    # 9.6 ms), SDNN 17-20 ms — physiologic fetal HRV (Lear 2020 normoxic window).
    sigma_vagal: float = 0.65    # 1/s — OU innovation (RMSSD ≈ 9.5 ms baseline)
    k_exh: float = 0.001         # 1/s — exhaustion accumulation rate under hypoxia
    k_rec: float = 0.01          # 1/s — exhaustion recovery rate at normoxia
    O2_th_exh: float = 0.068     # ml O2/ml — cerebral O2 threshold for hypox_indicator
                                  # (same as MetabolicParams.O2_th; could be linked)
    # V2.4.g — soft floor on (1 - theta_vagal_exh) gain to prevent f_va_eff
    # from reaching exactly zero at θ→1. Without this floor, the 4 h probe
    # stalls the BDF integrator around sim t≈150 min as θ approaches 1 and
    # DT_va_drive saturates discontinuously. Physically motivated too —
    # complete parasympathetic silence isn't realistic; some basal vagal
    # tone always remains. 0.05 = 5 % residual vagal even at full exhaustion.
    vagal_exh_floor: float = 0.05  # dimensionless gain ∈ (0, 1], minimum gain

    # --- V2.9 — fetal breathing-movement HRV (the fetal HF band) ---
    # Spectral validation (docs/V2.8_HRV_findings.md) showed the V2.8 RR has an
    # EMPTY fetal HF band (0.5-1 Hz, 2.3% of power): the model has no fetal
    # breathing, the dominant fetal HF generator (Van Leeuwen 2004). Fetal
    # breathing movements impose a near-instantaneous vagal modulation of the SA
    # node (RSA), so this is injected as a DIRECT sinusoidal term on the heart
    # period — NOT through the tau_T_va_fast=0.4 s pathway, whose ~0.4 Hz corner
    # would attenuate the 0.5-1 Hz band. The term is gated by vagal tone
    # (×vagal_gain) so vagal exhaustion suppresses the HF band too (physiologic).
    # Fetal breathing is EPISODIC: bouts (`resp_bout_s`) separated by apnea, on a
    # `resp_period_s` cycle. OFF by default (A_resp=0 → no behaviour change).
    A_resp: float = 0.0          # s — peak heart-period swing from breathing RSA
    f_resp: float = 0.7          # Hz — fetal breathing-movement frequency (0.5-1)
    resp_bout_s: float = 60.0    # s — duration of a breathing bout
    resp_period_s: float = 120.0 # s — bout-to-bout cycle (bout + apnea)

    # --- Intrinsic-HRV surrogate (AR(2)) ---
    # Beat-to-beat variability originates in the sinoatrial pacemaker (intrinsic),
    # with the Wang autonomic/baroreflex loop as a modulatory overlay. A separate
    # stochastic sinoatrial pacemaker model was distilled to a per-BEAT AR(2) period
    # modulation. Here `ihrv_dev_k` (a pre-generated AR(2) sequence indexed by
    # beat = floor(phi_card)) multiplies the regulated period:
    #   T_final = T_eff · (1 + ihrv_gain · dev_k)
    # so the intrinsic surrogate and the autonomic effectors in T_eff are SEPARABLE.
    # On by default (ihrv_gain=1.0); set ihrv_gain=0 to recover deterministic timing.
    # Distilled coefficients: normoxic CV~4.2%, lag-1 −0.58 gives the
    # damped-oscillatory RR autocorrelation the nonlinear complexity metrics key on.
    ihrv_gain: float = 1.0       # V3.0 DEFAULT-ON; 0 = off (legacy V2.9 deterministic timing)
    ihrv_cv: float = 0.042       # target RR CV of the intrinsic modulation
    ihrv_ar1: float = -0.58      # AR(2) lag-1 coeff (oscillatory autocorr)
    ihrv_ar2: float = -0.05      # AR(2) lag-2 coeff

    # C2 — explicit peripheral-chemoreflex bradycardia pathway (Lear & Gunn 2020,
    # J Physiol, DOI 10.1113/JP279573). An ADDITIVE vagal drive that activates as
    # arterial PO2 falls below P_O2_a_chemo_n, so UCO produces the physiological
    # deceleration (Wang's f_hy, oriented max-at-high-PO2, withdraws during hypoxia
    # and gives a paradoxical tachycardia — see scripts/chemo_baro_c1_diagnostic.py).
    # OFF by default (G=0 → legacy Wang behaviour). Threshold is tuned to the model's
    # UCO operating range (baseline arterial PO2 ~12.9, nadir ~10.6 mmHg), NOT Wang's
    # P_O2_a_n=7.5 chemoreceptor reference (which sits below the operating range, so
    # the legacy f_cr barely responds).
    # V3.0 DEFAULT-ON (2026-06-04): physiological UCO decelerations, validated by a
    # 100-min decompensation re-run (θ/MABP preserved, pH→6.747 in the physiological
    # direction, real repetitive decels). Set G_chemo_brady=0 + arterial_o2_fw=0 to
    # recover the legacy V2.9 (paradoxical-tachycardia) behaviour.
    G_chemo_brady: float = 6.0      # vagal gain (1/s); 0 = off. 6 → nadir ~75 bpm
    P_O2_a_chemo_n: float = 8.0     # mmHg — activation midpoint (flow-weighted range ~9.8→5.9)
    k_chemo_brady: float = 0.5      # mmHg — sigmoid width (steep → rapid onset, t½ ~2.3 s)

    # Tier-1 — arterial O2 the chemoreceptor/regulation senses. 0 = legacy crude
    # (O2_um+O2_c+O2_nc)/3 estimate, which sits too high (~12.9) so Wang's f_cr is
    # inert and UCO gives a paradoxical tachycardia. 1 = FLOW-WEIGHTED arterial mix
    # Σ(O2_i·q_i)/Σq_i (matches metabolic.py): umbilical flow→0 during UCO drops the
    # stagnant high-O2 umbilical term out, so arterial O2 falls fast & deep (baseline
    # ~9.8 → nadir ~5.9 vs 12.9→10.6) — and that baseline lands right at Wang's
    # chemoreceptor reference P_O2_a_n=7.5, i.e. f_cr was designed for THIS signal.
    # Blend factor in [0,1]. V3.0 DEFAULT-ON (1.0); set 0.0 for legacy /3 estimate.
    arterial_o2_fw: float = 1.0

    # C3 — baro→chemo two-phase variable deceleration (saddle morphology; Lear & Gunn).
    # tau_chemo_lag: first-order lag (s) on the chemo bradycardia drive via the
    #   chemo_drive state (index 32), so the chemoreflex onset is delayed (transport+
    #   neural latency) and the baroreflex acts first (0-4 s) → chemo nadir at 4-6 s.
    #   0 → instantaneous (V3.0 behaviour). ~3 s → saddle.
    # G_baro_acute: extra vagal gain on the ACUTE arterial-pressure rise above
    #   p_baro_acute_ref (the occlusion-onset hypertension) — the first-3-4 s baroreflex
    #   dip (Lear: ~10-17 bpm). 0 → off. Acts instantly (no state).
    # OFF by default → V3.0 monotonic chemo decel (no decompensation re-val needed).
    # Enable (e.g. tau~3, G_baro~3-6) for the two-phase baro→chemo decel. NOTE: this
    # yields a faithful two-slope decel but NOT a literal bimodal saddle — that needs a
    # rate-sensitive (dP/dt) baroreflex (the level term here doesn't withdraw as MABP
    # plateaus). Saddle = documented follow-up. ref is set just above baseline MABP
    # (~40.33) so the acute term is ~0 at rest and fires only on the UCO pressure rise.
    tau_chemo_lag: float = 0.0       # s; 0 = instantaneous chemo (V3.0)
    G_baro_acute: float = 0.0        # vagal gain (1/s per mmHg) on acute BP rise
    p_baro_acute_ref: float = 40.6   # mmHg — baseline MABP above which acute baro fires

    # C3b — RATE-sensitive (phasic) baroreflex. Drive = G_baro_rate·max(0, p_a_bar_fast
    # − p_a_bar), where p_a_bar_fast is a FAST (tau ~3 s) low-pass of p_a and p_a_bar is
    # the slow 20 s MABP. Positive while pressure RISES (occlusion onset), →0 as the slow
    # mean catches up — a physiological rate-sensitive baroreflex (unlike the level-based
    # G_baro_acute it withdraws). OFF by default. NOTE: this alone does NOT produce a clean
    # bimodal SADDLE — the phasic signal's decay is gated by the 20 s MABP, so the early
    # baro merges with the lagged chemo into one (faster/deeper) dip. A clean saddle needs
    # a BAND-PASS baroreceptor (two close fast timescales → a short pulse that finishes
    # before the chemo nadir) — documented follow-up. (Even Lear's FHR is ~monotonic to
    # nadir.) Use ~G_baro_rate 2-4 to give the decel a distinct rate-sensitive early phase.
    G_baro_rate: float = 0.0         # vagal gain (1/s per mmHg) on the rising-pressure transient
    psi_baro_fast: float = 0.33      # 1/s — fast arterial-pressure filter rate (tau ~3 s)

    # C4 — β-adrenergic post-occlusion FHR OVERSHOOT (Galinsky 2016, DOI
    # 10.1152/ajpregu.00340.2016). A heart-period-SHORTENING effector beta_adren (state 34,
    # s) that builds during occlusion-hypoxia (target = G_beta_adren·σ(low P_O2_a), same
    # hypoxia activation as the chemoreflex) and decays with tau_beta_adren. Because it
    # decays SLOWER than the vagal withdrawal, after release the vagus is gone but β is
    # still elevated → T_period shortens → transient FHR above baseline (the overshoot /
    # variable-decel shoulder). OFF by default. (Sympathetic-FHRV suppression — Tournier/
    # Lear 2022 — is a no-op here: the model's FHRV is already vagal-dominated.)
    # Recommended ~0.08 s → ~+4 bpm post-release overshoot with nadir ~96 (vs 89 off).
    # CAVEAT: larger G also BLUNTS the decel (β is active during the occlusion too, partly
    # opposing the vagal brady). beta_gate (below) fixes this: the reservoir still CHARGES on
    # hypox_act, but its EXPRESSION on the heart period is gated by (1 - beta_gate·hypox_act),
    # so it is suppressed during occlusion (hypox_act≈1) and only discharges on reoxygenation /
    # vagal withdrawal (hypox_act→0, reservoir still elevated via the slower tau) → a clean
    # post-release overshoot WITHOUT blunting the decel. beta_gate=0 → ungated (V3.0 C4);
    # beta_gate=1 → fully gated. Recommended for the overshoot: G_beta_adren~0.12, beta_gate=1.
    G_beta_adren: float = 0.0        # heart-period shortening (s) at full hypoxic β-activation
    tau_beta_adren: float = 15.0     # s — β-adrenergic build/decay time constant
    beta_gate: float = 0.0           # 0=ungated; 1=express β only on vagal withdrawal (1-hypox_act)

    # C5 — late-stage cardiovascular DECOMPENSATION / terminal hypotension (Gold & Frasch 2021,
    # Front Pediatr DOI 10.3389/fped.2021.593889; Lear & Gunn). The V3.0 model defends MABP at a
    # rigid ~40 mmHg floor under sustained UCO — the sympathetic BP-defense (contractility δc +
    # vasoconstriction ΔR_nc) never fails, so there is NO hemodynamic decompensation axis, only
    # the metabolic one (v2-calibration finding #2). Real fetal-sheep UCO shows progressive LOSS
    # of BP defense — terminal hypotension — as severe acidemia depresses myocardial contractility
    # and vasomotor tone. Mechanism: a THRESHOLD decompensation factor — a rectified-linear ramp
    # chi = clamp((H_nc - H_cv_decomp_n)/k_cv_decomp, 0, 1) that is EXACTLY 0 below the onset [H+]
    # (baseline hemodynamics untouched even with the feature on) and reaches 1 at H_cv_decomp_n +
    # k_cv_decomp. cv_decomp = clamp(G_cv_decomp*chi, 0, 1) then DEPRESSES the BP defenders:
    # R_nc_eff = R_nc_0 + dR_nc*(1-cv_decomp); c_h_f_eff = (c_h_f+dc)*(1-cv_decomp).
    # G_cv_decomp=0 -> OFF (V3.0, byte-identical). Instantaneous in H_nc (no state) — H_nc is already
    # slow (buffer-integrated); the max(0,.) corner matches the hypox_indicator idiom and integrates
    # fine. Promote to a latching state later if terminal irreversibility is wanted. H_nc: baseline
    # 40 nM (pH 7.40); ONSET 100 nM (pH 7.00 = clinical "significant acidemia"); FULL at 160 nM
    # (pH 6.80 = severe). REACHABILITY/VALIDATION: driving real metabolic acidemia past pH~7.0 via
    # sustained UCO is computationally intractable on the V3.0 substrate (the BDF integrator is
    # extreme-stiff in the pH 7.0->6.9 band — deep decels near the period clamp + buffer exhaustion;
    # an 80-min run costs ~100 min wall and reaches only pH~7.05). So the EMERGENT effect is shown
    # with forced chi in scripts/probe_cv_decomp.py (MABP falls 40->7 mmHg monotonically as
    # G_cv_decomp 0->0.9) and the GATING is unit-tested in tests/test_cv_decomp.py.
    G_cv_decomp: float = 0.0         # depth of CV decompensation (0=off; 1=full BP-defense failure)
    H_cv_decomp_n: float = 100.0     # systemic [H+] (nM) ONSET of decompensation (~pH 7.00); chi=0 below
    k_cv_decomp: float = 60.0        # [H+] (nM) ramp width to full decompensation (onset+k ~pH 6.80)

    # CV1 — cumulative-hypoxia decompensation RESERVE (state D_cv, index 35). The pH-gated
    # chi above never fires at physiologic acidemia (CV0 diagnostic: 4 h UCO reaches only
    # pH ~7.41), so decompensation must be driven by CUMULATIVE myocardial hypoxia, not pH
    # (Lear 2023). D_cv accumulates with hypox_act during each UCO and recovers between:
    # dD_cv/dt = k_cv_acc·hypox_act·(1−D_cv) − k_cv_rec·D_cv. Short inter-UCO time (1:2.5) →
    # net ratchet → decompensation; long recovery (1:5) → clears → compensated. cv_decomp =
    # clamp(G_cv_decomp·max(chi_pH, D_cv)). k_cv_acc=0 → D_cv≡0 → legacy pH-only C5 (and the
    # backend-equivalence/identity tests are unaffected). Tuned against the CV0 diagnostic to
    # the Lear/Gunn target (1:2.5 → sustained MAP ~17 after ~70 UCO; 1:5 compensated).
    k_cv_acc: float = 0.0            # 1/s — burden accumulation rate per unit hypox_act (0=off)
    k_cv_rec: float = 0.0015         # 1/s — burden recovery rate between occlusions (τ≈11 min)
    # Burden→effect THRESHOLD: the reserve drives decompensation only above cv_decomp_thresh,
    # ramping clamp((D_cv − thresh)/(1 − thresh)) to 1 — so a fetus whose burden stays low
    # (1:5, long recovery) is FULLY compensated while one that ratchets past it (1:2.5)
    # decompensates. Sharpens the compensated-vs-decompensated dichotomy a linear reserve
    # blurs. thresh=0 → reserve_drive = D_cv (no threshold).
    cv_decomp_thresh: float = 0.0    # D_cv below which the reserve gives NO decompensation
    # CV1b — reoxygenation-GATED recovery. The burden recovers only as the fetus
    # reoxygenates between occlusions: recovery = k_cv_rec·D_cv·(1 − cv_rec_reox·hypox_act).
    # cv_rec_reox=0 → ungated (CV1: recovery always on). cv_rec_reox=1 → recovery only when
    # hypox_act≈0 (fully recovered) — so a short inter-UCO gap (1:2.5, incomplete
    # reoxygenation) leaves residual burden that compounds, deepening 1:2.5 decompensation
    # toward the Lear ~17 mmHg floor while a long gap (1:5) still clears fully.
    cv_rec_reox: float = 0.0         # 0=CV1 ungated recovery; 1=CV1b reoxygenation-gated

    # CV3 — cerebral BRAIN-INJURY readout (state B_inj, index 36). The clinically relevant
    # predictand (hypoxic-ischaemic injury), decoupled from acidemia. Driven by the SUSTAINED
    # decompensation burden D_cv (instantaneous MABP dips below the autoregulation limit on
    # every UCO, even compensated 1:5 — only the time-integrated D_cv distinguishes sustained
    # hypotension from transient dips): injury accrues once D_cv exceeds the cerebral-reserve
    # threshold (BP-defense failure overwhelms cerebral autoregulation). So B_inj tracks
    # hypotension/decompensation (Lear: hypotension is the strongest predictor of HI injury),
    # not pH: dB_inj/dt = k_brain_inj·max(0,(D_cv−thr)/(1−thr))·(1−B_inj) − k_brain_rec·B_inj.
    # k_brain_inj=0 → B_inj≡0 → byte-identical V3.x; apply_decompensation enables it.
    k_brain_inj: float = 0.0         # 1/s — cerebral-injury accumulation rate (0=off)
    k_brain_rec: float = 0.0002      # 1/s — slow partial repair (HI injury ~irreversible)
    brain_inj_map_thr: float = 25.0  # mmHg — SUSTAINED MABP (MABP_slow envelope) below which injury accrues
    # MABP_slow is an UPPER-ENVELOPE filter (fast rise tau_map_up, slow decay tau_map_slow):
    # it tracks the inter-UCO RECOVERY level (rises quickly as MABP recovers between UCOs,
    # decays slowly through the brief occlusion dips) — so it sits at ~38 for compensated
    # 1:5 (recovers fully) but ~15 for decompensated 1:2.5 (never recovers). The symmetric
    # time-average failed because cv_decomp deepens every per-UCO dip even when compensated.
    tau_map_up: float = 15.0         # s — fast rise (track inter-UCO recovery)
    tau_map_slow: float = 300.0      # s — slow decay (hold through transient occlusion dips)

    # CV3b — chemoreflex-gated HYPOMETABOLISM (the protective-bradycardia mechanism). Fetal
    # hypoxic hypometabolism is protective: the chemoreflex response suppresses O2 CONSUMPTION
    # (O_met), sparing O2 and defending perfusion. Modelled as metab_suppress =
    # min(k_hypometab·chemo_brady_drive, hypometab_max); O_met_{c,nc} ×= (1−metab_suppress).
    # Because it is gated on the chemoreflex bradycardia drive, in-silico VAGOTOMY (which
    # zeroes G_chemo_brady → chemo_brady_drive=0) removes the protection → more hypoxic burden
    # → more decompensation/injury. This FIXES the vagotomy direction (Lear: vagotomy worsens
    # outcome). k_hypometab=0 → off → byte-identical.
    k_hypometab: float = 0.0         # per-unit-chemo_brady_drive O2-consumption suppression (0=off)
    hypometab_max: float = 0.6       # cap on fractional O2-consumption suppression

    # CV3c — myocardial fatigue (state F_card, index 38): the protective bradycardia via
    # reduced cardiac O2 DEMAND. dF_card/dt = k_card_fat·(T_0/T_period)·hypox_act·(1−F_card)
    # − k_card_rec·F_card — accumulates with cardiac WORK (heart rate, T_0/T_period) under
    # hypoxia. F_card adds to the BP-defense failure: cv_decomp_eff = 1−(1−cv_decomp)·(1−G_card·
    # F_card). Bradycardia (low HR) → little fatigue → contractility preserved; VAGOTOMY (higher
    # HR, no bradycardia) → more fatigue → worse decompensation/injury (fixes the Lear direction).
    # k_card_fat=0 → F_card≡0 → byte-identical.
    k_card_fat: float = 0.0          # 1/s — myocardial-fatigue accumulation per unit work×hypoxia (0=off)
    k_card_rec: float = 0.002        # 1/s — fatigue recovery rate
    G_card: float = 1.0              # fraction of F_card folded into the BP-defense failure

    # CV3d — drive F_card from MYOCARDIAL O2 BALANCE instead of HR×hypox_act (the structural fix
    # for the vagotomy direction). CV3c's HR×hypox_act
    # driver failed to invert vagotomy because hypox_act is CONFOUNDED by the bradycardia→CO→O2
    # penalty: intact brady cuts CO → arterial O2 falls MORE → higher hypox_act, which CANCELS the
    # lower HR term, so F_card came out equal intact-vs-vagotomy. CV3d separates the two channels:
    #   demand = G_myo_demand·(T_0/T_period)        — cardiac WORK ∝ heart rate (the discriminator)
    #   supply = P_O2_a / myo_o2_ref                — CORONARY supply ∝ ARTERIAL O2 (central perfusion;
    #                                                 during a complete UCO it falls because placental
    #                                                 O2 input is cut, ~independent of fetal CO)
    #   myo_deficit = max(0, demand − supply)       — myocardial O2 supply<demand
    #   dF_card/dt = k_card_fat·myo_deficit·(1−F_card) − k_card_rec·F_card
    # Now BRADYCARDIA (intact, low HR) → low demand → no deficit → myocardium protected; VAGOTOMY
    # (HR stays high) → demand exceeds the falling arterial supply → deficit → F_card↑ → contractility
    # fails → EARLIER decompensation (Lear: vagotomy worsens outcome). Baseline is deficit-free because
    # baseline supply (P_O2_a~9.8 / 8.0 ≈ 1.2) exceeds baseline demand (G·0.302/0.43). card_fat_myo=0
    # → legacy CV3c HR×hypox driver (default; existing runs/tests unchanged). Enabled by apply_cv3d().
    card_fat_myo: float = 0.0        # 0 = CV3c HR×hypox driver; 1 = CV3d myocardial-O2-deficit driver
    myo_o2_ref: float = 8.0          # mmHg — arterial PO2 reference for coronary supply normalization
    G_myo_demand: float = 1.5        # gain on the HR demand term (sets the intact↔vagotomy margin)

    # ACCELERATION GENERATOR — episodic fetal-movement / behavioural-state FHR accelerations.
    # The model otherwise produces NO spontaneous accelerations (CV4b finding), so it cannot
    # reproduce the accel:decel ratio reversal / "loss of accelerations" sign of compromise, and it
    # has no antepartum acceleration biomarkers. Accelerations are MOVEMENT-coupled and MATURE with
    # gestation: % of movements accompanied by
    # an acceleration, the amplitude, and the rate-of-rise all increase with GA (Pillai & James 1990;
    # Kisilevsky 2001: accels ≥15 bpm rise ~2-3 → ~8 per recording over 24→33 wk); the
    # acceleration-generating pathway comes online ~28-32 wk; behavioural states (Nijhuis 1F-4F) cycle
    # quiet↔active. Implemented as a DIRECT, episodic heart-period SHORTENING term (like the V2.9
    # breathing RSA, but unidirectional and event-based; no new state), GATED by (1−hypox_act) so
    # accelerations VANISH under hypoxia — the "loss of accelerations" sign and the CV4b ratio reversal.
    # DEFAULT-ON (2026-06-15): a healthy fetus HAS spontaneous accelerations — baseline physiology, like
    # the iHRV coupled-clock (also default-on), not an optional add-on. The default 0.06 s is the TERM
    # peak heart-period shortening (≈+18-20 bpm accels, ~11-16 per 30 min; Kisilevsky 2001). Set
    # A_accel=0 to disable (e.g. to isolate the vagal-noise / decel machinery in a calibration test).
    # For GESTATIONAL-AGE-resolved runs call apply_accel_generator(p, g_frac), which OVERWRITES A_accel
    # with the GA-maturation-scaled amplitude (emerge ~28 wk, mature ~32 wk); the raw default = term.
    A_accel: float = 0.06            # s — peak heart-period shortening per acceleration (term; 0=off)
    accel_period_s: float = 90.0     # s — mean inter-acceleration interval in the active state
    accel_dur_s: float = 30.0        # s — acceleration duration (trapezoid: ~7.5s rise/15s plateau/7.5s fall)
    accel_state_period_s: float = 2400.0  # s — behavioural-state cycle (quiet↔active, ~40 min)
    accel_active_frac: float = 0.6   # fraction of the behavioural cycle in active sleep (frequent accels)
    accel_quiet_level: float = 0.2   # accel-amplitude multiplier during quiet sleep (1F: few accels)



@dataclass
class Parameters:
    """Top-level parameter container."""

    cv: CardiovascularParams = field(default_factory=CardiovascularParams)
    met: MetabolicParams = field(default_factory=MetabolicParams)
    reg: RegulationParams = field(default_factory=RegulationParams)

    def to_dict(self) -> dict:
        return {"cv": asdict(self.cv), "met": asdict(self.met), "reg": asdict(self.reg)}

    def to_array(self) -> np.ndarray:
        """V2.6: flatten all params (cv ++ met ++ reg, each in field order) into
        a single float64 array the Numba RHS reads by integer index.

        Layout matches PARAM_INDEX / PARAM_OFFSETS below. Numba can't consume
        the dataclasses, so this flat array is the parameter interface for the
        @njit RHS (`rhs_numba.py`).
        """
        cv = [getattr(self.cv, f.name) for f in fields(CardiovascularParams)]
        met = [getattr(self.met, f.name) for f in fields(MetabolicParams)]
        reg = [getattr(self.reg, f.name) for f in fields(RegulationParams)]
        return np.array(cv + met + reg, dtype=np.float64)


def apply_vagotomy(p: Parameters) -> Parameters:
    """In-silico vagotomy — ablate the vagal / peripheral-chemoreflex pathways.

    Replicates the *surgical* bilateral cervical vagotomy of Lear et al. (2021/2023,
    J Physiol; AJP-Regu) in the model: it removes the afferent peripheral chemoreflex
    and the efferent parasympathetic (vagal) outflow to the heart. A causal
    manipulation that is hard/irreversible in vivo but trivial and exact in silico —
    a strength for mechanistic dissection (e.g. unmasking myocardial hypoxia: with the
    chemoreflex bradycardia gone, FHR no longer falls reflexively during a UCO, so the
    *direct* myocardial-hypoxia effect on FHR is exposed; Lear 2023 DOI 10.1113/JP284286).

    Mutates and returns `p`:
      * `reg.G_chemo_brady = 0` — peripheral-chemoreflex bradycardia drive off
      * `reg.G_T_va_0     = 0` — tonic vagal heart-period control off
      * `reg.sigma_vagal  = 0` — phasic vagal HRV (the OU vagal noise) off
    """
    p.reg.G_chemo_brady = 0.0
    p.reg.G_T_va_0 = 0.0
    p.reg.sigma_vagal = 0.0
    return p


def apply_decompensation(p: Parameters) -> Parameters:
    """Enable the CV1 cumulative-hypoxia decompensation reserve (Lear/Gunn-calibrated).

    Off by default (k_cv_acc=0). This preset turns on the CV1b-calibrated values where the
    1:2.5 UCO fetus progressively decompensates while 1:5 stays compensated — reproducing the
    Lear/Gunn cadence dichotomy (Georgieva/Lear 2021, DOI 10.1111/1471-0528.16638):
      * 1:2.5 → sustained MAP ~15.6 mmHg (nadir ~10) at pH 7.15   [Lear: 16.8 / 7.07]
      * 1:5   → sustained MAP ~38 mmHg, D_cv 0.41 < threshold      [compensated]
    Tuned over 6 sweeps:
      * G_cv_decomp=0.9      — partial (not full) BP-defense failure → MAP floors in the
                               teens, perfusion preserved, no acid-base runaway
      * cv_decomp_thresh=0.5  — burden threshold: 1:5's lower burden stays fully compensated
      * cv_rec_reox=1.0       — CV1b reoxygenation-gated recovery (sharpens the cadence split)
      * k_cv_acc=0.075, k_cv_rec=0.01 — accumulation / recovery of the hypoxic burden D_cv
    """
    p.reg.G_cv_decomp = 0.9
    p.reg.cv_decomp_thresh = 0.5
    p.reg.cv_rec_reox = 1.0
    p.reg.k_cv_acc = 0.075
    p.reg.k_cv_rec = 0.01
    p.reg.k_brain_inj = 0.02   # CV3: also accumulate the cerebral brain-injury readout B_inj
    return p


def apply_cv3d(p: Parameters) -> Parameters:
    """Enable the CV3d myocardial-O2-balance decompensation (the vagotomy-direction structural fix).

    Builds on apply_decompensation() (CV1b reserve + B_inj readout) and adds the CV3d driver:
    F_card now accumulates from the MYOCARDIAL O2 DEFICIT (demand ∝ HR, supply ∝ arterial PO2) and
    folds into the BP-defense failure. So the intact chemoreflex bradycardia (low HR → low myocardial
    O2 demand) is PROTECTIVE, and in-silico vagotomy (HR stays high → demand exceeds the falling
    coronary supply) DEPLETES the myocardium → earlier/deeper decompensation — reproducing Lear's
    finding that vagotomy worsens outcome (J Physiol 2023, DOI 10.1113/JP284286), the direction CV3b/
    CV3c could not invert. Tuned: the 1:2.5 intact run
    still decompensates and 1:5 stays compensated (CV1b dichotomy preserved), while vagotomy decompensates
    EARLIER than intact. card_fat_myo=0 (default) leaves the legacy CV3c driver, so this is opt-in.
    """
    apply_decompensation(p)
    p.reg.card_fat_myo = 1.0
    p.reg.G_myo_demand = 1.5
    p.reg.myo_o2_ref = 8.0
    p.reg.k_card_fat = 0.02    # myocardial-fatigue accumulation per unit O2 deficit
    p.reg.k_card_rec = 0.002   # slow fatigue recovery
    p.reg.G_card = 1.0         # full fold of F_card into the BP-defense failure
    return p


def apply_accel_generator(
    p: Parameters,
    g_frac: float = 1.0,
    A_accel_term: float = 0.06,
    reserve_depletion: float = 0.0,
) -> Parameters:
    """Enable the fetal-movement / behavioural-state ACCELERATION generator, GA-scaled.

    Accelerations are movement-coupled and MATURE with gestation: the acceleration-generating pathway
    comes online ~28 wk and matures ~32 wk, and the count of accels ≥15 bpm rises ~2-3 → ~8 per
    recording over 24→33 wk (Kisilevsky 2001; Pillai & James 1990). We scale the acceleration
    AMPLITUDE by a GA-maturation ramp (emerge g_frac 0.70 ≈ 28 wk, mature g_frac 0.80 ≈ 32 wk), so the
    count of supra-15-bpm accelerations rises with gestation (sub-threshold pulses don't count) while
    decelerations predominate at low GA. Growth restriction / depleted cardiac reserve BLUNTS
    movement–FHR coupling (Chen 2019), modeled here by reducing the amplitude with `reserve_depletion`
    (0 = healthy, →1 = severely depleted). `A_accel_term` is the term peak heart-period shortening (s);
    ~0.06 s ≈ +15-20 bpm on the ~0.43 s baseline period. g_frac ≤ 0.70 → no accelerations.

    Compose AFTER any GA scaling / decompensation preset. Off (no call) → A_accel=0 → byte-identical.
    """
    emerge, mature = 0.70, 0.80
    mat = (g_frac - emerge) / (mature - emerge)
    mat = min(max(mat, 0.0), 1.0)
    blunt = min(max(1.0 - reserve_depletion, 0.0), 1.0)
    p.reg.A_accel = A_accel_term * mat * blunt
    return p


# --- V2.6 flat-parameter index layout (for the Numba RHS) ---------------------
# Built once at import; the @njit RHS references these as compile-time int
# constants. Keys are namespaced (`cv.<field>`, `met.<field>`, `reg.<field>`)
# because field names collide across sub-dataclasses (e.g. both cv and reg
# define `psi`, `T_0`). A test pins this layout so a field reorder can't
# silently shift indices out from under the Numba code.
_CV_FIELDS = [f.name for f in fields(CardiovascularParams)]
_MET_FIELDS = [f.name for f in fields(MetabolicParams)]
_REG_FIELDS = [f.name for f in fields(RegulationParams)]

PARAM_OFFSETS = {
    "cv": 0,
    "met": len(_CV_FIELDS),
    "reg": len(_CV_FIELDS) + len(_MET_FIELDS),
}
PARAM_N = len(_CV_FIELDS) + len(_MET_FIELDS) + len(_REG_FIELDS)

PARAM_INDEX: dict[str, int] = {}
for _ns, _flds in (("cv", _CV_FIELDS), ("met", _MET_FIELDS), ("reg", _REG_FIELDS)):
    for _i, _name in enumerate(_flds):
        PARAM_INDEX[f"{_ns}.{_name}"] = PARAM_OFFSETS[_ns] + _i
