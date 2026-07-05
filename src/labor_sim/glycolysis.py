"""Glycolysis & pH subsystem — Wang et al. 2015 Eqs 27–31.

Implements simplified glucose → pyruvate → lactate kinetics with H⁺ dynamics
in the fetal systemic compartment. Cerebral and umbilical [GL], [PY], [LA]
are held constant per Wang §below Eq 29 ("Constant concentrations for GL,
PY, LA are imposed in cerebral and umbilical cord compartments").

The kinetic constants K_1..K_10 are explicitly described in the paper as
*tuned effective lumped constants*; their absolute units are interpreted
to make each equation dimensionally consistent in (µmol/s) for substrate
balances and (nmol/s) for the H⁺ balance:

  d(V[GL])/dt        in µmol/s,  [GL] in mM, V in ml → q[GL] in µmol/s
  d(V[H+])/dt        in nmol/s,  [H+] in nM, V in ml → q[H+] in nmol/s

Baseline values may not perfectly match Table 4 because
Wang re-tuned K_7, k_CO2 etc. specifically for Fig 7. Tolerances reflect this.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .parameters import MetabolicParams


# Tissue volume of the fetal systemic compartment (= V_NC from metabolic.py).
# We re-import here to avoid a circular import.
from .metabolic import V_NC, pco2_from_co2


def hypoxic_switch(O2_local: float, p: MetabolicParams) -> float:
    """V2.2: smooth sigmoidal hypoxic activation σ_hyp ∈ [0, 1].

    σ_hyp → 1 as [O2] drops well below O2_an_th (anaerobic regime active);
    σ_hyp → 0 when [O2] is well above threshold (purely aerobic). The width
    `sigma_an_delta` controls how sharp the transition is.
    """
    z = (O2_local - p.O2_an_th) / p.sigma_an_delta
    # Numerically stable equivalent of 1 / (1 + exp(z)).
    if z >= 0:
        e = math.exp(-z)
        return e / (1.0 + e)
    return 1.0 / (1.0 + math.exp(z))


@dataclass
class GlyDerivatives:
    dGL_nc: float
    dPY_nc: float
    dLA_nc: float
    dH_nc: float
    dHCO3_nc: float = 0.0   # V2.3 explicit buffer slice (0 in V2.2-and-earlier code paths)


def _buffer_rate_mM_per_s(
    H_nc_nM: float, HCO3_nc_mM: float, PCO2_mmHg: float, p: MetabolicParams
) -> float:
    """Mass-action rate of the buffer reaction CO2 + H2O ⇌ H+ + HCO3⁻.

    Returns d[HCO3]/dt contribution from the buffer in mM/s (positive when the
    forward reaction CO2 → H+ + HCO3⁻ is net active, i.e. when [CO2] exceeds
    the equilibrium dictated by Henderson-Hasselbalch).

    Stoichiometry: d[H+]/dt from the buffer equals d[HCO3]/dt (1:1) — when the
    forward reaction runs, both H+ and HCO3⁻ rise together; reverse consumes
    both. So the H+ sink in dH_nc (in nM/s) is the same buffer_rate × 1e6.

    Mass action (Wikipedia: bicarbonate buffer kinetics; Stewart approach):
        d[HCO3]/dt = k_buf × ([CO2] - [H][HCO3]/K_a)
    All concentrations in mol/L for dimensional consistency; we convert the
    incoming nM / mM / mmHg units inline.
    """
    Ka = p.K_a_eff                              # mol/L
    CO2_M = p.alpha_CO2_buf * 1e-3 * PCO2_mmHg  # mM/mmHg × mmHg → mM → × 1e-3 → M
    H_M = H_nc_nM * 1e-9                        # nM → M
    HCO3_M = HCO3_nc_mM * 1e-3                  # mM → M
    rate_M_per_s = p.k_buf * (CO2_M - H_M * HCO3_M / Ka)
    return rate_M_per_s * 1e3                   # M/s → mM/s


def gly_rhs(
    *,
    GL_nc: float,
    PY_nc: float,
    LA_nc: float,
    H_nc: float,
    HCO3_nc: float,
    CO2_nc: float,
    O2_nc: float,
    q_nc: float,
    p: MetabolicParams,
) -> GlyDerivatives:
    """Eqs 27–31 for the fetal systemic compartment.

    Cerebral / umbilical metabolite concentrations are not state — they are
    fixed at the arterial reference values (see Wang §below Eq 29).

    V2.2 additions (see `docs/V2_implementation_scope.md` Phase V2.2):
    ─ Anaerobic LDH shunt: when [O2] drops below `O2_an_th`, σ_hyp gates an
      additional PY→LA flux `φ_an = V_max_an · [PY] · σ_hyp`, with the
      stoichiometric H+ load delivered to the systemic compartment.
    ─ Pasteur upregulation: aerobic glycolysis K_3 (GL→PY) is boosted by
      `(1 + α_P · σ_hyp)` so pyruvate substrate keeps up with the surge.
    ─ Both effects shut off cleanly at normoxia (σ_hyp → 0).
    """

    V = V_NC

    # V2.2 — Hypoxic activation σ_hyp ∈ [0, 1] on local systemic [O2].
    sigma_hyp = hypoxic_switch(O2_nc, p)
    # Anaerobic glycolysis (Embden-Meyerhof), rerouted through GLUCOSE:
    #     1 glucose --hypoxia--> 2 lactate + 2 H⁺
    # `phi_an` is the anaerobic glucose-consumption rate (mM/s). Routing
    # through glucose (not the tiny pyruvate pool) is what fixes the V2.2
    # [LA] ceiling: the V2.2 shunt drained PY directly and, at any
    # calibration-relevant V_max_an, demanded pyruvate ~100× faster than
    # glycolysis could supply it — PY crashed negative and [LA] capped at
    # ~1.5 mM. Glucose is abundantly supplied (K_1), so the surge is
    # substrate-sustained. The Michaelis factor GL/(GL+Km) self-limits the
    # shunt as glucose depletes, keeping GL ≥ 0.
    gl_avail = GL_nc / (GL_nc + p.Km_gl_an)
    phi_an = p.V_max_an * sigma_hyp * gl_avail   # mM glucose / s

    # V3.1 — O2-gated, acidosis-suppressed oxidative lactate clearance
    # (Cori cycle / oxidation). Active only when oxygenated (1 - sigma_hyp) and
    # not acidemic (g_acid); clears lactate toward the arterial reference LA_a.
    # Gives the LA pool a genuine terminal sink so it reaches a stable baseline
    # steady state instead of creeping unbounded, while the acidosis gate keeps
    # clearance from disposing of lactate during genuine acidemia — so [LA]
    # accumulates COUPLED to the anaerobic-shunt H+ load. (mM/s)
    g_acid = 1.0 / (1.0 + (H_nc / p.H_la_clear_50) ** p.n_la_clear)
    phi_la_clear = p.k_la_clear * (1.0 - sigma_hyp) * g_acid * (LA_nc - p.LA_a)

    # Eq 27: V d[GL]/dt = q([GL]_a - [GL]) + K_1 - K_2[GL]; minus anaerobic draw.
    dGL = (q_nc * (p.GL_a - GL_nc) + p.K_1 - p.K_2 * GL_nc) / V - phi_an

    # Eq 28: V d[PY]/dt = q([PY]_a - [PY]) + K_3[GL] - K_4[PY] + K_5[LA].
    # Aerobic only — the anaerobic shunt no longer touches the PY pool.
    dPY = (
        q_nc * (p.PY_a - PY_nc)
        + p.K_3 * GL_nc
        - p.K_4 * PY_nc
        + p.K_5 * LA_nc
    ) / V

    # Eq 30: V d[LA]/dt = q([LA]_a - [LA]) + K_6[PY] - K_5[LA] + K_10[H+];
    # plus 2·phi_an from the anaerobic glucose→2-lactate shunt.
    # V2.3.h mct_factor scales the q_nc washout (lactate is intracellular /
    # MCT-rate-limited, not perfusion-equilibrated).
    dLA = (
        q_nc * p.mct_factor * (p.LA_a - LA_nc)
        + p.K_6 * PY_nc
        - p.K_5 * LA_nc
        + p.K_10 * (H_nc * 1e-9)  # H+ in nM → mol/L for unit consistency w/ K_10
    ) / V + 2.0 * phi_an - phi_la_clear

    # Eq 31: V d[H+]/dt = q([H+]_a - [H+]) + K_7[LA] + K_8[CO2] - K_9;
    # plus 2·phi_an·1e6 (2 H⁺ per anaerobic glucose, mM/s → nM/s), against the
    # explicit HCO3⁻ buffer. Buffer sink: net forward buffer (CO2 → H+ + HCO3⁻)
    # raises both H+ and HCO3⁻ together; reverse consumes both — so dH gains
    # the same buffer contribution as dHCO3, expressed in nM/s.
    PCO2_nc = pco2_from_co2(CO2_nc, p)
    buf_rate_mM_s = _buffer_rate_mM_per_s(H_nc, HCO3_nc, PCO2_nc, p)

    dH = (
        q_nc * (p.H_a - H_nc)
        + p.K_7 * LA_nc
        + p.K_8 * CO2_nc
        - p.K_9
    ) / V + 2.0 * phi_an * 1e6 + buf_rate_mM_s * 1e6

    # V2.3 — Explicit bicarbonate buffer ODE. HCO3⁻ has only the buffer
    # reaction as a dynamical source/sink in this simplified model (no
    # arteriovenous HCO3⁻ exchange in Wang's compartments). When phi_an
    # injects H+, the buffer runs in reverse (consumes both H+ and HCO3⁻),
    # so dHCO3 < 0 during acidemia.
    dHCO3 = buf_rate_mM_s

    return GlyDerivatives(dGL_nc=dGL, dPY_nc=dPY, dLA_nc=dLA, dH_nc=dH, dHCO3_nc=dHCO3)


def base_deficit(pH: float, P_CO2: float) -> float:
    """Wang Eq 55: BD = -(0.02786 * P_CO2 * 10^(pH-6.1) + 13.77*pH - 124.58)."""
    return -(0.02786 * P_CO2 * (10.0 ** (pH - 6.1)) + 13.77 * pH - 124.58)


def ph_from_h(H_plus_nM: float) -> float:
    """pH = -log10([H+] in mol/L). H_plus_nM is in nanomolar (1 nM = 1e-9 mol/L)."""
    import math

    return -math.log10(max(H_plus_nM, 1e-3) * 1e-9)


def ph_from_hco3_pco2(HCO3_mM: float, PCO2_mmHg: float, p: MetabolicParams) -> float:
    """V2.3 — Henderson-Hasselbalch pH from bicarbonate + PCO2.

        pH = pKa_eff + log10(HCO3 / (alpha_CO2 × PCO2))

    where pKa_eff = -log10(K_a_eff) = 6.1 by default. This is the *equilibrium*
    pH given current [HCO3⁻] and [CO2] — the buffer reaction keeps the H_nc
    state close to this value.
    """
    import math

    pKa_eff = -math.log10(p.K_a_eff)
    denom = max(p.alpha_CO2_buf * PCO2_mmHg, 1e-9)
    return pKa_eff + math.log10(max(HCO3_mM, 1e-6) / denom)


def bd_from_hco3(HCO3_mM: float, pH: float, HCO3_baseline: float = 24.0) -> float:
    """V2.3 — Base deficit directly from bicarbonate (Stewart approach).

        BD = HCO3_baseline - HCO3 - 0.4 × (pH - 7.4) × 40

    The second term is the Van Slyke correction for albumin/Hb buffering. At
    pH = 7.4 this reduces to (HCO3_baseline - HCO3) — the classic SBE form.
    """
    return (HCO3_baseline - HCO3_mM) - 0.4 * (pH - 7.4) * 40.0
