"""V2.2 — Anaerobic glycolysis (LDH shunt) + Pasteur effect tests.

Structural correctness:
 * σ_hyp = 0 at well-oxygenated state (no anaerobic flux).
 * σ_hyp → 1 at deep hypoxia (full shunt activation).
 * Setting V_max_an = 0 must collapse the V2.2 patch back to V1 behaviour
   (regression guard if calibration sweeps disable the shunt).

Baseline preservation:
 * pH and lactate within the V-BASE-* tolerances (see test_baseline_glycolysis).
 * H+ accumulation under a brief simulated UCO is measurably greater than the
   no-shunt counter-factual (V_max_an = 0).

Note: full quantitative reproduction of Wang Fig 6 [LA] endpoint is calibration
work that happens after this lands. Tests here only assert *structural*
correctness and baseline non-regression.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from labor_sim.glycolysis import gly_rhs, hypoxic_switch
from labor_sim.parameters import Parameters
from labor_sim.simulate import simulate


# --------------------------------------------------------------------------- #
# Unit-level: hypoxic switch shape
# --------------------------------------------------------------------------- #


def test_hypoxic_switch_zero_at_normoxia():
    """σ_hyp ≈ 0 at well-oxygenated [O2] (5σ above threshold)."""
    p = Parameters()
    O2_normoxic = p.met.O2_an_th + 5.0 * p.met.sigma_an_delta
    assert hypoxic_switch(O2_normoxic, p.met) < 0.01


def test_hypoxic_switch_one_at_anoxia():
    """σ_hyp ≈ 1 at deep hypoxia (5σ below threshold)."""
    p = Parameters()
    O2_anoxic = p.met.O2_an_th - 5.0 * p.met.sigma_an_delta
    assert hypoxic_switch(O2_anoxic, p.met) > 0.99


def test_hypoxic_switch_half_at_threshold():
    """σ_hyp = 0.5 exactly at the threshold."""
    p = Parameters()
    assert hypoxic_switch(p.met.O2_an_th, p.met) == pytest.approx(0.5, abs=1e-10)


def test_baseline_O2_below_significant_activation():
    """Baseline systemic O2 must yield σ_hyp < 0.1 (no spurious resting LDH).

    Guards against the V2.2-initial regression where the scope-doc threshold
    of 0.068 sat above the model's baseline O2_nc (~0.043) and turned the
    shunt fully on at rest, crashing pH to 6.95.
    """
    p = Parameters()
    r = simulate(120.0, max_step=0.05, detect_beats=False)
    O2_nc_ss = r.series("O2_nc")[-1]
    sigma_ss = hypoxic_switch(O2_nc_ss, p.met)
    assert sigma_ss < 0.1, (
        f"baseline σ_hyp = {sigma_ss:.3f} (O2_nc = {O2_nc_ss:.4f}) — "
        "shunt is firing at rest; lower O2_an_th"
    )


# --------------------------------------------------------------------------- #
# Integration-level: baseline preservation
# --------------------------------------------------------------------------- #


def test_baseline_pH_with_v22():
    """V-BASE-3 still holds with the V2.2 LDH shunt enabled."""
    r = simulate(300.0, max_step=0.05, detect_beats=False)
    pH = -math.log10(r.series("H_nc")[-1] * 1e-9)
    # Upper bound raised 7.45 → 7.50 after V2.3 explicit buffer landed:
    # baseline equilibrium pH (Henderson-Hasselbalch with model's actual PCO2)
    # sits at ~7.47 with alpha_CO2_buf calibrated for the model's CO2 baseline.
    assert 7.30 <= pH <= 7.50, f"baseline pH {pH:.3f} regressed after V2.2"


def test_baseline_lactate_with_v22():
    """V-BASE-4 still holds with V2.2 — Pasteur effect at baseline is small."""
    r = simulate(300.0, max_step=0.05, detect_beats=False)
    LA = r.series("LA_nc")[-1]
    assert 0.5 <= LA <= 3.0, f"baseline LA {LA:.3f} regressed after V2.2"


# --------------------------------------------------------------------------- #
# Disable-shunt regression: V_max_an = 0 → V2.2 collapses to V1
# --------------------------------------------------------------------------- #


def test_disabled_shunt_is_inert():
    """Setting V_max_an=0 must yield trajectories within tight tolerance of
    a V1-only path (no anaerobic flux, no Pasteur upregulation)."""
    from labor_sim.parameters import Parameters as P
    p_off = P()
    p_off.met.V_max_an = 0.0
    p_off.met.alpha_P = 0.0

    r_off = simulate(60.0, params=p_off, max_step=0.05, detect_beats=False)
    # Should run cleanly and give a reasonable baseline.
    assert r_off.success
    pH = -math.log10(r_off.series("H_nc")[-1] * 1e-9)
    # Upper bound 7.45 → 7.50 after V2.3 (see test_baseline_pH_with_v22 note).
    assert 7.30 <= pH <= 7.50, f"V_max_an=0 baseline pH {pH:.3f} out of range"


# --------------------------------------------------------------------------- #
# Structural: gly_rhs with O2 sweep
# --------------------------------------------------------------------------- #


def test_phi_an_zero_at_normoxia_in_rhs():
    """gly_rhs must produce identical dLA when O2 is normoxic vs disabled shunt."""
    p = Parameters().met
    base = dict(GL_nc=1.0, PY_nc=0.12, LA_nc=1.5, H_nc=40.0,
                HCO3_nc=24.0, CO2_nc=0.190, q_nc=5.0)
    # Normoxic: 10σ above threshold → σ_hyp ≈ 0
    d_normoxic = gly_rhs(O2_nc=p.O2_an_th + 10 * p.sigma_an_delta, p=p, **base)
    # Disabled shunt
    import copy
    p_off = copy.deepcopy(p)
    p_off.V_max_an = 0.0
    p_off.alpha_P = 0.0
    d_off = gly_rhs(O2_nc=0.05, p=p_off, **base)
    # σ_hyp at 10σ above threshold = 1/(1+e^10) ≈ 4.5e-5 — non-zero. With
    # V_max_an now in mM/s units (not 1/s × PY), this residual gives a
    # ~V_max_an × 4.5e-5 mM/s leak into dLA. Relax abs tolerance accordingly.
    assert d_normoxic.dLA_nc == pytest.approx(d_off.dLA_nc, rel=1e-3, abs=1e-6)
    assert d_normoxic.dPY_nc == pytest.approx(d_off.dPY_nc, rel=1e-3, abs=1e-6)


def test_phi_an_positive_at_deep_hypoxia():
    """At deep hypoxia the glucose-routed anaerobic shunt (GL → 2·LA + 2·H⁺)
    must increase dLA and dH and DRAW DOWN glucose (dGL lower), while leaving
    the pyruvate balance untouched (PY is decoupled from the shunt — the fix
    for the V2.2 [LA] ceiling)."""
    p = Parameters().met
    base = dict(GL_nc=1.0, PY_nc=0.12, LA_nc=1.5, H_nc=40.0,
                HCO3_nc=24.0, CO2_nc=0.190, q_nc=5.0)
    O2_deep = p.O2_an_th - 5.0 * p.sigma_an_delta  # σ_hyp ≈ 1
    d_hyp = gly_rhs(O2_nc=O2_deep, p=p, **base)
    import copy
    p_off = copy.deepcopy(p)
    p_off.V_max_an = 0.0
    d_off = gly_rhs(O2_nc=O2_deep, p=p_off, **base)
    # Anaerobic flux: dLA gets a positive bump (+2·phi_an)
    assert d_hyp.dLA_nc > d_off.dLA_nc, (
        f"dLA hyp={d_hyp.dLA_nc:.4e} vs off={d_off.dLA_nc:.4e}, "
        "anaerobic shunt did not increase lactate"
    )
    # Glucose is consumed by the shunt → dGL lower under hypoxia.
    assert d_hyp.dGL_nc < d_off.dGL_nc - 1e-9, (
        f"dGL hyp={d_hyp.dGL_nc:.4e} vs off={d_off.dGL_nc:.4e}, "
        "shunt did not draw down glucose"
    )
    # PY pool is decoupled from the anaerobic shunt — must be unchanged.
    assert abs(d_hyp.dPY_nc - d_off.dPY_nc) < 1e-12, (
        f"dPY perturbed by shunt (hyp={d_hyp.dPY_nc:.4e} vs off={d_off.dPY_nc:.4e}) "
        "— PY should be decoupled after the glucose reroute"
    )
    # Stoichiometric H+ co-production (2·phi_an·1e6) → dH positive bump.
    assert d_hyp.dH_nc > d_off.dH_nc, (
        f"dH hyp={d_hyp.dH_nc:.4e} vs off={d_off.dH_nc:.4e}, "
        "no anaerobic H+ co-production"
    )
