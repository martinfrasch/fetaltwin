"""V2.3 — Explicit HCO3⁻ buffer tests.

Validates the bicarbonate buffer slice (`HCO3_nc` state, mass-action chemistry,
Henderson-Hasselbalch pH derivation, Stewart-style base deficit). The buffer
replaces V1/V2.2's phenomenological M_pH term with real chemistry, removing
the `/V` damping that limited V2.2's [LA] dynamic range.

Acceptance per docs/V2_implementation_scope.md Phase V2.3:
  * Baseline 5-min: HCO3_nc within 24 ± 2 mM, pH stable.
  * Buffer reaches local equilibrium within seconds (relax. time ≈ 2 s for
    k_buf = 0.5 /s).
  * Henderson-Hasselbalch pH from (HCO3, PCO2) tracks the H_nc-state pH at
    baseline — confirms the two pH paths are mutually consistent.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from labor_sim.glycolysis import (
    _buffer_rate_mM_per_s,
    bd_from_hco3,
    ph_from_h,
    ph_from_hco3_pco2,
)
from labor_sim.metabolic import pco2_from_co2
from labor_sim.parameters import Parameters
from labor_sim.simulate import simulate


# --------------------------------------------------------------------------- #
# Unit-level: buffer rate and pH/BD helpers
# --------------------------------------------------------------------------- #


def test_state_includes_HCO3_nc():
    """HCO3_nc must be present at index 28 of the state vector."""
    r = simulate(2.0, max_step=0.05, detect_beats=False)
    assert "HCO3_nc" in r.state_names
    idx = r.state_names.index("HCO3_nc")
    assert idx == 28, f"HCO3_nc at index {idx}, expected 28 (BUF slice)"
    HCO3 = r.series("HCO3_nc")
    assert HCO3[0] == pytest.approx(24.0, abs=0.01)


def test_buffer_rate_zero_at_equilibrium():
    """At [H][HCO3] = Ka × [CO2], the buffer rate should be ≈ 0."""
    p = Parameters().met
    # Choose [H] and [HCO3] consistent with [CO2] = alpha × PCO2 / Ka
    PCO2 = 50.0
    CO2_M = p.alpha_CO2_buf * 1e-3 * PCO2     # mol/L
    # Pick HCO3 = 24 mM, solve for [H] giving equilibrium
    HCO3_M = 24.0 * 1e-3
    H_M_eq = p.K_a_eff * CO2_M / HCO3_M
    H_nM_eq = H_M_eq * 1e9
    rate = _buffer_rate_mM_per_s(H_nM_eq, 24.0, PCO2, p)
    assert abs(rate) < 1e-6, f"buffer rate {rate:.3e} non-zero at equilibrium"


def test_buffer_rate_forward_when_CO2_excess():
    """If [CO2] high vs current [H][HCO3], buffer runs forward (rate > 0)."""
    p = Parameters().met
    # Low [H], standard HCO3, normal PCO2 — [CO2] excess → forward
    rate = _buffer_rate_mM_per_s(H_nc_nM=10.0, HCO3_nc_mM=24.0, PCO2_mmHg=50.0, p=p)
    assert rate > 0


def test_buffer_rate_reverse_when_H_excess():
    """If [H] very high, buffer runs reverse (rate < 0, consumes H+ and HCO3)."""
    p = Parameters().met
    rate = _buffer_rate_mM_per_s(H_nc_nM=400.0, HCO3_nc_mM=24.0, PCO2_mmHg=50.0, p=p)
    assert rate < 0


def test_henderson_hasselbalch():
    """ph_from_hco3_pco2 must satisfy HH equation exactly."""
    p = Parameters().met
    pKa_eff = -math.log10(p.K_a_eff)
    HCO3, PCO2 = 24.0, 50.0
    pH = ph_from_hco3_pco2(HCO3, PCO2, p)
    expected = pKa_eff + math.log10(HCO3 / (p.alpha_CO2_buf * PCO2))
    assert pH == pytest.approx(expected, rel=1e-9)


def test_base_deficit_zero_at_normal():
    """BD ≈ 0 at HCO3 = 24, pH = 7.40 (baseline reference)."""
    assert bd_from_hco3(24.0, 7.40) == pytest.approx(0.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# Integration: baseline behavior with buffer
# --------------------------------------------------------------------------- #


def test_baseline_HCO3_stable():
    """HCO3 stays within 24 ± 2 mM over 5-min baseline."""
    r = simulate(300.0, max_step=0.05, detect_beats=False)
    HCO3 = r.series("HCO3_nc")
    assert 22.0 <= HCO3[-1] <= 26.0, (
        f"baseline HCO3 = {HCO3[-1]:.2f} mM out of [22, 26]"
    )


def test_baseline_pH_consistent_HH_vs_H_nc():
    """At baseline (buffer equilibrated), pH from H_nc and pH from HH must agree.

    The buffer reaction couples H_nc ↔ HCO3 ↔ PCO2 at sub-second timescales,
    so after a short pre-roll the two pH paths converge.
    """
    p = Parameters()
    r = simulate(60.0, max_step=0.05, detect_beats=False)
    H_nc = r.series("H_nc")[-1]
    HCO3 = r.series("HCO3_nc")[-1]
    PCO2 = pco2_from_co2(r.series("CO2_nc")[-1], p.met)
    pH_h = ph_from_h(H_nc)
    pH_hh = ph_from_hco3_pco2(HCO3, PCO2, p.met)
    assert pH_h == pytest.approx(pH_hh, abs=0.02), (
        f"pH_h={pH_h:.3f} vs pH_hh={pH_hh:.3f} — buffer paths diverged"
    )


def test_baseline_pH_in_range():
    """V-BASE-3 with V2.3 buffer: pH stays in [7.30, 7.50] over 5-min."""
    r = simulate(300.0, max_step=0.05, detect_beats=False)
    H_nc = r.series("H_nc")[-1]
    pH = ph_from_h(H_nc)
    assert 7.30 <= pH <= 7.50, f"baseline pH {pH:.3f} out of [7.30, 7.50]"


def test_baseline_lactate_unchanged_by_buffer():
    """V2.3 buffer must not perturb baseline LA — LA in [0.5, 2.5] mM."""
    r = simulate(300.0, max_step=0.05, detect_beats=False)
    LA = r.series("LA_nc")[-1]
    assert 0.5 <= LA <= 2.5, f"baseline LA {LA:.3f} regressed after V2.3"


def test_baseline_BD_near_zero():
    """V2.3 BD via Stewart formula stays near 0 at baseline."""
    p = Parameters()
    r = simulate(300.0, max_step=0.05, detect_beats=False)
    HCO3 = r.series("HCO3_nc")[-1]
    PCO2 = pco2_from_co2(r.series("CO2_nc")[-1], p.met)
    pH = ph_from_hco3_pco2(HCO3, PCO2, p.met)
    BD = bd_from_hco3(HCO3, pH)
    assert -5.0 <= BD <= 5.0, f"baseline BD {BD:.2f} out of [-5, 5]"
