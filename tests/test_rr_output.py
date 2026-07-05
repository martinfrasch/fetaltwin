"""V2.1 — Beat-time / RR series detector tests.

Validates that ``SimResult.beat_times`` captures one event per fetal cardiac
cycle and that RR / pulsatile MABP outputs are well-formed across both the
single-shot ``simulate()`` and ``simulate_chunked()`` drivers.

We do NOT pin the mean RR to Wang's published 148 bpm because the V1 baseline
sits at ~118 bpm. The detector is validated against the model's
*actual* steady-state period instead — recovered from the regulation state's
T_period at the final time step.
"""

from __future__ import annotations

import numpy as np
import pytest

from labor_sim.parameters import Parameters
from labor_sim.scenarios import load_scenario
from labor_sim.simulate import simulate, simulate_chunked


def _expected_T_period(r) -> float:
    """Reconstruct the model's instantaneous heart period from regulation state."""
    p = Parameters()
    DT_va = r.series("DT_va")[-1]
    DT_s = r.series("DT_s")[-1]
    T = p.reg.T_0 + DT_s + DT_va
    return float(np.clip(T, 0.24, 1.5))


def test_beat_times_returned():
    r = simulate(60.0, max_step=0.05)
    assert r.success
    assert r.beat_times.size > 0, "no beats detected"
    assert r.beat_times[0] >= 0.0
    assert r.beat_times[-1] <= 60.0
    assert np.all(np.diff(r.beat_times) > 0), "beat times not monotonic"


def test_rr_series_positive_and_finite():
    r = simulate(60.0, max_step=0.05)
    rr = r.rr_ms
    assert rr.size == r.beat_times.size - 1
    assert np.all(np.isfinite(rr))
    assert np.all(rr > 0)


def test_steady_state_RR_matches_T_period():
    """Late-stage mean RR must match the model's commanded T_period within 5 %.

    Catches detector bugs that drop or duplicate beats once the regulation
    transient has settled (~60-100 s).
    """
    r = simulate(300.0, max_step=0.05)
    assert r.success
    T_period_ss = _expected_T_period(r)
    late_mask = r.beat_times > 100.0
    late_beats = r.beat_times[late_mask]
    assert late_beats.size > 50, "not enough steady-state beats"
    rr_late_ms = np.diff(late_beats) * 1000.0
    expected_rr_ms = T_period_ss * 1000.0
    err = abs(rr_late_ms.mean() - expected_rr_ms) / expected_rr_ms
    assert err < 0.05, (
        f"steady-state mean RR {rr_late_ms.mean():.1f} ms differs from "
        f"T_period {expected_rr_ms:.1f} ms by {err*100:.1f}% (>5%)"
    )


def test_rr_deterministic_sdnn_small():
    """Deterministic ODE → SDNN should be small (< 15 ms).

    Sanity check that the detector isn't introducing jitter. V2.4 vagal noise
    will lift this into the physiologic 8-15 ms RMSSD range.
    """
    # Isolate the deterministic vagal RR baseline: disable the acceleration generator (default-ON
    # since 2026-06-15) — accelerations legitimately raise SDNN and are validated separately
    # (scripts/accel_generator_validate.py). This test checks the detector adds no spurious jitter.
    p = Parameters()
    p.reg.A_accel = 0.0
    r = simulate(300.0, params=p, max_step=0.05)
    late_beats = r.beat_times[r.beat_times > 100.0]
    rr_late_ms = np.diff(late_beats) * 1000.0
    assert rr_late_ms.std() < 15.0, f"deterministic SDNN {rr_late_ms.std():.2f} ms unexpectedly large"


def test_pulsatile_output():
    r = simulate(2.0, max_step=0.01, pulsatile_sample_period_s=0.01)
    assert r.pulsatile_t.size > 0
    assert r.pulsatile_p_a.size == r.pulsatile_t.size
    # ~200 samples expected at 100 Hz over 2 s
    assert 195 <= r.pulsatile_t.size <= 205
    # Should see actual pulsatility (>5 mmHg pulse pressure)
    assert r.pulsatile_p_a.max() - r.pulsatile_p_a.min() > 5.0


def test_chunked_matches_single_shot_beat_count():
    """Chunked driver must produce the same number of beats as single-shot."""
    from labor_sim.occluder import Occluder
    from labor_sim.scenarios import Scenario

    scn = Scenario(
        name="rr_test_short",
        duration_s=60.0,
        params=Parameters(),
        occluder=Occluder(),
    )
    single = simulate(scenario=scn, max_step=0.05)
    chunks = list(
        simulate_chunked(
            scn, chunk_s=20.0, sample_period_s=5.0, max_step=0.05
        )
    )
    _, chunked_final = chunks[-1]
    # Allow ±1 beat slop at chunk seams (event detection at boundary is ambiguous).
    n_single, n_chunked = len(single.beat_times), len(chunked_final.beat_times)
    assert abs(n_single - n_chunked) <= 1, (
        f"single={n_single} beats vs chunked={n_chunked} beats"
    )


def test_detect_beats_off():
    """When detect_beats=False, beat_times is empty."""
    r = simulate(10.0, max_step=0.05, detect_beats=False)
    assert r.beat_times.size == 0
    assert r.rr_ms.size == 0


def test_rr_physiological_under_vagal_modulation():
    """Regression for the (t mod T_f) beat-detector bug (2026-05-28).

    The previous detector reconstructed the heart period T_f from the
    regulation state on every call and returned ``(t mod T_f) - T_f/2``. With a
    *time-varying* T_f (vagal noise / UCO modulation), the implicit
    ``floor(t/T_f)`` term — hundreds of cycles deep into a run — turned tiny
    T_f changes into large sawtooth jumps, registering many spurious sub-cycle
    "beats". The fraction of physiological RR collapsed toward zero as the run
    progressed and corrupted HRV scoring on long UCO runs.

    With ``phi_card`` integrated as a state (dφ/dt = 1/T_period), beats fire on
    φ crossing integers and RR stays physiological regardless of T_f variation.
    Vagal noise (noise_seed) is what made the old detector fail, so this test
    runs *with* it — the discriminating condition.
    """
    r = simulate(240.0, max_step=0.05, noise_seed=7)  # vagal noise active
    assert r.success
    rr = r.rr_ms
    assert rr.size > 100, "too few beats detected"
    # Fetal RR sits ~[300, 600] ms; allow a wide physiological band. Under the
    # old bug, the run was dominated by sub-10 ms spurious intervals.
    frac_physio = float(np.mean((rr > 200.0) & (rr < 1200.0)))
    assert frac_physio > 0.95, (
        f"only {frac_physio:.0%} of {rr.size} RR in [200,1200] ms — spurious "
        f"sub-cycle beats (median RR {np.median(rr):.1f} ms)"
    )
    # No ~10× beat-count inflation: ~118 bpm baseline → ~470 beats over 240 s.
    assert rr.size < 900, f"{rr.size} beats over 240 s implies spurious detections"
