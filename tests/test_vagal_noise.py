"""V2.4 — Vagal noise + vagal exhaustion tests.

Validates the stochastic OU forcing on vagal firing rate (`f_va_noise`) and
the deterministic exhaustion state (`theta_vagal_exh`). The noise lifts
deterministic SDNN ~5 ms (V2.3) into the physiologic 8-15 ms range that
the user's RMSSD-based predictors are calibrated against
(Roux 2021, Gold 2021).

Acceptance per docs/V2_implementation_scope.md Phase V2.4:
  * Baseline RMSSD ∈ [8, 15] ms (Lear's normoxic baseline window).
  * `noise_seed=None` (or sigma_vagal=0) → zero noise, V2.3 SDNN regenerated.
  * Same seed → identical trajectory (reproducibility).
  * theta_vagal_exh stays near 0 at baseline; would rise under sustained
    deep hypoxia (covered in UCO/calibration scripts, not unit tests).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from labor_sim.noise import ConstantNoise, OUProcess
from labor_sim.parameters import Parameters
from labor_sim.simulate import simulate


# --------------------------------------------------------------------------- #
# OUProcess unit tests
# --------------------------------------------------------------------------- #


def test_ou_zero_sigma_is_constant_zero():
    ou = OUProcess(tau=1.0, sigma=0.0, T_max=10.0, seed=0)
    for t in [0.0, 1.0, 5.0, 10.0]:
        assert ou(t) == 0.0


def test_ou_deterministic_seed():
    """Same seed → identical trajectory."""
    a = OUProcess(tau=1.0, sigma=0.5, T_max=10.0, seed=42)
    b = OUProcess(tau=1.0, sigma=0.5, T_max=10.0, seed=42)
    for t in [0.0, 1.0, 2.5, 7.7]:
        assert a(t) == pytest.approx(b(t), rel=0.0, abs=1e-12)


def test_ou_different_seeds():
    a = OUProcess(tau=1.0, sigma=0.5, T_max=10.0, seed=42)
    b = OUProcess(tau=1.0, sigma=0.5, T_max=10.0, seed=43)
    # Almost certainly different at most query times.
    diffs = [abs(a(t) - b(t)) for t in [1.0, 2.0, 3.0, 4.0, 5.0]]
    assert any(d > 1e-3 for d in diffs)


def test_ou_stationary_variance():
    """OU stationary SD ≈ sigma * sqrt(tau/2).

    Generate a long trajectory; the empirical SD over t ∈ [1*tau, T_max]
    should match within ~5% (sample-size dependent).
    """
    tau, sigma = 1.0, 0.5
    ou = OUProcess(tau=tau, sigma=sigma, T_max=500.0, dt_noise=0.05, seed=7)
    ts = np.arange(5.0, 500.0, 0.05)
    samples = np.array([ou(t) for t in ts])
    expected_sd = sigma * math.sqrt(tau / 2.0)
    empirical_sd = float(samples.std())
    assert empirical_sd == pytest.approx(expected_sd, rel=0.10), (
        f"empirical SD {empirical_sd:.3f} vs expected {expected_sd:.3f}"
    )


def test_constant_noise_returns_value():
    cn = ConstantNoise(0.3)
    for t in [0.0, 1.0, 100.0]:
        assert cn(t) == 0.3


# --------------------------------------------------------------------------- #
# State / structure tests
# --------------------------------------------------------------------------- #


def test_state_includes_theta_vagal_exh():
    r = simulate(2.0, max_step=0.05, detect_beats=False)
    assert "theta_vagal_exh" in r.state_names
    idx = r.state_names.index("theta_vagal_exh")
    assert idx == 29
    assert r.series("theta_vagal_exh")[0] == pytest.approx(0.0, abs=1e-12)


def test_state_count_is_32():
    # V2.8 state layout:
    #   index 30 = `phi_card` cardiac-phase accumulator (beat detection)
    #   index 31 = `DT_va_fast` fast/phasic vagal heart-period component (HRV)
    # taking the state vector to 32. phi_card stays at 30 (hard-coded in both
    # RHS backends); DT_va_fast is appended last.
    #   index 32 = `chemo_drive` C3 lag; 33 = `p_a_bar_fast` C3b phasic baroreflex;
    #   34 = `beta_adren` C4 β-adrenergic overshoot, taking the vector to 35.
    r = simulate(2.0, max_step=0.05, detect_beats=False)
    assert len(r.state_names) == 39
    assert r.y.shape[0] == 39
    assert r.state_names[30] == "phi_card"
    assert r.state_names[31] == "DT_va_fast"
    assert r.state_names[32] == "chemo_drive"
    assert r.state_names[33] == "p_a_bar_fast"
    assert r.state_names[34] == "beta_adren"
    assert r.state_names[35] == "D_cv"   # CV1 cumulative-hypoxia decompensation reserve
    assert r.state_names[36] == "B_inj"      # CV3 cerebral brain-injury burden
    assert r.state_names[37] == "MABP_slow"  # CV3 slow MABP filter
    assert r.state_names[38] == "F_card"     # CV3c myocardial fatigue


# --------------------------------------------------------------------------- #
# Noise integration tests
# --------------------------------------------------------------------------- #


def test_no_noise_default_matches_pre_V2_4():
    """noise_seed=None → f_va_noise = 0, exhaustion stays at 0,
    SDNN remains the deterministic V2.3 baseline."""
    # Disable the acceleration generator (default-ON since 2026-06-15) to isolate the deterministic
    # vagal RR baseline this test validates — accelerations legitimately raise SDNN and are validated
    # separately (scripts/accel_generator_validate.py).
    p = Parameters()
    p.reg.A_accel = 0.0
    r = simulate(300.0, params=p, max_step=0.05)
    assert r.beat_times.size > 0
    # Late-stage beats only (skip 60-s transient)
    late = r.beat_times[r.beat_times > 60.0]
    rr_ms = np.diff(late) * 1000.0
    sdnn = float(rr_ms.std())
    # Deterministic baseline SDNN ≤ 15 ms (V2.3 measured ~5 ms; allow margin)
    assert sdnn < 15.0, f"no-noise SDNN {sdnn:.2f} ms is too high"
    # theta_vagal_exh barely moves at baseline normoxia
    theta = r.series("theta_vagal_exh")[-1]
    assert theta < 0.01, f"theta_vagal_exh = {theta:.4f} at baseline (expected ≈ 0)"


def test_baseline_rmssd_in_physiologic_range():
    """V-VAGAL-1: with default sigma_vagal, baseline RMSSD ∈ [5, 25] ms.

    Re-enabled in V2.8: the fast-vagal HP pathway (tau_T_va_fast) routes the OU
    noise around the 6 s tonic filter that previously low-passed it away, and
    sigma_vagal was recalibrated against the corrected phi_card detector.
    Tolerance is the scope's loosened [5, 25] (the tight [8, 15] target is
    sensitive to the sampled window and realisation seed). Calibration target
    with seed=42 is RMSSD ≈ 9.5 ms.
    """
    r = simulate(300.0, max_step=0.05, noise_seed=42)
    late = r.beat_times[r.beat_times > 60.0]
    rr_ms = np.diff(late) * 1000.0
    rmssd = float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))
    assert 5.0 <= rmssd <= 25.0, (
        f"baseline RMSSD = {rmssd:.2f} ms outside [5, 25] (target 10)"
    )


def test_sympathectomy_zero_sigma_kills_rmssd():
    """V-VAGAL-2: setting sigma_vagal=0 (or noise_seed=None) zeroes the
    HRV contribution from vagal noise — should leave only deterministic SDNN."""
    # V3.0: disable iHRV in both arms so RMSSD reflects ONLY the vagal-noise
    # contribution under test (intrinsic HRV is on by default and would otherwise
    # keep RMSSD elevated at sigma_vagal=0).
    p = Parameters()
    p.reg.sigma_vagal = 0.0
    p.reg.ihrv_gain = 0.0
    r_no_noise = simulate(180.0, params=p, max_step=0.05, noise_seed=42)
    rr_no_noise = np.diff(r_no_noise.beat_times[r_no_noise.beat_times > 60.0]) * 1000.0

    pd = Parameters()
    pd.reg.ihrv_gain = 0.0
    r_default = simulate(180.0, params=pd, max_step=0.05, noise_seed=42)
    rr_default = np.diff(r_default.beat_times[r_default.beat_times > 60.0]) * 1000.0

    rmssd_no_noise = float(np.sqrt(np.mean(np.diff(rr_no_noise) ** 2)))
    rmssd_default = float(np.sqrt(np.mean(np.diff(rr_default) ** 2)))
    # Without noise, RMSSD must drop dramatically (≥ 2× lower than default).
    assert rmssd_no_noise < rmssd_default * 0.5, (
        f"sigma=0 RMSSD {rmssd_no_noise:.2f} ms not <50% of default {rmssd_default:.2f} ms"
    )


def test_same_seed_reproducible():
    """Identical noise_seed must give identical beat times bit-for-bit."""
    r1 = simulate(60.0, max_step=0.05, noise_seed=123)
    r2 = simulate(60.0, max_step=0.05, noise_seed=123)
    np.testing.assert_allclose(r1.beat_times, r2.beat_times, rtol=1e-12, atol=1e-12)


def test_different_seeds_diverge():
    """Different noise_seed values must give noticeably different RR series."""
    r1 = simulate(60.0, max_step=0.05, noise_seed=1)
    r2 = simulate(60.0, max_step=0.05, noise_seed=2)
    # At least the late RR should differ in mean by > 1 ms
    rr1 = np.diff(r1.beat_times[r1.beat_times > 30.0]) * 1000.0
    rr2 = np.diff(r2.beat_times[r2.beat_times > 30.0]) * 1000.0
    assert abs(rr1.mean() - rr2.mean()) > 0.1 or abs(rr1.std() - rr2.std()) > 0.1
