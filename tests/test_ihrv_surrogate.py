"""Intrinsic-HRV surrogate integration tests.

The surrogate (a distilled stochastic sinoatrial-pacemaker model) modulates the
regulated period T_eff per BEAT by a pre-generated AR(2) deviation indexed by
floor(phi_card):
  T_final = T_eff·(1 + ihrv_gain·dev_k)
OFF by default (ihrv_gain=0) → behaviour unchanged. Both RHS backends apply it.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from labor_sim.parameters import Parameters
from labor_sim.noise import generate_ihrv_dev
from labor_sim.simulate import simulate

_HAS_NUMBA = importlib.util.find_spec("numba") is not None


def test_ihrv_on_by_default_v3():
    """V3.0: the intrinsic-HRV surrogate is ON by default (ihrv_gain=1) and can be
    disabled with gain=0 (legacy V2.9 deterministic timing)."""
    assert Parameters().reg.ihrv_gain == 1.0
    p = Parameters(); p.reg.ihrv_gain = 0.0
    assert p.reg.ihrv_gain == 0.0


def test_ihrv_dev_has_target_cv_and_oscillatory_autocorr():
    """The pre-generated AR(2) dev array has ~target CV and negative lag-1."""
    dev = generate_ihrv_dev(2000, cv=0.042, ar1=-0.58, ar2=-0.05, seed=0)
    assert 0.03 < dev.std() < 0.055                      # ~target CV (it IS the std)
    ac1 = np.corrcoef(dev[:-1], dev[1:])[0, 1]
    assert ac1 < -0.2, f"lag-1 {ac1:.2f} not oscillatory"


def test_ihrv_dev_deterministic_once_seeded():
    a = generate_ihrv_dev(500, 0.042, -0.58, -0.05, seed=7)
    b = generate_ihrv_dev(500, 0.042, -0.58, -0.05, seed=7)
    np.testing.assert_array_equal(a, b)


def test_simulate_runs_with_ihrv_on():
    """Turning the surrogate on runs and produces beats."""
    p = Parameters(); p.reg.ihrv_gain = 1.0
    r = simulate(60.0, params=p, max_step=0.05, noise_seed=42)
    assert r.success and r.beat_times.size > 50


def test_ihrv_adds_beat_to_beat_variability():
    """With the surrogate on, RR variability (RMSSD) is larger than off."""
    off_p = Parameters(); off_p.reg.ihrv_gain = 0.0   # V3.0: must disable explicitly
    off = simulate(90.0, params=off_p, max_step=0.05, noise_seed=42)
    p = Parameters(); p.reg.ihrv_gain = 1.0
    on = simulate(90.0, params=p, max_step=0.05, noise_seed=42)

    def rmssd(r):
        bt = r.beat_times; rr = np.diff(bt[bt > 30]) * 1000
        return float(np.sqrt(np.mean(np.diff(rr) ** 2))) if rr.size > 5 else 0.0

    assert rmssd(on) > rmssd(off)


@pytest.mark.skipif(not _HAS_NUMBA, reason="numba not installed")
def test_backends_agree_with_ihrv_on():
    """Python and Numba backends track each other with the surrogate on.

    The per-beat modulation makes T_eff a step function of floor(phi_card), so the
    two backends' inherent ~1e-4 RHS differences occasionally straddle a beat
    boundary — one backend applies dev_k while the other still applies dev_{k-1}
    for a single step. That injects a bounded, transient few-% spike at the
    straddled time point (the regulated ODE damps it; it does not grow chaotically).
    So we use a tolerance that reflects the discontinuous forcing, and separately
    assert the contract that actually matters: identical RR-interval statistics.
    """
    from labor_sim.rhs_backend import PythonRHSBackend, NumbaRHSBackend

    p = Parameters(); p.reg.ihrv_gain = 1.0
    t_eval = np.arange(0.0, 60.0 + 1e-9, 0.5)
    rpy = simulate(60.0, params=p, max_step=0.05, noise_seed=1,
                   backend=PythonRHSBackend(), t_eval=t_eval, detect_beats=True)
    rnb = simulate(60.0, params=p, max_step=0.05, noise_seed=1,
                   backend=NumbaRHSBackend(), t_eval=t_eval, detect_beats=True)

    # Bulk trajectory agreement: the vast majority of points match tightly; allow
    # rare beat-boundary straddles a few-% slack.
    rel = np.abs(rnb.y - rpy.y) / (np.abs(rpy.y) + 1e-9)
    assert np.median(rel) < 1e-3, f"median rel err {np.median(rel):.1e} too large"
    assert np.quantile(rel, 0.99) < 5e-2, "too many points diverge — not just straddles"

    # Contract that matters: same intrinsic-HRV statistics from both backends.
    def rr_stats(r):
        bt = r.beat_times; rr = np.diff(bt[bt > 10]) * 1000
        return rr.mean(), 100 * rr.std() / rr.mean()

    m_py, cv_py = rr_stats(rpy)
    m_nb, cv_nb = rr_stats(rnb)
    assert abs(m_nb - m_py) < 5.0, f"mean RR differs: {m_py:.1f} vs {m_nb:.1f} ms"
    assert abs(cv_nb - cv_py) < 0.5, f"RR CV differs: {cv_py:.2f} vs {cv_nb:.2f} %"
