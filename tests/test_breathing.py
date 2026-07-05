"""V2.9 — fetal breathing-movement HRV (HF band) tests.

Breathing is a direct sinusoidal heart-period modulation during episodic bouts,
gated by vagal tone. OFF by default (A_resp=0), so existing runs are unchanged.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from labor_sim.model import _breathing_dt
from labor_sim.parameters import Parameters
from labor_sim.rhs_backend import PythonRHSBackend
from labor_sim.state import initial_state

_HAS_NUMBA = importlib.util.find_spec("numba") is not None


def test_breathing_off_by_default():
    """A_resp defaults to 0 → the breathing term is identically zero."""
    reg = Parameters().reg
    assert reg.A_resp == 0.0
    for t in (0.0, 1.7, 31.0, 130.0):
        assert _breathing_dt(t, 0.0, reg) == 0.0


def test_breathing_episodic_gate():
    """Term is active during a bout and silent during apnea."""
    reg = Parameters().reg
    reg.A_resp = 0.02
    reg.resp_bout_s = 60.0
    reg.resp_period_s = 120.0
    # t=30 s is inside the first bout; t=90 s is in the apnea gap.
    assert _breathing_dt(30.0, 0.0, reg) != 0.0
    assert _breathing_dt(90.0, 0.0, reg) == 0.0


def test_breathing_suppressed_by_exhaustion():
    """vagal_gain = max(floor, 1-θ) scales the term, so exhaustion shrinks it."""
    reg = Parameters().reg
    reg.A_resp = 0.02
    reg.resp_bout_s = reg.resp_period_s    # continuous
    # pick a t with sin != 0
    t = 1.0 / (4.0 * reg.f_resp)           # quarter period → sin = 1
    healthy = abs(_breathing_dt(t, 0.0, reg))
    exhausted = abs(_breathing_dt(t, 0.9, reg))
    assert exhausted < healthy
    assert exhausted == pytest.approx(healthy * max(reg.vagal_exh_floor, 0.1), rel=1e-6)


@pytest.mark.skipif(not _HAS_NUMBA, reason="numba not installed")
def test_breathing_backend_equivalence():
    """Python and Numba RHS must agree with breathing ON (spans bout + apnea)."""
    from labor_sim.rhs_backend import NumbaRHSBackend

    p = Parameters()
    p.reg.A_resp = 0.02
    p.reg.f_resp = 0.7
    py = PythonRHSBackend().make_fun(p, None)
    nb = NumbaRHSBackend().make_fun(p, None)
    y0 = initial_state()
    rng = np.random.default_rng(0)
    states = [y0, y0 * 1.01 + 1e-3, y0 + rng.normal(0, 0.01, y0.shape)]
    for t in (0.3, 1.7, 31.0, 70.0, 130.0):   # inside bouts and apnea gaps
        for y in states:
            np.testing.assert_allclose(
                nb(t, y.copy()), py(t, y.copy()), rtol=1e-9, atol=1e-12,
                err_msg=f"breathing-on backend mismatch at t={t}",
            )
