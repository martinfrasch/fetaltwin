"""C5 — late-stage CV decompensation (terminal hypotension) tests.

The decompensation factor χ(H_nc) depresses the sympathetic BP-defense
(systemic resistance ΔR_nc and contractility c_h_f) once systemic [H+] rises
above ~126 nM (pH ≈ 6.9). G_cv_decomp=0 is the default (off, byte-identical).

These are single-RHS-eval tests (no integration) — fast and deterministic.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from labor_sim.parameters import Parameters
from labor_sim.rhs_backend import PythonRHSBackend, NumbaRHSBackend
from labor_sim.state import initial_state, STATE_INDEX

_HAS_NUMBA = importlib.util.find_spec("numba") is not None

H_IDX = STATE_INDEX["H_nc"]
PA_IDX = STATE_INDEX["p_a"]


def _eval(params, y, backend=None):
    bk = backend or PythonRHSBackend()
    fun = bk.make_fun(params, occluder=None)
    return fun(0.5, y.copy())


def _state(h_nc: float) -> np.ndarray:
    y = initial_state()
    y[H_IDX] = h_nc          # nM; 40 ≈ pH 7.40, 200 ≈ pH 6.70
    return y


def test_off_is_default():
    assert Parameters().reg.G_cv_decomp == 0.0


def test_no_effect_at_normal_ph():
    """At normal [H+] (40 nM) χ≈0, so enabling the feature must not change the RHS."""
    y = _state(40.0)
    off = _eval(Parameters(), y)
    on_params = Parameters(); on_params.reg.G_cv_decomp = 0.8
    on = _eval(on_params, y)
    np.testing.assert_allclose(on, off, rtol=1e-10, atol=1e-12)


def test_decompensation_engages_under_acidemia():
    """At severe acidemia (200 nM ≈ pH 6.70) the BP-defense depression must
    perturb the arterial-pressure derivative relative to the off case."""
    y = _state(200.0)
    off = _eval(Parameters(), y)
    on_params = Parameters(); on_params.reg.G_cv_decomp = 0.8
    on = _eval(on_params, y)
    assert not np.allclose(on, off, rtol=1e-6, atol=1e-9), \
        "C5 decompensation did not change the RHS under acidemia"
    # The change must be localised to the hemodynamic side (p_a derivative moves).
    assert abs(on[PA_IDX] - off[PA_IDX]) > 1e-6


@pytest.mark.skipif(not _HAS_NUMBA, reason="numba not installed")
def test_backend_parity_feature_on():
    """Python and Numba RHS must agree to machine precision with C5 ON."""
    on_params = Parameters(); on_params.reg.G_cv_decomp = 0.8
    py = PythonRHSBackend(); nb = NumbaRHSBackend()
    for h in (40.0, 120.0, 200.0, 400.0):
        y = _state(h)
        d_py = _eval(on_params, y, py)
        d_nb = _eval(on_params, y, nb)
        np.testing.assert_allclose(
            d_nb, d_py, rtol=1e-9, atol=1e-12,
            err_msg=f"C5 ON: numba != python at H_nc={h} nM",
        )
