"""V2.0 — RHS-backend equivalence and contract tests.

Ensures:
  1. `simulate(...)` accepts a `backend=` kwarg and produces identical output
     to the no-kwarg default (no behaviour change in V1 code paths).
  2. Any registered backend round-trips the baseline 60 s simulation within
     a tight numerical tolerance, so swapping to Numba/Julia in V2.6+ cannot
     silently change physics.
  3. A duck-typed minimal backend can stand in (Protocol is correctly typed).

When future backends land they should be appended to ``ALL_BACKENDS`` below;
the parametrized tests will pick them up automatically.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from labor_sim.rhs_backend import (
    NumbaRHSBackend,
    PythonRHSBackend,
    RHSBackend,
    default_backend,
)
from labor_sim.simulate import simulate

# numba is an optional dependency: the JIT backend is registered only when it
# can be imported, so envs without numba skip the [numba] cases rather than
# erroring at make_fun() (the import is lazy inside NumbaRHSBackend.make_fun).
_HAS_NUMBA = importlib.util.find_spec("numba") is not None

ALL_BACKENDS: list[RHSBackend] = [
    PythonRHSBackend(),
    # Future: JuliaRHSBackend() (deferred).
]
if _HAS_NUMBA:
    # V2.6 — JIT backend; must match Python within rtol=1e-4.
    ALL_BACKENDS.append(NumbaRHSBackend())

# Compare backends on a FIXED output grid. Without t_eval, solve_ivp's adaptive
# BDF stepper chooses its own sample times, and machine-epsilon RHS differences
# between backends (different operation order in the dataclass path vs the njit
# path) compound through the step-acceptance estimator into *different step
# counts* — so sol.t arrays don't even line up. Sampling both on the same
# t_eval compares the physics (dense-output interpolated) at identical times.
T_EVAL = np.arange(0.0, 60.0 + 1e-9, 0.5)


def _det_params():
    """Deterministic params (iHRV OFF) for the strict backend-trajectory tests.

    V3.0 turns intrinsic HRV on by default, but its per-beat step discontinuity makes
    the adaptive BDF stepper straddle beat boundaries at slightly different times in the
    Python vs Numba paths, so a few trajectory points diverge by >2 % — a property of the
    stochastic overlay, not a backend bug. The rigorous correctness guarantee is
    `test_backend_rhs_pointwise_matches_python` (rtol=1e-9, single RHS eval); iHRV-on
    backend agreement is checked separately in `test_backends_agree_with_ihrv_on`
    (median + RR-statistic metrics). These loose trajectory tests pin iHRV off to compare
    the deterministic core.
    """
    from labor_sim.parameters import Parameters
    p = Parameters()
    p.reg.ihrv_gain = 0.0
    return p


@pytest.fixture(scope="module")
def baseline_60s_default():
    """Reference simulation run with the implicit default backend (iHRV off)."""
    return simulate(60.0, max_step=0.05, t_eval=T_EVAL, params=_det_params())


def test_default_backend_is_python():
    """The default backend should be the pure-Python implementation."""
    assert default_backend().name == "python"


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda b: b.name)
def test_backend_baseline_runs(backend):
    """Every registered backend must complete a baseline 60 s run."""
    r = simulate(60.0, max_step=0.05, backend=backend)
    assert r.success, f"backend {backend.name} failed: {r.message}"
    # Sanity: final state is finite
    assert np.all(np.isfinite(r.y[:, -1])), f"backend {backend.name} produced non-finite final state"


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda b: b.name)
def test_backend_rhs_pointwise_matches_python(backend):
    """RIGOROUS guard: the backend's RHS must equal the pure-Python RHS to
    near machine precision at sampled (t, y) points. This proves the *math*
    is identical — a porting bug shows up here immediately, decoupled from
    any adaptive-integration step-sequence drift.
    """
    from labor_sim.parameters import Parameters, PARAM_INDEX
    from labor_sim.state import initial_state

    params = Parameters()
    occluder = None
    py_fun = PythonRHSBackend().make_fun(params, occluder)
    bk_fun = backend.make_fun(params, occluder)

    y0 = initial_state()
    rng = np.random.default_rng(0)
    states = [y0, y0 * 1.01 + 1e-3, y0 * 0.97, y0 + rng.normal(0, 0.01, y0.shape)]
    for t in (0.0, 0.123, 1.7, 13.9):
        for y in states:
            d_py = py_fun(t, y.copy())
            d_bk = bk_fun(t, y.copy())
            np.testing.assert_allclose(
                d_bk, d_py, rtol=1e-9, atol=1e-12,
                err_msg=f"{backend.name} RHS != python RHS at t={t}",
            )


@pytest.mark.parametrize("backend", ALL_BACKENDS, ids=lambda b: b.name)
def test_backend_matches_default(backend, baseline_60s_default):
    """Trajectory agreement on a shared output grid. Tolerance is loose
    (rtol=2e-2) because two mathematically-identical RHS implementations,
    integrated by an *adaptive* BDF stepper through a pulsatile (~2.5 Hz)
    system, decorrelate at the ~1e-3 level over 60 s as their internal step
    sequences diverge from machine-epsilon RHS differences. The tight
    correctness guarantee comes from `test_backend_rhs_pointwise_matches_python`
    above; this test only catches *gross* physics divergence (a real bug
    would differ by ≫ 2 %, not 0.08 %)."""
    r = simulate(60.0, max_step=0.05, backend=backend, t_eval=T_EVAL, params=_det_params())
    np.testing.assert_allclose(
        r.y, baseline_60s_default.y, rtol=2e-2, atol=2e-2,
        err_msg=f"backend {backend.name} trajectory grossly diverged from default",
    )


def test_pairwise_backend_equivalence():
    """All backends must agree pairwise on the shared grid (loose — see
    test_backend_matches_default for why)."""
    if len(ALL_BACKENDS) < 2:
        pytest.skip("only one backend registered; no pair to compare")
    ref = simulate(60.0, max_step=0.05, backend=ALL_BACKENDS[0], t_eval=T_EVAL, params=_det_params())
    for other in ALL_BACKENDS[1:]:
        r = simulate(60.0, max_step=0.05, backend=other, t_eval=T_EVAL, params=_det_params())
        np.testing.assert_allclose(
            r.y, ref.y, rtol=2e-2, atol=2e-2,
            err_msg=f"{other.name} disagrees with {ALL_BACKENDS[0].name}",
        )


def test_param_array_layout_pinned():
    """Pin the flat-parameter layout the Numba RHS depends on. A field
    reorder/insert in the dataclasses would shift PARAM_INDEX and silently
    feed the njit RHS wrong values; this fails loudly with a clear message
    instead (and complements the point-wise RHS test)."""
    from labor_sim.parameters import Parameters, PARAM_INDEX, PARAM_N

    p = Parameters()
    arr = p.to_array()
    assert arr.shape == (PARAM_N,)
    # Each namespaced index must resolve to the matching dataclass attribute.
    for key, idx in PARAM_INDEX.items():
        ns, fld = key.split(".", 1)
        assert arr[idx] == getattr(getattr(p, ns), fld), f"layout drift at {key}"


def test_duck_typed_backend():
    """A minimal duck-typed object satisfies the RHSBackend protocol.

    Guards against accidentally tightening the protocol to require subclassing.
    """

    class MockBackend:
        name = "mock"

        def make_fun(self, params, occluder=None, noise=None, ihrv_dev=None):
            from labor_sim.model import rhs

            noise_fn = noise if noise is not None else (lambda t: 0.0)
            if occluder is not None:
                def fun(t, y):
                    return rhs(
                        t, y, params,
                        R_um_a_eff=occluder.R_um(t),
                        f_va_noise=noise_fn(t),
                    )
            else:
                def fun(t, y):
                    return rhs(t, y, params, f_va_noise=noise_fn(t))
            return fun

    r = simulate(30.0, max_step=0.05, backend=MockBackend())
    assert r.success
