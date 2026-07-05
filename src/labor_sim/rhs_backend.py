"""Pluggable backend protocol for the right-hand-side (RHS) of the ODE system.

V2.0 — defines a stable interface so we can swap implementations (pure Python,
Numba-JIT, Julia via juliacall) without touching `simulate()`, the CLI, the
streamlit app, or any tests.

Design notes
------------
* `RHSBackend` is a `Protocol`, not an ABC — backends are duck-typed. A backend
  just has to provide `name` and `make_fun(params, occluder)`.
* `make_fun` returns the scipy-compatible closure `fun(t, y) -> dy` so the
  per-step cost of looking up the occluder lives inside the backend, not
  inside scipy's RHS dispatch.
* `PythonRHSBackend` wraps the existing `model.rhs` function unchanged. It is
  the default everywhere; behaviour is byte-identical to V1.

Future backends will live alongside this file:
  * `rhs_backend_numba.py`   — `@numba.njit` RHS modules (Phase V2.6)
  * `rhs_backend_julia.py`   — `juliacall` to `DifferentialEquations.jl` (deferred)

Backends MUST produce trajectories that agree within `rtol=1e-4` over a 60 s
baseline run; this is enforced by `tests/test_backend_equivalence.py`.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

from .noise import ConstantNoise
from .occluder import Occluder
from .parameters import Parameters


RHSFn = Callable[[float, np.ndarray], np.ndarray]
NoiseFn = Callable[[float], float]


class RHSBackend(Protocol):
    """Duck-typed protocol for an RHS backend.

    Implementations must provide:
      * `name`        — short identifier, used in test IDs and logs.
      * `make_fun`    — factory returning a scipy-compatible closure
                        `(t, y) -> dy`. The backend is responsible for
                        consulting the occluder and noise process at each
                        evaluation.

    V2.4: `noise` (any callable `f(t) -> float`) is wired through as the
    exogenous vagal-firing-rate forcing. Defaults to ConstantNoise(0) when
    omitted, preserving V2.0–V2.3 behaviour byte-for-byte.
    """

    name: str

    def make_fun(
        self,
        params: Parameters,
        occluder: Occluder | None = None,
        noise: NoiseFn | None = None,
        ihrv_dev: np.ndarray | None = None,
    ) -> RHSFn: ...


class PythonRHSBackend:
    """Default backend — calls the pure-Python `model.rhs` directly.

    Identical to the V1 code path; this wrapper exists so other backends can
    follow the same factory pattern.
    """

    name: str = "python"

    def make_fun(
        self,
        params: Parameters,
        occluder: Occluder | None = None,
        noise: NoiseFn | None = None,
        ihrv_dev: np.ndarray | None = None,
    ) -> RHSFn:
        # Local import to avoid module-load-order issues during tests that
        # monkey-patch `model.rhs`.
        from .model import rhs

        if noise is None:
            noise = ConstantNoise(0.0)

        if occluder is not None:
            def fun(t: float, y: np.ndarray) -> np.ndarray:
                return rhs(
                    t, y, params,
                    R_um_a_eff=occluder.R_um(t),
                    f_va_noise=noise(t),
                    ihrv_dev=ihrv_dev,
                )
        else:
            def fun(t: float, y: np.ndarray) -> np.ndarray:
                return rhs(t, y, params, f_va_noise=noise(t), ihrv_dev=ihrv_dev)

        return fun


class NumbaRHSBackend:
    """V2.6 — Numba-JIT backend. Calls the `@njit` `rhs_numba` (see
    `rhs_numba.py`) instead of the dataclass-based `model.rhs`.

    The parameter array is flattened once via `Parameters.to_array()`; the
    occluder and noise process are resolved to scalars in Python at each
    evaluation (cheap) and passed into the compiled RHS. The first call pays
    the JIT compilation cost (~1-2 s); subsequent calls run the native code.
    Trajectories match `PythonRHSBackend` within rtol=1e-4 (enforced by
    `tests/test_backend_equivalence.py`).
    """

    name: str = "numba"

    def make_fun(
        self,
        params: Parameters,
        occluder: Occluder | None = None,
        noise: NoiseFn | None = None,
        ihrv_dev: np.ndarray | None = None,
    ) -> RHSFn:
        from .parameters import PARAM_INDEX
        from .rhs_numba import rhs_numba

        p_arr = params.to_array()
        r_um_baseline = float(p_arr[PARAM_INDEX["cv.R_um_a"]])
        noise_fn = noise if noise is not None else ConstantNoise(0.0)
        # pass the intrinsic-HRV per-beat dev array (indexed by floor(phi_card)
        # inside the njit RHS). An empty array = off (matches ihrv_dev=None / gain 0).
        dev = (np.asarray(ihrv_dev, dtype=np.float64)
               if ihrv_dev is not None else np.empty(0, dtype=np.float64))

        if occluder is not None:
            def fun(t: float, y: np.ndarray) -> np.ndarray:
                return rhs_numba(t, y, p_arr, occluder.R_um(t), noise_fn(t), dev)
        else:
            def fun(t: float, y: np.ndarray) -> np.ndarray:
                return rhs_numba(t, y, p_arr, r_um_baseline, noise_fn(t), dev)

        return fun


def default_backend() -> RHSBackend:
    """Return the default backend (currently `PythonRHSBackend`).

    Centralised so callers don't hard-code the choice — flip to
    `NumbaRHSBackend` to opt into the V2.6 JIT path without touching
    `simulate()`.
    """
    return PythonRHSBackend()
