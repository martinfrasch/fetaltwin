"""V2.4 — Exogenous noise processes for stochastic regulation.

Provides Ornstein-Uhlenbeck noise traces that drive vagal firing-rate
modulation (`f_va_noise`) without requiring a stochastic ODE solver. The
trace is pre-generated for a given duration + seed, then read by the RHS
via `__call__(t)` (linear interpolation between samples).

Why pre-generation vs. SDE-in-RHS:
- scipy's solve_ivp is an ODE solver — adaptive step sizes break standard
  Euler-Maruyama discretization (which requires fixed dt).
- Pre-generated noise gives a deterministic-once-seeded RHS that BDF
  integrates cleanly. Reproducible across runs with the same seed.
- The OU process is integrated *exactly* via Doob's discretization (not
  Euler-Maruyama), so the discretization step `dt_noise` controls only
  output resolution — not statistical fidelity.

Statistical properties of the OU process X with parameters (tau, sigma):
    dX = -X/tau dt + sigma dW
    stationary variance Var(X) = sigma² * tau / 2
    stationary SD     = sigma * sqrt(tau / 2)
"""

from __future__ import annotations

import math

import numpy as np


class OUProcess:
    """Pre-generated Ornstein-Uhlenbeck noise, queryable as a time function.

    Parameters
    ----------
    tau : float
        Correlation time constant (s). The process autocorrelation decays
        like exp(-|t|/tau).
    sigma : float
        Innovation amplitude. With these conventions:
            dX = -X/tau dt + sigma dW
        the stationary SD is sigma * sqrt(tau/2).
    T_max : float
        End of the time horizon to pre-generate (s).
    dt_noise : float, optional
        Sampling step for the underlying noise trace (s). Smaller gives
        better temporal resolution at the cost of memory. Default 0.01 s
        (100 Hz) is fine for second-scale vagal modulation.
    seed : int, optional
        RNG seed for reproducibility. If None, draws from an entropy-based
        seed (run-to-run varying).
    """

    def __init__(
        self,
        tau: float,
        sigma: float,
        T_max: float,
        dt_noise: float = 0.01,
        seed: int | None = None,
    ):
        if tau <= 0:
            raise ValueError("tau must be > 0")
        if sigma < 0:
            raise ValueError("sigma must be ≥ 0")
        self.tau = float(tau)
        self.sigma = float(sigma)
        self.dt = float(dt_noise)
        # Pre-allocate one extra sample so __call__(T_max) doesn't overshoot.
        n_steps = int(math.ceil(T_max / dt_noise)) + 2
        rng = np.random.default_rng(seed)
        if sigma == 0.0:
            self._x = np.zeros(n_steps, dtype=float)
        else:
            # Exact OU discretization (Doob): X[k+1] = X[k]*a + b * Z[k]
            # where a = exp(-dt/tau), b = sigma * sqrt(tau/2 * (1 - a²)).
            # Stationary SD = sigma * sqrt(tau/2).
            a = math.exp(-dt_noise / self.tau)
            b = self.sigma * math.sqrt(0.5 * self.tau * (1.0 - a * a))
            z = rng.standard_normal(n_steps - 1)
            x = np.empty(n_steps, dtype=float)
            # Start at the stationary distribution so there's no transient.
            x[0] = rng.standard_normal() * self.sigma * math.sqrt(0.5 * self.tau)
            for k in range(n_steps - 1):
                x[k + 1] = a * x[k] + b * z[k]
            self._x = x
        self._t = np.arange(n_steps, dtype=float) * dt_noise

    def __call__(self, t: float) -> float:
        """Return noise value at time `t` via linear interpolation.

        Out-of-range t is clamped to the nearest endpoint (no extrapolation).
        """
        if t <= 0.0:
            return float(self._x[0])
        idx_f = t / self.dt
        idx = int(idx_f)
        if idx >= len(self._x) - 1:
            return float(self._x[-1])
        frac = idx_f - idx
        return float(self._x[idx] * (1.0 - frac) + self._x[idx + 1] * frac)


class ConstantNoise:
    """A no-op noise source returning the same value at any t.

    Used as the default when `noise_seed` is None or `sigma_vagal` = 0,
    so the V2.4 code path stays a single shape (always evaluates a callable)
    without conditional branches in the RHS.
    """

    def __init__(self, value: float = 0.0):
        self._value = float(value)

    def __call__(self, t: float) -> float:
        return self._value


def generate_ihrv_dev(n_beats, cv, ar1, ar2, seed):
    """Pre-generate the intrinsic-HRV per-BEAT AR(2) period-deviation array.

    A separate stochastic sinoatrial pacemaker model was distilled to:
        dev_k = ar1·dev_{k-1} + ar2·dev_{k-2} + innovation
    with the innovation SD set so the stationary std equals `cv`. The RHS indexes
    this by beat = floor(phi_card), so the regulated period becomes
    T_final = T_eff·(1 + ihrv_gain·dev_k). A negative `ar1` (~−0.58) reproduces the
    damped-oscillatory RR autocorrelation the nonlinear complexity metrics key on.

    Pre-generated → deterministic-once-seeded, so the BDF solver stays well-posed
    (same pattern as the OU vagal trace). Returns a float64 array of length n_beats.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    denom = (1.0 - ar2) * ((1.0 + ar2) ** 2 - ar1 ** 2)
    stat_var_unit = (1.0 - ar2) / denom if abs(denom) > 1e-9 else 1.0
    innov_sd = cv / math.sqrt(max(stat_var_unit, 1e-9))
    x = np.zeros(int(n_beats), dtype=np.float64)
    for k in range(x.size):
        prev1 = x[k - 1] if k >= 1 else 0.0
        prev2 = x[k - 2] if k >= 2 else 0.0
        x[k] = ar1 * prev1 + ar2 * prev2 + rng.normal(0.0, innov_sd)
    return x
