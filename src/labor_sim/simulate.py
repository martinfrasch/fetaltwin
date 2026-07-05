"""solve_ivp driver for labor_sim.

Wraps `scipy.integrate.solve_ivp` with stiff-solver defaults (`BDF`) matching
the MATLAB `ode15s` choice in Wang et al. 2015. Returns a structured result.

V2.0: `simulate()` and `simulate_chunked()` accept an optional `backend`
argument so the RHS implementation can be swapped (pure Python, Numba, Julia)
without touching this driver. See `rhs_backend.py`. Default behaviour is
unchanged from V1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
from scipy.integrate import solve_ivp

from .cardiovascular import make_fetal_beat_event
from .model import rhs  # re-exported for callers that import it from here
from .noise import ConstantNoise, OUProcess, generate_ihrv_dev
from .occluder import Occluder
from .parameters import Parameters
from .rhs_backend import RHSBackend, default_backend
from .scenarios import Scenario
from .state import CV_INDEX, STATE_NAMES, initial_state


@dataclass
class SimResult:
    """Output of a simulation run."""

    t: np.ndarray           # shape (N,)
    y: np.ndarray           # shape (n_states, N)
    state_names: tuple[str, ...]
    success: bool
    message: str
    nfev: int               # number of RHS evaluations
    # V2.1: beat onsets (fetal systole) from solve_ivp events. Empty array if
    # event detection was disabled. RR series = np.diff(beat_times) * 1000.
    beat_times: np.ndarray = field(default_factory=lambda: np.empty(0))
    # V2.1: high-rate pulsatile MABP (interpolated p_a). Empty if not requested.
    pulsatile_t: np.ndarray = field(default_factory=lambda: np.empty(0))
    pulsatile_p_a: np.ndarray = field(default_factory=lambda: np.empty(0))

    def series(self, name: str) -> np.ndarray:
        """Return the trajectory of a single named state."""
        idx = self.state_names.index(name)
        return self.y[idx]

    @property
    def rr_ms(self) -> np.ndarray:
        """RR intervals in milliseconds (beat-to-beat)."""
        return np.diff(self.beat_times) * 1000.0 if self.beat_times.size >= 2 else np.empty(0)


def simulate(
    duration_s: float | None = None,
    *,
    scenario: Scenario | None = None,
    params: Parameters | None = None,
    occluder: Occluder | None = None,
    y0: np.ndarray | None = None,
    t_eval: np.ndarray | None = None,
    method: str = "BDF",
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_step: float = 0.05,
    backend: RHSBackend | None = None,
    detect_beats: bool = True,
    pulsatile_sample_period_s: float | None = None,
    noise_seed: int | None = None,
) -> SimResult:
    """Run a simulation.

    Three calling styles:

    1. ``simulate(duration_s)`` — uses default Parameters, no occluder.
    2. ``simulate(duration_s, params=..., occluder=...)`` — explicit.
    3. ``simulate(scenario=scn)`` — full scenario (preferred).

    `max_step` default 0.05 s resolves the cardiac cycle (~0.4 s) well; tighten
    if pulsatile detail is required.

    `backend` selects the RHS implementation (default: pure-Python). Swap to
    `NumbaRHSBackend()` once V2.6 lands for ~30-80x speedup.

    V2.1: when ``detect_beats=True`` (default), fetal systole onsets are
    captured via scipy event detection and exposed as ``SimResult.beat_times``.
    When ``pulsatile_sample_period_s`` is set, the integrator's dense output is
    resampled to give ``SimResult.pulsatile_p_a`` at that rate (100 Hz is the
    intended HRV/MABP-variability use case; 1 h ≈ 5 MB CSV).

    V2.4: ``noise_seed`` enables the vagal-noise OU forcing. When None,
    f_va_noise is constant zero (deterministic V2.3 behaviour preserved).
    When set, an OUProcess(tau=params.reg.tau_n_vagal, sigma=sigma_vagal)
    is pre-generated for the full duration and read by the RHS.
    """
    if scenario is not None:
        params = scenario.params
        occluder = scenario.occluder
        duration_s = scenario.duration_s

    if duration_s is None:
        raise ValueError("either duration_s or scenario must be provided")

    if params is None:
        params = Parameters()
    if y0 is None:
        y0 = initial_state()
    if backend is None:
        backend = default_backend()

    if noise_seed is not None:
        noise = OUProcess(
            tau=params.reg.tau_n_vagal,
            sigma=params.reg.sigma_vagal,
            T_max=duration_s,
            seed=noise_seed,
        )
    else:
        noise = ConstantNoise(0.0)
    # Intrinsic-HRV surrogate: pre-generate the per-beat AR(2)
    # period-deviation array (indexed by floor(phi_card) in the RHS). Sized to the
    # max possible beats (period floor 0.24 s) + margin. Off when ihrv_gain=0.
    ihrv_dev = None
    if params.reg.ihrv_gain != 0.0:
        n_beats = int(duration_s / 0.24) + 16
        ihrv_dev = generate_ihrv_dev(
            n_beats, params.reg.ihrv_cv, params.reg.ihrv_ar1, params.reg.ihrv_ar2,
            seed=(noise_seed if noise_seed is not None else 0),
        )
    # Pass ihrv_dev only when active, so minimal duck-typed backends whose
    # make_fun lacks the kwarg keep working on the off-path (byte-identical V2.9).
    _ihrv_kw = {"ihrv_dev": ihrv_dev} if ihrv_dev is not None else {}
    fun = backend.make_fun(params, occluder, noise=noise, **_ihrv_kw)
    events = [make_fetal_beat_event(params)] if detect_beats else None
    want_pulsatile = pulsatile_sample_period_s is not None and pulsatile_sample_period_s > 0

    sol = solve_ivp(
        fun=fun,
        t_span=(0.0, duration_s),
        y0=y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        events=events,
        dense_output=want_pulsatile,
    )

    beat_times = sol.t_events[0] if (events is not None and sol.t_events) else np.empty(0)

    if want_pulsatile and sol.success:
        t_pulse = np.arange(0.0, duration_s + 1e-9, pulsatile_sample_period_s)
        pulse_state = sol.sol(t_pulse)
        pulsatile_p_a = pulse_state[CV_INDEX["p_a"]]
    else:
        t_pulse = np.empty(0)
        pulsatile_p_a = np.empty(0)

    return SimResult(
        t=sol.t,
        y=sol.y,
        state_names=STATE_NAMES,
        success=sol.success,
        message=sol.message,
        nfev=sol.nfev,
        beat_times=beat_times,
        pulsatile_t=t_pulse,
        pulsatile_p_a=pulsatile_p_a,
    )


def simulate_chunked(
    scenario: Scenario,
    *,
    chunk_s: float = 60.0,
    sample_period_s: float = 5.0,
    max_step: float = 0.2,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    on_chunk: Callable[[float, SimResult], None] | None = None,
    backend: RHSBackend | None = None,
    detect_beats: bool = True,
    pulsatile_sample_period_s: float | None = None,
    noise_seed: int | None = None,
    method: str = "BDF",
) -> Iterator[tuple[float, SimResult]]:
    """Run a scenario in time-chunks, yielding partial results.

    After each chunk, yields ``(progress_fraction, partial_SimResult)``. The
    partial SimResult is cumulative — all rows from t=0 up to the current
    chunk's end. Use this from a Streamlit / Jupyter loop to drive a progress
    bar and live charts.

    Parameters
    ----------
    chunk_s : float
        Wall-clock duration per chunk in *simulation* seconds. Smaller values
        give finer progress granularity at the cost of solver-restart overhead.
    sample_period_s : float
        Output sample period in simulation seconds.
    on_chunk : callable, optional
        Invoked synchronously after each chunk with ``(progress_fraction,
        partial_SimResult)``. Used by the CLI to write atomic checkpoint
        CSVs so a crash mid-run does not lose accumulated data. Called BEFORE
        the yield so a fatal exception inside the callback is still visible
        to the caller. If the callback raises, simulation aborts.

    V2.1: beat events and (optional) pulsatile MABP accumulate across chunks
    and are exposed on every partial SimResult so the checkpoint callback can
    write RR / pulsatile CSVs alongside the main time-series.

    PERFORMANCE — deep-acidemia runs: the acid-base/glycolysis kinetics stiffen
    sharply as pH falls below ~7.0 (integrator nfev/s ~doubles 7.47→7.03 at
    constant FHR; diagnosis omitted here). Solver choice
    (`method`: BDF/LSODA) does NOT help at the default tolerance, but RELAXING it
    does: for long metabolic/decompensation runs where the pH trajectory matters
    more than beat-level MABP precision, pass `rtol=1e-4, atol=1e-6` for a ~3.25×
    BDF speed-up (ΔpH ~5e-4, ΔMABP ~1.2 mmHg), or `method="LSODA", rtol=1e-4` for
    ~1.96× with near-exact hemodynamics. Default tol stays 1e-6/1e-8 (unchanged).
    """
    params = scenario.params
    occluder = scenario.occluder
    total_s = scenario.duration_s

    if backend is None:
        backend = default_backend()
    if noise_seed is not None:
        noise = OUProcess(
            tau=params.reg.tau_n_vagal,
            sigma=params.reg.sigma_vagal,
            T_max=total_s,
            seed=noise_seed,
        )
    else:
        noise = ConstantNoise(0.0)
    ihrv_dev = None
    if params.reg.ihrv_gain != 0.0:
        n_beats = int(total_s / 0.24) + 16
        ihrv_dev = generate_ihrv_dev(
            n_beats, params.reg.ihrv_cv, params.reg.ihrv_ar1, params.reg.ihrv_ar2,
            seed=(noise_seed if noise_seed is not None else 0),
        )
    # Pass ihrv_dev only when active, so minimal duck-typed backends whose
    # make_fun lacks the kwarg keep working on the off-path (byte-identical V2.9).
    _ihrv_kw = {"ihrv_dev": ihrv_dev} if ihrv_dev is not None else {}
    fun = backend.make_fun(params, occluder, noise=noise, **_ihrv_kw)
    events = [make_fetal_beat_event(params)] if detect_beats else None
    want_pulsatile = pulsatile_sample_period_s is not None and pulsatile_sample_period_s > 0
    i_p_a = CV_INDEX["p_a"]

    y_curr = initial_state()
    t_acc: list[np.ndarray] = []
    y_acc: list[np.ndarray] = []
    beat_acc: list[np.ndarray] = []
    pulse_t_acc: list[np.ndarray] = []
    pulse_p_acc: list[np.ndarray] = []
    nfev_total = 0

    t_now = 0.0
    while t_now < total_s - 1e-9:
        chunk_end = min(t_now + chunk_s, total_s)
        # Build sample grid for this chunk
        t_eval = np.arange(t_now, chunk_end + 1e-9, sample_period_s)
        if t_eval.size == 0 or t_eval[-1] < chunk_end - 1e-9:
            t_eval = np.concatenate([t_eval, [chunk_end]])

        sol = solve_ivp(
            fun=fun,
            t_span=(t_now, chunk_end),
            y0=y_curr,
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
            events=events,
            dense_output=want_pulsatile,
        )
        if not sol.success:
            # Coalesce whatever we have so the caller can still inspect partial state.
            if events is not None and sol.t_events:
                beat_acc.append(sol.t_events[0])
            yield 1.0, SimResult(
                t=np.concatenate(t_acc + [sol.t]) if t_acc else sol.t,
                y=np.concatenate(y_acc + [sol.y], axis=1) if y_acc else sol.y,
                state_names=STATE_NAMES,
                success=False,
                message=sol.message,
                nfev=nfev_total + sol.nfev,
                beat_times=np.concatenate(beat_acc) if beat_acc else np.empty(0),
                pulsatile_t=np.concatenate(pulse_t_acc) if pulse_t_acc else np.empty(0),
                pulsatile_p_a=np.concatenate(pulse_p_acc) if pulse_p_acc else np.empty(0),
            )
            return

        nfev_total += sol.nfev
        # Avoid duplicating the chunk boundary sample
        if t_acc:
            t_acc.append(sol.t[1:])
            y_acc.append(sol.y[:, 1:])
        else:
            t_acc.append(sol.t)
            y_acc.append(sol.y)

        if events is not None and sol.t_events:
            beat_acc.append(sol.t_events[0])

        if want_pulsatile:
            # Right-open interval [t_now, chunk_end) so chunk seams don't double-sample.
            # Final chunk includes chunk_end.
            is_final = chunk_end >= total_s - 1e-9
            stop = chunk_end + 1e-9 if is_final else chunk_end - 1e-9
            t_pulse = np.arange(t_now, stop, pulsatile_sample_period_s)
            if t_pulse.size > 0:
                pulse_state = sol.sol(t_pulse)
                pulse_t_acc.append(t_pulse)
                pulse_p_acc.append(pulse_state[i_p_a])

        y_curr = sol.y[:, -1]
        t_now = chunk_end

        partial = SimResult(
            t=np.concatenate(t_acc),
            y=np.concatenate(y_acc, axis=1),
            state_names=STATE_NAMES,
            success=True,
            message="in progress",
            nfev=nfev_total,
            beat_times=np.concatenate(beat_acc) if beat_acc else np.empty(0),
            pulsatile_t=np.concatenate(pulse_t_acc) if pulse_t_acc else np.empty(0),
            pulsatile_p_a=np.concatenate(pulse_p_acc) if pulse_p_acc else np.empty(0),
        )
        progress = t_now / total_s
        if on_chunk is not None:
            on_chunk(progress, partial)
        yield progress, partial
