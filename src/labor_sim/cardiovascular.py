"""Cardiovascular subsystem — Wang et al. 2015 Eqs 1–10.

Implements the lumped-parameter circuit (Fig 1) for maternal and fetal
circulations and the time-varying-elastance heart pump (Olufsen 2004).

Cardiovascular-layer scope:
  * Eqs 1–3: compartment mass conservation (`C_i dp_i/dt = q_in - q_out`).
  * Eqs 4–5: heart pump (volume balance with valves, pressure from elastance).
  * Eqs 6–7: branching/joining flow conservation at arterial/venous junctions.
  * Eqs 8–10: heart-rate-dependent pump constants (t_p, p_p, β_h).
  * Activation function g_h(t) = f_h(t) / f_h(t_p) — see derivation below.

Constant heart rates are used in the cardiovascular layer; modulation by neural control arrives with the neural-regulation layer.

Notes
-----
* The peak-normalisation `f_h(t_p) = p_p(H)` is exact algebraically; see the
  derivation in `_g_h` below. This collapses g_h into a single closed-form
  expression that avoids re-computing f_h(t_p) every RHS call.
* Valves are perfect diodes: open ⇔ pressure-gradient sign favours flow.
* The cardiovascular layer alone does not include neural control, so R_nc and R_c_a
  are at their baseline Table 1 values (R_nc_0, R_c_a_0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .parameters import CardiovascularParams, Parameters
from .state import STATE_INDEX


# --------------------------------------------------------------------------- #
# Heart pump — Olufsen 2004 / Wang 2015 Eqs 4–10
# --------------------------------------------------------------------------- #


def _t_p(H: float, p: CardiovascularParams) -> float:
    """Peak activation time (Eq 8)."""
    return p.t_min + (p.theta**p.nu) / (H**p.nu + p.theta**p.nu) * (p.t_max - p.t_min)


def _p_p(H: float, p: CardiovascularParams) -> float:
    """Peak activation amplitude (Eq 9)."""
    return p.p_min + (H**p.eta) / (H**p.eta + p.phi**p.eta) * (p.p_max - p.p_min)


def _beta_h(H: float, p: CardiovascularParams) -> float:
    """Valve closure / activation end time (Eq 10)."""
    return (p.n + p.m) / p.n * _t_p(H, p)


def _g_h(t_in_cycle: float, H: float, p: CardiovascularParams) -> float:
    """Normalised heart activation function g_h(t) ∈ [0, 1].

    Derived from the Olufsen 2004 form (Wang 2015, equation block after Eq 5)::

        f_h(t) = p_p * t^n * (β - t)^m / (n^n m^m (β/(n+m))^{n+m})   for 0 ≤ t ≤ β

    With β = (n+m)/n · t_p, substituting t = t_p gives f_h(t_p) = p_p exactly,
    so g_h(t) = f_h(t) / p_p collapses to::

        g_h(t) = t^n (β - t)^m / (n^n m^m (β/(n+m))^{n+m})            for 0 ≤ t ≤ β
        g_h(t) = 0                                                    for β < t ≤ T
    """
    beta = _beta_h(H, p)
    if t_in_cycle <= 0.0 or t_in_cycle >= beta:
        return 0.0
    num = t_in_cycle**p.n * (beta - t_in_cycle) ** p.m
    den = p.n**p.n * p.m**p.m * (beta / (p.n + p.m)) ** (p.n + p.m)
    return num / den


def heart_pressure(
    V_h: float,
    t_in_cycle: float,
    H: float,
    c_h: float,
    d_h: float,
    p: CardiovascularParams,
) -> float:
    """Wang Eq 5: p_h = a_h (V_h - b_h)^2 + (c_h V_h - d_h) g_h(t)."""
    g = _g_h(t_in_cycle, H, p)
    passive = p.a_h * (V_h - p.b_h) ** 2
    active = (c_h * V_h - d_h) * g
    return passive + active


# --------------------------------------------------------------------------- #
# Flow helpers — Eq 2 (Ohm's law) and valve diodes (Eq 4 indicator functions)
# --------------------------------------------------------------------------- #


def flow_through(p_in: float, p_out: float, R: float) -> float:
    """Ohm's-law flow (Eq 2)."""
    return (p_in - p_out) / R


def flow_through_valve(p_in: float, p_out: float, R: float) -> float:
    """Diode-valve flow: zero when reverse-biased."""
    if p_in <= p_out:
        return 0.0
    return (p_in - p_out) / R


# --------------------------------------------------------------------------- #
# Subsystem RHS — assembled in model.py but split here for clarity
# --------------------------------------------------------------------------- #


@dataclass
class CVDerivatives:
    """Container for the cardiovascular slice of dy/dt (cardiovascular layout)."""

    dV_h_f: float
    dV_h_m: float
    dp_m_a: float
    dp_m_v: float
    dp_ut: float
    dp_a: float
    dp_v: float
    dp_c: float
    dp_um: float

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.dV_h_f,
                self.dV_h_m,
                self.dp_m_a,
                self.dp_m_v,
                self.dp_ut,
                self.dp_a,
                self.dp_v,
                self.dp_c,
                self.dp_um,
            ],
            dtype=float,
        )


@dataclass
class CVFlows:
    """Flow rates exposed to downstream metabolic / regulation subsystems."""

    q_a: float       # fetal cardiac output (heart → artery branching point)
    q_c_a: float     # fetal artery → cerebral
    q_nc: float      # fetal artery → systemic (non-cerebral)
    q_um_a: float    # fetal artery → umbilical
    q_ivs: float     # maternal artery → intervillous / uterine


def cv_rhs(
    t: float,
    *,
    V_h_f: float,
    V_h_m: float,
    p_m_a: float,
    p_m_v: float,
    p_ut: float,
    p_a: float,
    p_v: float,
    p_c: float,
    p_um: float,
    H_f: float,
    H_m: float,
    params: CardiovascularParams,
    # neural-regulation effector overrides (defaults preserve the pre-regulation layers' behaviour)
    R_c_a_eff: float | None = None,
    R_nc_eff: float | None = None,
    C_v_eff: float | None = None,
    c_h_f_eff: float | None = None,
    R_um_a_eff: float | None = None,
) -> tuple[CVDerivatives, CVFlows]:
    """Assemble the cardiovascular RHS for one state evaluation.

    Heart rates `H_f` and `H_m` are passed in (rather than read from `params`)
    so neural control in the neural-regulation layer can supply a time-varying fetal H
    without touching this function.
    """

    cv = params

    # Resolve effector overrides (the neural-regulation layer supplies regulated values).
    R_c_a_use = R_c_a_eff if R_c_a_eff is not None else cv.R_c_a_0
    R_nc_use = R_nc_eff if R_nc_eff is not None else cv.R_nc_0
    C_v_use = C_v_eff if C_v_eff is not None else cv.C_v
    c_h_f_use = c_h_f_eff if c_h_f_eff is not None else cv.c_h_f
    R_um_a_use = R_um_a_eff if R_um_a_eff is not None else cv.R_um_a

    # --- Within-cycle times (mod period) -----------------------------------
    T_f = 1.0 / H_f
    T_m = 1.0 / H_m
    t_cyc_f = t % T_f
    t_cyc_m = t % T_m

    # --- Heart pressures (Eq 5) --------------------------------------------
    p_h_f = heart_pressure(V_h_f, t_cyc_f, H_f, c_h_f_use, cv.d_h_f, cv)
    p_h_m = heart_pressure(V_h_m, t_cyc_m, H_m, cv.c_h_m, cv.d_h_m, cv)

    # --- Fetal flows --------------------------------------------------------
    # Heart valves (Eq 4 indicator functions)
    q_f_out = flow_through_valve(p_h_f, p_a, cv.R_a)        # aortic
    q_f_in = flow_through_valve(p_v, p_h_f, cv.R_v)         # mitral

    # Arterial branches from p_a (Eq 6: q_a = q_c,a + q_nc + q_um,a)
    q_c_a = flow_through(p_a, p_c, R_c_a_use)               # cerebral arterial
    q_nc = flow_through(p_a, p_v, R_nc_use)                 # systemic shunt
    q_um_a = flow_through(p_a, p_um, R_um_a_use)            # umbilical arterial

    # Venous returns to p_v (Eq 7)
    q_c_v = flow_through(p_c, p_v, cv.R_c_v)
    q_um_v = flow_through(p_um, p_v, cv.R_um_v)
    # q_nc already feeds p_v directly (no separate venous resistance in Wang's
    # systemic non-cerebral branch — it's lumped into R_nc).

    # --- Maternal flows -----------------------------------------------------
    q_m_out = flow_through_valve(p_h_m, p_m_a, cv.R_m_a)    # aortic (maternal)
    q_m_in = flow_through_valve(p_m_v, p_h_m, cv.R_m_v)     # mitral (maternal)

    q_m_shunt = flow_through(p_m_a, p_m_v, cv.R_m)          # maternal systemic shunt
    q_ivs = flow_through(p_m_a, p_ut, cv.R_ivs)             # arterial → IVS/uterine
    q_ut = flow_through(p_ut, p_m_v, cv.R_ut)               # IVS/uterine → venous

    # --- Heart volume balance (Eq 4) ---------------------------------------
    dV_h_f = q_f_in - q_f_out
    dV_h_m = q_m_in - q_m_out

    # --- Compartment pressures (Eq 3: C dp/dt = qin - qout) ----------------
    # Fetal
    dp_a = (q_f_out - q_c_a - q_nc - q_um_a) / cv.C_a
    dp_c = (q_c_a - q_c_v) / cv.C_c
    dp_um = (q_um_a - q_um_v) / cv.C_um
    dp_v = (q_nc + q_c_v + q_um_v - q_f_in) / C_v_use

    # Maternal
    dp_m_a = (q_m_out - q_m_shunt - q_ivs) / cv.C_m_a
    dp_m_v = (q_m_shunt + q_ut - q_m_in) / cv.C_m_v
    dp_ut = (q_ivs - q_ut) / cv.C_ut

    derivs = CVDerivatives(
        dV_h_f=dV_h_f,
        dV_h_m=dV_h_m,
        dp_m_a=dp_m_a,
        dp_m_v=dp_m_v,
        dp_ut=dp_ut,
        dp_a=dp_a,
        dp_v=dp_v,
        dp_c=dp_c,
        dp_um=dp_um,
    )
    flows = CVFlows(
        q_a=q_f_out,
        q_c_a=q_c_a,
        q_nc=q_nc,
        q_um_a=q_um_a,
        q_ivs=q_ivs,
    )
    return derivs, flows


# --------------------------------------------------------------------------- #
# V2.1 — Beat-event detection for solve_ivp
# --------------------------------------------------------------------------- #


def make_fetal_beat_event(params: Parameters) -> Callable[[float, np.ndarray], float]:
    """Build a scipy `events=` callable detecting fetal beats.

    Fires on the cardiac-phase accumulator state ``phi_card`` (index 30)
    crossing each half-integer: ``(φ mod 1) - 0.5`` with ``direction=+1`` gives
    exactly one rising-edge zero crossing per cardiac cycle. Because φ is a
    monotonically-increasing state integrating ``dφ/dt = 1/T_period``, it
    advances exactly 1.0 per beat and ``floor(φ)`` increments by exactly one at
    a time — so the detector is immune to a time-varying heart period.

    This replaces the earlier ``(t mod T_f) - T_f/2`` phase, which reconstructed
    T_f from the regulation state each call. With a *varying* T_f, the implicit
    ``floor(t/T_f)`` term (≈ t/T_f ≈ thousands of cycles into a long run) turned
    tiny T_f changes into large sawtooth jumps, registering many spurious
    sub-cycle "beats" — an error that grew with elapsed time and with vagal
    modulation, corrupting the RR series on long UCO runs (found 2026-05-28).

    Why phase rather than the aortic-valve gap `p_h_f - p_a`? At regulated
    baseline contractility the fetal ventricle peaks at ~52 mmHg vs MABP
    ~52.5 mmHg — the gap barely crosses zero, making detection fragile. The
    phase signal is robust and gives exact beat-to-beat intervals.
    """
    i_phi = STATE_INDEX["phi_card"]

    def event(t: float, y: np.ndarray) -> float:
        return (y[i_phi] % 1.0) - 0.5

    event.direction = +1
    event.terminal = False
    return event
