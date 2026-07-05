"""P-Growth — full-sim validation of GA-scaled baselines.

Runs no-occlusion baselines at several gestation fractions (term + preterm) with
the P-Growth scaling applied, and reports the steady-state FHR / MABP / cardiac
output / pH. Checks the invariants and the trend directions.

Honest framing: the substrate is fetal sheep and the laws are human, so
we validate to DIRECTION / RELATIVE TREND (does FHR/CO/MABP move the right way and
stay physiologic), NOT to absolute human mL/min values.

Usage:  python scripts/validate_p_growth.py
"""
from __future__ import annotations

import time

import numpy as np

from labor_sim.glycolysis import ph_from_hco3_pco2
from labor_sim.growth import scale_to_gestation_fraction
from labor_sim.metabolic import pco2_from_co2
from labor_sim.occluder import Occluder
from labor_sim.parameters import Parameters
from labor_sim.rhs_backend import NumbaRHSBackend
from labor_sim.scenarios import Scenario
from labor_sim.simulate import simulate

DURATION_S = 120.0
G_FRACS = [1.0, 0.85, 0.70]   # term, ~34 wk, ~28 wk


def _baseline(g_frac: float) -> Scenario:
    params = scale_to_gestation_fraction(Parameters(), g_frac)
    return Scenario(
        name=f"g{g_frac}",
        duration_s=DURATION_S,
        occluder=Occluder(events=[]),   # no occlusion → steady-state baseline
        params=params,
    )


def _steady(arr: np.ndarray) -> float:
    """Mean over the last half (after transient settles)."""
    return float(np.mean(arr[len(arr) // 2:]))


def _metrics(g_frac: float):
    scn = _baseline(g_frac)
    t_eval = np.arange(0.0, DURATION_S + 1e-9, 0.1)
    t0 = time.time()
    r = simulate(
        scenario=scn, t_eval=t_eval, backend=NumbaRHSBackend(),
        detect_beats=True, max_step=0.05, rtol=1e-4, atol=1e-6,
    )
    wall = time.time() - t0
    p = scn.params

    # FHR from beat-to-beat RR (second half of the run).
    rr = r.rr_ms
    fhr = float(60000.0 / np.mean(rr[len(rr) // 2:])) if rr.size >= 4 else float("nan")
    # MABP from the low-pass arterial-pressure state.
    mabp = _steady(r.series("p_a_bar"))
    # Stroke volume from fetal heart-volume excursion over the last ~10 s; CO = SV·FHR.
    vhf = r.series("V_h_f")
    tail = vhf[t_eval >= DURATION_S - 10.0]
    sv = float(np.max(tail) - np.min(tail))
    co = sv * fhr  # ml/min
    # pH (no occlusion → should stay ~7.4).
    HCO3 = _steady(r.series("HCO3_nc"))
    CO2 = _steady(r.series("CO2_nc"))
    pH = ph_from_hco3_pco2(HCO3, pco2_from_co2(CO2, p.met), p.met)

    finite = bool(np.all(np.isfinite(r.y)))
    return dict(g=g_frac, ok=r.success and finite, wall=wall, fhr=fhr, mabp=mabp,
               sv=sv, co=co, pH=pH, beats=int(rr.size))


def main():
    print(f"P-Growth — no-occlusion baselines, {DURATION_S:.0f}s, Numba, rtol=1e-4\n")
    rows = [_metrics(g) for g in G_FRACS]
    print(f"{'g_frac':>7} {'~wk':>4} {'ok':>4} {'wall':>6} {'FHR':>7} {'MABP':>6} "
          f"{'SV':>6} {'CO':>8} {'pH':>6} {'beats':>6}")
    for m in rows:
        print(f"{m['g']:>7.2f} {m['g']*40:>4.0f} {str(m['ok']):>4} {m['wall']:>5.0f}s "
              f"{m['fhr']:>7.1f} {m['mabp']:>6.1f} {m['sv']:>6.2f} {m['co']:>8.1f} "
              f"{m['pH']:>6.3f} {m['beats']:>6d}")

    # --- invariant / trend checks (direction + physiologic band) ---
    term = next(m for m in rows if m["g"] == 1.0)
    pre = [m for m in rows if m["g"] < 1.0]
    print("\nChecks:")
    print(f"  all runs stable (success+finite): {all(m['ok'] for m in rows)}")
    print(f"  FHR rises toward preterm (pre > term): "
          f"{all(m['fhr'] > term['fhr'] for m in pre)}  "
          f"[term {term['fhr']:.1f} → {', '.join(f'{m['fhr']:.1f}' for m in pre)}]")
    print(f"  CO falls toward preterm (pre < term): "
          f"{all(m['co'] < term['co'] for m in pre)}  "
          f"[term {term['co']:.0f} → {', '.join(f'{m['co']:.0f}' for m in pre)}]")
    print(f"  MABP physiologic (30–50 mmHg) all GA: "
          f"{all(30.0 <= m['mabp'] <= 50.0 for m in rows)}")
    print(f"  pH physiologic (7.30–7.50) all GA: "
          f"{all(7.30 <= m['pH'] <= 7.50 for m in rows)}")


if __name__ == "__main__":
    main()
