"""V2.9 — validate the RMSSD rise-then-collapse from vagal-activation-scaled HRV.

A/B over the SAME 1:2.5 UCO decompensation regime (delayed exhaustion +
physiologic V_max_an), comparing the new activation scaling (vagal_hrv_gain=1.0)
against V2.8 fixed amplitude (gain=0). Expectation: gain=1.0 produces an early
RMSSD RISE (chemoreflex-driven vagal activation amplifies HRV) followed by a
COLLAPSE as exhaustion (θ↑) lowers the vagal gain; gain=0 only declines.

Usage:
    python scripts/validate_rise_collapse.py [--dur-min 120] [--out output_rise_collapse]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from labor_sim.occluder import Occluder, OcclusionEvent
from labor_sim.parameters import Parameters
from labor_sim.rhs_backend import NumbaRHSBackend
from labor_sim.scenarios import Scenario
from labor_sim.simulate import simulate


def windowed_rmssd(beat_t, t_centers, window_s=180.0):
    rr = np.diff(beat_t) * 1000.0
    rr_t = beat_t[1:]
    out = np.full(t_centers.size, np.nan)
    half = window_s / 2.0
    for i, tc in enumerate(t_centers):
        m = (rr_t >= tc - half) & (rr_t <= tc + half)
        if m.sum() >= 3:
            d = np.diff(rr[m])
            if d.size:
                out[i] = float(np.sqrt(np.mean(d ** 2)))
    return out


def run(gain, dur_s, bk):
    p = Parameters()
    p.reg.vagal_hrv_gain = gain
    p.reg.k_exh = 0.012      # moderate → exhaustion ramps over ~1 h (rise window)
    p.reg.k_rec = 0.002      # slow recovery → θ accumulates (eventual collapse)
    p.met.V_max_an = 0.05    # physiologic pH across the run
    cycle = 210.0
    events = [OcclusionEvent(start_s=i * cycle, end_s=i * cycle + 60.0,
                             pass_through_pct=0.0)
              for i in range(int(dur_s // cycle))]
    scn = Scenario(name="rise_collapse", duration_s=dur_s,
                   occluder=Occluder(events=events, R_baseline=5.236,
                                     transition_s=0.5),
                   params=p)
    r = simulate(scenario=scn, max_step=0.1, noise_seed=42, detect_beats=True,
                 backend=bk)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dur-min", type=float, default=120.0)
    ap.add_argument("--out", default="output_rise_collapse")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    bk = NumbaRHSBackend()
    dur_s = args.dur_min * 60.0
    grid = np.arange(90.0, dur_s, 30.0)

    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for gain, color, lab in [(1.0, "C2", "gain=1.0 (V2.9 activation-scaled)"),
                             (0.0, "C1", "gain=0.0 (V2.8 fixed amplitude)")]:
        r = run(gain, dur_s, bk)
        rm = windowed_rmssd(r.beat_times, grid)
        th = np.interp(grid, r.t, r.series("theta_vagal_exh"))
        ok = np.isfinite(rm)
        g, rmo, tho = grid[ok] / 60.0, rm[ok], th[ok]
        base = float(np.nanmean(rmo[g < 15]))
        pk_i = int(np.nanargmax(rmo))
        print(f"[gain={gain}] beats={r.beat_times.size} "
              f"RMSSD base(<15min)={base:.2f} peak={rmo[pk_i]:.2f}@{g[pk_i]:.0f}min "
              f"end={np.nanmean(rmo[g > g[-1]-15]):.2f} ms | θ {tho[0]:.2f}→{tho.max():.2f}",
              flush=True)
        ax[0].plot(g, rmo, color=color, lw=1.0, label=lab)
        ax[1].plot(g, tho, color=color, lw=1.0, label=lab)
    ax[0].set_ylabel("RMSSD (3-min, ms)")
    ax[0].set_title(f"RMSSD rise-then-collapse — 1:2.5 UCO {args.dur_min:.0f} min "
                    f"(k_exh=0.012, k_rec=0.002, V_max_an=0.05)")
    ax[0].axhspan(8, 15, alpha=0.08, color="C2"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[1].set_ylabel("theta_vagal_exh"); ax[1].set_xlabel("time (min)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    png = out / "rise_collapse.png"
    fig.savefig(png, dpi=120)
    from pathlib import Path as _P
    _fig = _P("figures/fig5_risecollapse.png")
    _fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_fig, dpi=300)
    print(f"wrote {png} and {_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
