"""V2.4 probe — 4 h 1:2.5 UCO with vagal noise, look for the RMSSD-leads-
MABP-collapse signature Frasch's published predictors detect.

Reads V2.4 defaults; can override k_exh / sigma_vagal via CLI for sweeping.
Outputs:
  * `{out}/probe_v2_4_uco.csv`     — t, RR_idx, RR_ms, MABP, pH, BD, theta
  * `{out}/probe_v2_4_uco.png`     — 4-panel: FHR / MABP / RMSSD(3min) / theta
  * Prints summary of when (if) theta crosses 0.1 and RMSSD inflection point.

Usage
-----
    python scripts/probe_v2_4_uco.py [--k-exh 0.001] [--sigma 0.01] [--seed 42] [--out out_dir]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from labor_sim.glycolysis import bd_from_hco3, ph_from_hco3_pco2
from labor_sim.metabolic import pco2_from_co2
from labor_sim.occluder import Occluder, OcclusionEvent
from labor_sim.parameters import Parameters
from labor_sim.scenarios import Scenario
from labor_sim.rhs_backend import NumbaRHSBackend, default_backend
from labor_sim.simulate import simulate_chunked


def windowed_rmssd_ms(beat_times: np.ndarray, t_centers: np.ndarray, window_s: float) -> np.ndarray:
    """RMSSD over a sliding window centred on each t_centers entry."""
    if beat_times.size < 3:
        return np.full(t_centers.size, np.nan)
    rr_ms_full = np.diff(beat_times) * 1000.0
    rr_t = beat_times[1:]  # RR_k assigned at the END of the k-th interval
    out = np.empty(t_centers.size, dtype=float)
    half = window_s / 2.0
    for i, tc in enumerate(t_centers):
        mask = (rr_t >= tc - half) & (rr_t <= tc + half)
        if mask.sum() < 3:
            out[i] = np.nan
            continue
        d = np.diff(rr_ms_full[mask])
        if d.size == 0:
            out[i] = np.nan
        else:
            out[i] = float(np.sqrt(np.mean(d ** 2)))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="output_v2_probe", help="output dir")
    parser.add_argument("--duration-min", type=int, default=240,
                        help="scenario duration in minutes (default 240 = 4 h)")
    parser.add_argument("--k-exh", type=float, default=None,
                        help="override k_exh (default uses Parameters)")
    parser.add_argument("--k-rec", type=float, default=None,
                        help="override k_rec (vagal-exhaustion recovery rate). "
                        "Lower → θ ratchets up (progressive exhaustion) instead "
                        "of recovering each inter-occlusion gap.")
    parser.add_argument("--sigma", type=float, default=None,
                        help="override sigma_vagal (default uses Parameters)")
    parser.add_argument("--v-max-an", type=float, default=None,
                        help="override V_max_an (mM/s) — 0.2 gives Wang Fig 6 pH/BD endpoint")
    parser.add_argument("--ihrv-gain", type=float, default=None,
                        help="intrinsic-HRV gain (0=off; 1=full). "
                        "Modulates the regulated period per beat by a pre-generated AR(2) "
                        "deviation (the autonomic period becomes the overlay).")
    parser.add_argument("--arterial-o2-fw", type=float, default=None,
                        help="Tier-1 flow-weighted arterial O2 for regulation (0=legacy /3, "
                        "1=flow-weighted → fast deep UCO desaturation).")
    parser.add_argument("--g-chemo-brady", type=float, default=None,
                        help="C2 peripheral-chemoreflex bradycardia gain (0=off; ~6 → deep decel).")
    parser.add_argument("--chemo-thr", type=float, default=None,
                        help="C2 chemoreflex activation midpoint P_O2_a_chemo_n (mmHg; 8 for fw=1).")
    parser.add_argument("--seed", type=int, default=42,
                        help="noise seed (default 42)")
    parser.add_argument("--rmssd-window-s", type=float, default=180.0,
                        help="sliding RMSSD window (default 180 s = 3 min)")
    parser.add_argument("--backend", choices=["python", "numba"], default="python",
                        help="RHS backend (numba ≈ 5× faster after ~1-2 s JIT warmup)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    params = Parameters()
    if args.k_exh is not None:
        params.reg.k_exh = args.k_exh
    if args.k_rec is not None:
        params.reg.k_rec = args.k_rec
    if args.sigma is not None:
        params.reg.sigma_vagal = args.sigma
    if args.v_max_an is not None:
        params.met.V_max_an = args.v_max_an
    if args.ihrv_gain is not None:
        params.reg.ihrv_gain = args.ihrv_gain
    if args.arterial_o2_fw is not None:
        params.reg.arterial_o2_fw = args.arterial_o2_fw
    if args.g_chemo_brady is not None:
        params.reg.G_chemo_brady = args.g_chemo_brady
    if args.chemo_thr is not None:
        params.reg.P_O2_a_chemo_n = args.chemo_thr

    # 1:2.5 complete UCO — 60 s occlusion : 150 s recovery
    duration_s = args.duration_min * 60.0
    cycle = 60.0 + 150.0
    events = [
        OcclusionEvent(start_s=i * cycle, end_s=i * cycle + 60.0, pass_through_pct=0.0)
        for i in range(int(duration_s // cycle))
    ]
    scn = Scenario(
        name="probe_1to2p5_uco",
        duration_s=duration_s,
        occluder=Occluder(events=events, R_baseline=5.236, transition_s=0.5),
        params=params,
    )

    print(f"=== Probe: 1:2.5 UCO {args.duration_min} min, k_exh={params.reg.k_exh}, "
          f"k_rec={params.reg.k_rec}, sigma_vagal={params.reg.sigma_vagal}, "
          f"V_max_an={params.met.V_max_an}, ihrv_gain={params.reg.ihrv_gain}, "
          f"arterial_o2_fw={params.reg.arterial_o2_fw}, G_chemo_brady={params.reg.G_chemo_brady}, "
          f"chemo_thr={params.reg.P_O2_a_chemo_n}, seed={args.seed}", flush=True)
    partial_csv = out_dir / "probe_v2_4_uco.partial.csv"
    partial_rr_csv = out_dir / "probe_v2_4_uco_RR.partial.csv"
    backend = NumbaRHSBackend() if args.backend == "numba" else default_backend()
    print(f"=== backend: {args.backend}", flush=True)
    t0 = time.time()
    final = None
    last_print = 0.0
    for progress, partial in simulate_chunked(
        scn,
        chunk_s=60.0,
        sample_period_s=10.0,
        max_step=0.1,
        noise_seed=args.seed,
        detect_beats=True,
        backend=backend,
    ):
        final = partial
        elapsed = time.time() - t0
        # Interim CSV checkpoint after every chunk — lets us recover data if
        # the integrator stalls later (V2.4 vagal exhaustion can drive
        # pathological stiffness in late-stage UCO).
        t_part = partial.t
        pH_part = np.array([
            ph_from_hco3_pco2(h, pco2_from_co2(c, params.met), params.met)
            for h, c in zip(partial.series("HCO3_nc"), partial.series("CO2_nc"))
        ])
        pd.DataFrame({
            "t_s": t_part,
            "MABP_mmHg": partial.series("p_a_bar"),
            "pH": pH_part,
            "PCO2_mmHg": np.array([pco2_from_co2(c, params.met) for c in partial.series("CO2_nc")]),
            "LA_nc_mM": partial.series("LA_nc"),
            "HCO3_nc_mM": partial.series("HCO3_nc"),
            "O2_c": partial.series("O2_c"),
            "theta_vagal_exh": partial.series("theta_vagal_exh"),
        }).to_csv(partial_csv, index=False)
        # Beat-level RR checkpoint — partial.beat_times is cumulative across
        # chunks, so this captures the full run-so-far. Lets the HRV scorers
        # (roux_dth.py / ase_predict.py) consume a run that was killed mid-flight
        # (e.g. when late-stage stiffness sends wall-time past patience).
        if partial.beat_times.size > 1:
            bt = partial.beat_times
            pd.DataFrame({
                "beat_idx": np.arange(1, bt.size),
                "t_beat_s": bt[1:],
                "RR_ms": np.diff(bt) * 1000.0,
            }).to_csv(partial_rr_csv, index=False)
        if elapsed - last_print > 60.0:
            eta = elapsed * (1 - progress) / max(progress, 1e-6)
            theta_now = float(partial.series("theta_vagal_exh")[-1])
            print(f"  [{progress*100:5.1f}%] sim t={partial.t[-1]/60:.0f}min, "
                  f"elapsed {elapsed:.0f}s, ETA {eta:.0f}s, θ={theta_now:.4f}",
                  flush=True)
            last_print = elapsed
    wall = time.time() - t0
    print(f"  → wall {wall:.0f}s", flush=True)
    partial_csv.unlink(missing_ok=True)
    partial_rr_csv.unlink(missing_ok=True)

    r = final
    t = r.t
    pH = np.array([ph_from_hco3_pco2(h, pco2_from_co2(c, params.met), params.met)
                   for h, c in zip(r.series("HCO3_nc"), r.series("CO2_nc"))])
    PCO2 = np.array([pco2_from_co2(c, params.met) for c in r.series("CO2_nc")])
    BD = np.array([bd_from_hco3(h, ph) for h, ph in zip(r.series("HCO3_nc"), pH)])
    theta = r.series("theta_vagal_exh")
    MABP = r.series("p_a_bar")
    LA = r.series("LA_nc")
    O2_c = r.series("O2_c")

    # Sliding-window RMSSD on coarse grid (every 30 s)
    rmssd_centers = np.arange(args.rmssd_window_s / 2.0, duration_s, 30.0)
    rmssd_t = windowed_rmssd_ms(r.beat_times, rmssd_centers, args.rmssd_window_s)

    # Save coarse summary table at the 10 s sample grid
    df = pd.DataFrame({
        "t_s": t,
        "MABP_mmHg": MABP,
        "pH": pH,
        "PCO2_mmHg": PCO2,
        "BD_mEqL": BD,
        "LA_nc_mM": LA,
        "HCO3_nc_mM": r.series("HCO3_nc"),
        "O2_c": O2_c,
        "theta_vagal_exh": theta,
    })
    csv_path = out_dir / "probe_v2_4_uco.csv"
    df.to_csv(csv_path, index=False)

    # Beat-level RR
    if r.beat_times.size > 1:
        rr_df = pd.DataFrame({
            "beat_idx": np.arange(1, r.beat_times.size),
            "t_beat_s": r.beat_times[1:],
            "RR_ms": np.diff(r.beat_times) * 1000.0,
        })
        rr_df.to_csv(out_dir / "probe_v2_4_uco_RR.csv", index=False)

    # Plot
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    t_min = t / 60.0
    axes[0].plot(t_min, 60000.0 / (1000.0 * (params.reg.T_0 + r.series("DT_s") + r.series("DT_va")).clip(0.24, 1.5)),
                 lw=0.6, color="C0")
    axes[0].set_ylabel("FHR (bpm)")
    axes[0].axhline(140, color="grey", lw=0.4, ls="--")

    axes[1].plot(t_min, MABP, lw=0.6, color="C3")
    axes[1].set_ylabel("MABP (mmHg)")
    axes[1].axhline(50, color="grey", lw=0.4, ls="--")

    axes[2].plot(rmssd_centers / 60.0, rmssd_t, lw=0.7, color="C2")
    axes[2].set_ylabel(f"RMSSD ({args.rmssd_window_s/60:.0f} min, ms)")
    axes[2].axhspan(8, 15, color="orange", alpha=0.15, label="baseline range")
    axes[2].legend(fontsize=8, loc="upper right")

    axes[3].plot(t_min, theta, lw=0.8, color="C4")
    axes[3].set_ylabel("theta_vagal_exh")
    axes[3].axhline(0.1, color="red", lw=0.4, ls="--", label="signif. threshold")
    axes[3].set_xlabel("time (min)")
    axes[3].legend(fontsize=8, loc="upper left")

    fig.suptitle(
        f"V2.4 probe — 1:2.5 UCO, {args.duration_min} min, "
        f"k_exh={params.reg.k_exh}, σ={params.reg.sigma_vagal}, seed={args.seed}"
    )
    fig.tight_layout()
    png_path = out_dir / "probe_v2_4_uco.png"
    fig.savefig(png_path, dpi=120)
    print(f"wrote {csv_path}, {png_path}")

    # Quick analytics
    theta_max = float(np.max(theta))
    crosses = np.where(theta > 0.1)[0]
    cross_min = (t[crosses[0]] / 60.0) if crosses.size else None
    rmssd_finite = rmssd_t[~np.isnan(rmssd_t)]
    rmssd_max = float(np.nanmax(rmssd_t)) if rmssd_finite.size else float("nan")
    rmssd_end = float(rmssd_t[-1]) if not np.isnan(rmssd_t[-1]) else float("nan")
    MABP_min = float(np.min(MABP))
    pH_end = float(pH[-1])

    print(
        f"\n=== Summary (sim {args.duration_min} min wall {wall:.0f} s) ===\n"
        f"  theta_vagal_exh max = {theta_max:.4f}  "
        f"(crosses 0.1 at t = {cross_min:.1f} min)" if crosses.size else
        f"  theta_vagal_exh max = {theta_max:.4f}  (never crosses 0.1)"
    )
    print(f"  RMSSD max = {rmssd_max:.1f} ms, end = {rmssd_end:.1f} ms")
    print(f"  MABP min = {MABP_min:.1f} mmHg")
    print(f"  pH end = {pH_end:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
