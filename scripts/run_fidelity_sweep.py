"""Sampling-fidelity sweep (paper Figure 4): deceleration-area vs RMSSD retention.

Runs one 1:2.5-UCO decompensation simulation, then quantizes beat times / FHR to a
range of monitor sampling rates f_s and measures how each biomarker degrades relative
to its beat-resolved (native) value. A morphological deceleration-area biomarker is
robust to low f_s (CTG-deployable); RMSSD is corrupted by timing quantization at low
f_s and needs fetal-ECG-grade sampling.

Usage:  python scripts/run_fidelity_sweep.py [--duration-min 150] [--out output_fidelity]
Then plot with scripts/fig_fidelity.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from labor_sim.parameters import apply_decompensation
from labor_sim.plotting import compute_fhr_bpm
from labor_sim.rhs_backend import NumbaRHSBackend
from labor_sim.scenarios import load_scenario
from labor_sim.simulate import simulate

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "uco_1to2p5_complete.yaml"
DECEL_BPM = 10.0          # FHR deflection below baseline counted into deceleration area
F_S_GRID = (4.0, 8.0, 16.0, 32.0, 128.0, 250.0)   # CTG Doppler (~4 Hz) → fetal-ECG grade


def _decel_area(fhr: np.ndarray, t_s: np.ndarray, base: float) -> float:
    """Total deceleration area (bpm·s) below baseline − DECEL_BPM."""
    dt = float(np.median(np.diff(t_s)))
    deficit = np.maximum(0.0, base - fhr - DECEL_BPM)
    return float(np.sum(deficit) * dt)


def _rmssd_ms(rr_ms: np.ndarray) -> float:
    if rr_ms.size < 3:
        return float("nan")
    return float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))


def fidelity_sweep(r, params, out: Path) -> pd.DataFrame:
    """Quantize R-peak times / FHR to each f_s; report DA and RMSSD as % of native."""
    beats = np.asarray(r.beat_times if getattr(r, "beat_times", None) is not None else [])
    fhr = compute_fhr_bpm(r, params)
    t_s = r.t
    base = float(np.mean(fhr[t_s <= 600.0]))         # baseline FHR (first 10 min)
    da_native = _decel_area(fhr, t_s, base)
    rmssd_native = _rmssd_ms(np.diff(beats) * 1000.0 if beats.size > 3 else np.array([]))
    rows = []
    for fs in F_S_GRID:
        # RMSSD on beat times quantized to a 1/fs grid (monitor sampling-rate jitter).
        if beats.size > 3:
            q = np.round(beats * fs) / fs
            rmssd_q = _rmssd_ms(np.diff(q) * 1000.0)
        else:
            rmssd_q = float("nan")
        # Deceleration area on FHR resampled to the fs grid (morphological, low-rate robust).
        n = max(2, int((t_s[-1] - t_s[0]) * fs))
        tg = np.linspace(t_s[0], t_s[-1], n)
        da_q = _decel_area(np.interp(tg, t_s, fhr), tg, base)
        rows.append(dict(
            sampling_hz=fs,
            RMSSD_ms=round(rmssd_q, 2),
            RMSSD_pct_of_native=round(100 * rmssd_q / rmssd_native, 0) if rmssd_native else np.nan,
            decel_area=round(da_q, 0),
            DA_pct_of_native=round(100 * da_q / da_native, 0) if da_native else np.nan,
        ))
    df = pd.DataFrame(rows)
    df.to_csv(out / "fidelity_sweep.csv", index=False)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-min", type=float, default=150.0)
    ap.add_argument("--out", default="output_fidelity")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    scn = load_scenario(CONFIG)
    scn.duration_s = args.duration_min * 60.0
    apply_decompensation(scn.params)          # CV1b cumulative-hypoxia decompensation reserve
    scn.params.met.V_max_an = 0.2             # aggressive anaerobic → clear acidemia + decels
    t_eval = np.arange(0.0, scn.duration_s, 2.0)
    r = simulate(scenario=scn, t_eval=t_eval, max_step=0.2, backend=NumbaRHSBackend(),
                 rtol=1e-4, atol=1e-6, detect_beats=True, noise_seed=args.seed)

    df = fidelity_sweep(r, scn.params, out)
    print(df.to_string(index=False))
    print(f"wrote {out / 'fidelity_sweep.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
