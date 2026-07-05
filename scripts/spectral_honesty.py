"""Spectral honesty of the synthesized RR — is it physiologically banded or just OU?

Question (roadmap / [[spectral-validation-plan]]): is the model's beat-to-beat RR spectrally
honest — does it carry the fetal HRV band structure (Signorini/Magenes LF/MF/HF) — or is it
merely RMSSD-amplitude-matched broadband noise? Discriminating test: compute the RR power
spectrum (Welch on the evenly-resampled tachogram) for a stationary baseline run under three
conditions and see WHAT produces any spectral structure:
  * full      — iHRV (coupled-clock AR(2)) ON + vagal OU noise ON (defaults)
  * ihrv_off  — ihrv_gain=0 (vagal OU only)  → pure Ornstein-Uhlenbeck → Lorentzian/flat
  * vagal_off — sigma_vagal=0 (iHRV only)    → the intrinsic-clock contribution alone

Fetal bands (Hz): LF 0.04–0.15, MF 0.15–0.50, HF 0.50–1.00 (HF = breathing RSA, A_resp).
Reports band powers + spectral peakedness (flat ≈ OU; peaked = structured).

Usage:  python scripts/spectral_honesty.py [--duration-min 30]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from labor_sim.rhs_backend import NumbaRHSBackend
from labor_sim.scenarios import load_scenario
from labor_sim.simulate import simulate

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
FS = 4.0  # Hz — tachogram resample rate (also the CTG ceiling, deliberately)
BANDS = {"VLF": (0.0, 0.04), "LF": (0.04, 0.15), "MF": (0.15, 0.50), "HF": (0.50, 1.00)}


def rr_psd(beat_times, rr_ms):
    """Welch PSD of the RR tachogram resampled to FS Hz."""
    bt = beat_times[1:]  # rr_ms[i] spans beat i→i+1
    t = np.arange(bt[0], bt[-1], 1.0 / FS)
    x = np.interp(t, bt, rr_ms)
    x = x - x.mean()
    nperseg = min(len(x), int(256 * FS))  # ~256 s segments → ~0.004 Hz resolution
    f, p = welch(x, fs=FS, nperseg=nperseg, detrend="linear")
    return f, p


def run(label, ihrv_gain, sigma_vagal, duration_min):
    scn = load_scenario(CONFIG_DIR / "baseline.yaml")
    scn.duration_s = duration_min * 60.0
    scn.params.reg.ihrv_gain = ihrv_gain
    scn.params.reg.sigma_vagal = sigma_vagal
    t_eval = np.arange(0.0, scn.duration_s, 0.25)
    r = simulate(scenario=scn, t_eval=t_eval, max_step=0.2, backend=NumbaRHSBackend(),
                 rtol=1e-4, atol=1e-6, detect_beats=True, noise_seed=1)
    rr = r.rr_ms
    if rr.size < 50:
        return dict(condition=label, beats=int(rr.size), note="too few beats")
    f, p = rr_psd(r.beat_times, rr)
    out = dict(condition=label, beats=int(rr.size), RMSSD_ms=round(float(np.sqrt(np.mean(np.diff(rr) ** 2))), 2))
    tot = np.trapezoid(p, f) or 1e-12
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        out[name + "_pct"] = round(100.0 * np.trapezoid(p[m], f[m]) / tot, 1)
    # peakedness: max band-power-density / mean (flat OU ≈ low; a resonance = high)
    band = (f >= 0.04) & (f <= 1.0)
    out["peakedness"] = round(float(p[band].max() / (p[band].mean() + 1e-12)), 1)
    out["_f"], out["_p"] = f, p
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-min", type=float, default=30.0)
    args = ap.parse_args()
    d = args.duration_min
    rows = [run("full (iHRV+OU)", 1.0, 0.65, d),
            run("ihrv_off (OU only)", 0.0, 0.65, d),
            run("vagal_off (iHRV only)", 1.0, 0.0, d)]
    for r in rows:
        print(f"   → { {k: v for k, v in r.items() if not k.startswith('_')} }", flush=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    out = Path("output_spectral"); out.mkdir(exist_ok=True)
    df.to_csv(out / "spectral_honesty.csv", index=False)
    print("\n================ RR spectral honesty (baseline) ================")
    print(df.to_string(index=False))
    print("\nFlat/Lorentzian (low peakedness, power piling in VLF/LF) ⇒ OU-amplitude-matched.")
    print("Banded structure (peakedness, MF/HF content) beyond OU ⇒ spectrally honest (iHRV).")

    # ---- Manuscript Figure 2: PSD overlay + band-power bars -------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    band_colors = {"VLF": "#d5d8dc", "LF": "#aed6f1", "MF": "#f9e79f", "HF": "#f5b7b1"}
    line_colors = {"full (iHRV+OU)": "#1b4f72",
                   "ihrv_off (OU only)": "#c0392b",
                   "vagal_off (iHRV only)": "#229954"}
    fig, (axP, axB) = plt.subplots(1, 2, figsize=(10.0, 4.2),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    for name, (lo, hi) in BANDS.items():
        axP.axvspan(max(lo, 1e-3), hi, color=band_colors[name], alpha=0.5, zorder=0)
        axP.text((max(lo, 1e-3) * hi) ** 0.5, 1.4, name, ha="center", va="top",
                 fontsize=8, color="#555")
    for r in rows:
        if "_f" not in r:
            continue
        f, p = r["_f"], r["_p"]
        m = (f >= 0.01) & (f <= 2.0)
        axP.semilogy(f[m], p[m] / (p[m].max() + 1e-12),
                     color=line_colors.get(r["condition"], "k"), lw=1.6,
                     label=r["condition"])
    axP.set_xlim(0, 1.0)
    axP.set_ylim(1e-4, 2)
    axP.set_xlabel("frequency (Hz)")
    axP.set_ylabel("normalized RR power (log)")
    axP.set_title("A  RR power spectrum — injected vs intrinsic", fontsize=10, loc="left")
    axP.legend(fontsize=7.5, loc="upper right")

    band_names = ["LF", "MF", "HF"]
    conds = [r for r in rows if "_f" in r]
    x = np.arange(len(band_names))
    w = 0.8 / max(1, len(conds))
    for i, r in enumerate(conds):
        vals = [r.get(b + "_pct", 0.0) for b in band_names]
        axB.bar(x + i * w, vals, width=w, color=line_colors.get(r["condition"], "k"),
                label=r["condition"])
    axB.set_xticks(x + w * (len(conds) - 1) / 2)
    axB.set_xticklabels(band_names)
    axB.set_ylabel("band power (% of total)")
    axB.set_title("B  Fetal-band power\n(Signorini/Magenes bands)", fontsize=10, loc="left")
    axB.legend(fontsize=7)

    fig.suptitle("The model's HRV is injected, not emergent", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    figpath = Path("figures/fig2_spectral.png")
    figpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figpath, dpi=300)
    print(f"wrote {figpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
