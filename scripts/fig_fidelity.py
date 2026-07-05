"""Manuscript Figure 4 — sampling-fidelity biomarker selection.

Re-plots the sampling-fidelity sweep (scripts/run_fidelity_sweep.py::fidelity_sweep)
from its output CSV at publication resolution. No simulation is run here — first
generate the data with `python scripts/run_fidelity_sweep.py`, which writes
output_fidelity/fidelity_sweep.csv.

Shows deceleration-area (robust) vs RMSSD (corrupted at low f_s) retention as a
percentage of the beat-resolved (native) value across monitor sampling rates.
CTG Doppler ~4 Hz; fetal ECG = beat-resolved.

Usage:  python scripts/fig_fidelity.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SRC = Path("output_fidelity/fidelity_sweep.csv")
OUT = Path("figures/fig4_fidelity.png")


def main() -> int:
    df = pd.read_csv(SRC).sort_values("sampling_hz")
    fs = df["sampling_hz"].values
    da = df["DA_pct_of_native"].values
    rmssd = df["RMSSD_pct_of_native"].values

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axhline(100, color="grey", lw=0.8, ls="-", zorder=1)
    ax.axhspan(90, 110, color="grey", alpha=0.10, zorder=0, label="±10% of native")
    ax.plot(fs, da, "o-", color="#2a7d34", lw=2.2, ms=7,
            label="Deceleration area (morphological)")
    ax.plot(fs, rmssd, "s--", color="#c0392b", lw=2.2, ms=7,
            label="RMSSD (beat-to-beat)")

    # Place the two regime labels relative to the data range so they stay on-canvas
    # regardless of the RMSSD inflation magnitude.
    y_top = max(rmssd.max(), da.max())
    ax.axvline(4.0, color="#2c3e50", ls=":", lw=1.0)
    ax.annotate("CTG Doppler\n(~4 Hz)", xy=(4.0, 0.88 * y_top), xytext=(5.2, 0.88 * y_top),
                fontsize=8, color="#2c3e50", va="center")
    ax.annotate("fetal ECG\n(beat-resolved)", xy=(250, 0.30 * y_top), xytext=(70, 0.55 * y_top),
                fontsize=8, color="#2c3e50", va="center")

    ax.set_xscale("log")
    ax.set_xticks(fs)
    ax.set_xticklabels([f"{int(v)}" for v in fs])
    ax.set_xlabel("Monitor sampling rate $f_s$ (Hz)")
    ax.set_ylabel("Biomarker value (% of beat-resolved native)")
    ax.set_title("Sampling fidelity selects the biomarker")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.grid(True, which="both", alpha=0.2)

    # annotate the two extremes
    ax.annotate(f"{rmssd[0]:.0f}%", xy=(fs[0], rmssd[0]), xytext=(fs[0]*1.15, rmssd[0]),
                fontsize=8, color="#c0392b", va="center")
    ax.annotate(f"{da[0]:.0f}%", xy=(fs[0], da[0]), xytext=(fs[0]*1.15, da[0]+60),
                fontsize=8, color="#2a7d34", va="center")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"wrote {OUT}")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
