"""Manuscript Figure 1 — HRV amplitude can be a beat-detector artifact.

Summarizes the documented phase-accumulator reanalysis (Results 3.1; sources
V2.8_HRV_findings.md and the progress report). This figure is a quantitative summary
of already-computed values, not a fresh simulation:

  * A naive detector that reconstructs cardiac phase as (t mod T) from a time-varying
    period produced 94.5% SPURIOUS beats on a 100-min UCO run.
  * Baseline RMSSD an earlier build had targeted as "physiologic" (~8.5 ms) collapsed
    to ~0.04 ms under correct phase-accumulator detection — the amplitude was the
    detector's own jitter; a single 6 s vagal effector had low-passed the injected
    noise away.
  * Restoring physiologic variability required the explicit fast/slow vagal split and
    recalibration -> baseline RMSSD ~9.5 ms.

Usage:  python scripts/fig_beatdetector.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("figures/fig1_beatdetector.png")


def main() -> int:
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.0, 4.0),
                                   gridspec_kw={"width_ratios": [1, 1.4]})

    # Panel A — spurious-beat fraction of the naive detector (100-min UCO run)
    axL.bar(["naive\n(t mod T)", "phase\naccumulator"], [94.5, 0.0],
            color=["#c0392b", "#2a7d34"], width=0.6)
    axL.set_ylabel("spurious beats (% of detected)")
    axL.set_ylim(0, 100)
    axL.set_title("A  Beat-detection error\n(100-min UCO run)", fontsize=10, loc="left")
    axL.text(0, 96, "94.5%", ha="center", va="bottom", fontsize=9, color="#c0392b")
    axL.text(1, 2, "≈0", ha="center", va="bottom", fontsize=9, color="#2a7d34")

    # Panel B — baseline RMSSD under three analysis conditions (log scale)
    labels = ["naive detector\n(apparent)", "phase accumulator\n(artifact removed)",
              "+ fast/slow vagal\nsplit (restored)"]
    vals = [8.5, 0.04, 9.5]
    colors = ["#c0392b", "#7f8c8d", "#2a7d34"]
    x = np.arange(len(vals))
    axR.bar(x, vals, color=colors, width=0.6)
    axR.set_yscale("log")
    axR.set_ylim(0.01, 30)
    axR.set_xticks(x)
    axR.set_xticklabels(labels, fontsize=8)
    axR.set_ylabel("baseline RMSSD (ms, log scale)")
    axR.set_title("B  HRV amplitude is a property of the detector",
                  fontsize=10, loc="left")
    for xi, v in zip(x, vals):
        axR.text(xi, v * 1.15, f"{v:g} ms", ha="center", va="bottom", fontsize=8)
    axR.axhspan(8, 20, color="#2a7d34", alpha=0.08)  # physiologic band

    fig.suptitle("HRV amplitude in an autonomic-loop model can be numerical",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
