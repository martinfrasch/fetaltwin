"""Occluder model — time-varying umbilical resistance R_um(t).

The occluder mechanically compresses the umbilical cord, raising the
arterial-umbilical resistance `R_um_a` toward an effective infinity during
occlusion. Between occlusion windows, resistance returns to its Table 1
baseline (5.236 mmHg·s/ml).

Transitions are smoothed with a `tanh` ramp over ~0.5 s to keep the stiff
BDF integrator stable across the discontinuity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# Effective "fully occluded" resistance: large enough that flow ≈ 0 yet
# finite to keep solver well-behaved. ~3 orders of magnitude above baseline.
R_OCCLUDED_FULL: float = 1.0e4


@dataclass
class OcclusionEvent:
    """One occlusion pulse: start, end (s), and degree.

    `pass_through_pct ∈ [0, 100]`: 0 = full occlusion (R → R_OCCLUDED_FULL),
    100 = no occlusion (R = R_baseline). Values in between scale the resistance
    so that effective flow at fixed ΔP is proportional to pass_through_pct.
    """

    start_s: float
    end_s: float
    pass_through_pct: float = 0.0


def _resistance_for_pct(R_baseline: float, pass_through_pct: float) -> float:
    """Map pass_through_pct to an effective R_um value."""
    pct = max(min(pass_through_pct, 100.0), 0.0)
    if pct <= 1e-6:
        return R_OCCLUDED_FULL
    # Conservation: q = ΔP / R, scaling q ∝ pct/100 → R = R_baseline * 100/pct
    return R_baseline * (100.0 / pct)


@dataclass
class Occluder:
    """Compiled time-varying umbilical-resistance source."""

    events: list[OcclusionEvent] = field(default_factory=list)
    R_baseline: float = 5.236       # mmHg·s/ml — from Table 1
    transition_s: float = 0.5       # tanh ramp width

    def R_um(self, t: float) -> float:
        """Compute the effective `R_um_a` at time t, with smoothed transitions."""
        R = self.R_baseline
        for ev in self.events:
            R_target = _resistance_for_pct(self.R_baseline, ev.pass_through_pct)
            # Smooth in: 0 → 1 around start; smooth out: 1 → 0 around end
            ramp_in = 0.5 * (1.0 + np.tanh((t - ev.start_s) / self.transition_s))
            ramp_out = 0.5 * (1.0 - np.tanh((t - ev.end_s) / self.transition_s))
            window = ramp_in * ramp_out
            R = R + window * (R_target - R)
        return float(R)

    # Convenience builders ------------------------------------------------

    @classmethod
    def from_pattern(
        cls,
        *,
        segments: list[dict],
        R_baseline: float = 5.236,
        transition_s: float = 0.5,
    ) -> "Occluder":
        """Build occluder events from a high-level segment description.

        Each segment dict has keys:
            start_min: int
            end_min:   int
            pattern:   { occlusion_s, recovery_s, pass_through_pct }

        Within `[start_min, end_min)` the occluder fires once every
        `(occlusion_s + recovery_s)` seconds with the given degree.
        """
        events: list[OcclusionEvent] = []
        for seg in segments:
            start_s = seg["start_min"] * 60.0
            end_s = seg["end_min"] * 60.0
            patt = seg["pattern"]
            occ_s = float(patt["occlusion_s"])
            rec_s = float(patt["recovery_s"])
            pct = float(patt.get("pass_through_pct", 0.0))
            cycle = occ_s + rec_s
            t_event = start_s
            while t_event + occ_s <= end_s + 1e-6:
                events.append(
                    OcclusionEvent(
                        start_s=t_event,
                        end_s=t_event + occ_s,
                        pass_through_pct=pct,
                    )
                )
                t_event += cycle
        return cls(events=events, R_baseline=R_baseline, transition_s=transition_s)

    @classmethod
    def from_progression(
        cls,
        *,
        duration_min: float,
        seed: int = 0,
        R_baseline: float = 5.236,
        transition_s: float = 0.5,
        interval_s_start: float = 300.0,   # latent: ~5 min between contractions
        interval_s_end: float = 150.0,     # second stage: ~2.5 min
        occ_s_start: float = 40.0,         # early: short compressions
        occ_s_end: float = 70.0,           # late: long compressions
        pct_start: float = 60.0,           # early: partial (60% pass-through)
        pct_end: float = 0.0,              # late: complete occlusion
        jitter: float = 0.25,              # bounded per-event variability (±frac of trend)
    ) -> "Occluder":
        """Realistic labour UCO: a deterministic progression vector + bounded jitter.

        Human labour is irregular at the event level but NOT stochastic — it advances
        through stages with a structured intensification (contractions shorten their
        interval and lengthen, cord compression becomes more complete). This builds that
        progression as a linear ramp in (interval, occlusion duration, pass-through degree)
        over the run, with bounded per-event jitter superimposed (the irregularity, not the
        trend). Seedable: same `seed` → same labour. Not for byte-exact paper
        reproduction — for testing/discovering decompensation sentinels under realism.
        """
        rng = np.random.default_rng(seed)
        duration_s = duration_min * 60.0
        events: list[OcclusionEvent] = []
        t = 0.0
        while t < duration_s:
            f = t / duration_s  # progression fraction 0 → 1
            interval = interval_s_start + (interval_s_end - interval_s_start) * f
            occ_s = occ_s_start + (occ_s_end - occ_s_start) * f
            pct = pct_start + (pct_end - pct_start) * f
            # bounded jitter (uniform ±jitter on interval/duration; additive on degree)
            interval *= 1.0 + jitter * (2.0 * rng.random() - 1.0)
            occ_s *= 1.0 + jitter * (2.0 * rng.random() - 1.0)
            pct = min(max(pct + jitter * 100.0 * (2.0 * rng.random() - 1.0), 0.0), 100.0)
            occ_s = max(occ_s, 20.0)
            interval = max(interval, occ_s + 30.0)   # ensure some recovery between events
            if t + occ_s > duration_s:
                break
            events.append(OcclusionEvent(start_s=t, end_s=t + occ_s, pass_through_pct=pct))
            t += interval
        return cls(events=events, R_baseline=R_baseline, transition_s=transition_s)

    def event_count(self) -> int:
        return len(self.events)

    def total_occluded_seconds(self) -> float:
        return sum(ev.end_s - ev.start_s for ev in self.events)
