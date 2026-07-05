"""Wizard tab for streamlit_app.py — UCO scenario/pattern builder (illustrative).

Wired into streamlit_app.py as the "Wizard" tab.

Two sub-modes:

1. **Stencils** — pre-named illustrative patterns (Healthy baseline, Stage 1
   labour, Stage 2 pushing, Difficult descent, Tachysystole emergency, plus
   the two Wang 2015 paper scenarios). Optional severity slider tunes the
   selected stencil.

2. **Per-hour intensity sliders** — for each of N hours, pick an intensity
   level None/Mild/Moderate/Severe/Continuous that maps to a preset
   (occlusion_s, recovery_s, pass_through_pct) triple.

Both modes feed a `Occluder` preview that is rendered live as the user adjusts
inputs, and both produce the same `segments` structure the existing Form/YAML
tabs use, so the downstream simulation pipeline is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from labor_sim.occluder import Occluder


# --------------------------------------------------------------------------- #
# Intensity-level → UCO pattern mapping
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class IntensityLevel:
    label: str
    occlusion_s: float
    recovery_s: float
    pass_through_pct: float
    note: str   # short description


# Each level applies to one whole hour. The pattern fires repeatedly within
# the hour. `pass_through_pct = 100` (or `occlusion_s = 0`) means "no UCO".
INTENSITY_LEVELS: dict[int, IntensityLevel] = {
    0: IntensityLevel(
        "None", 0.0, 60.0, 100.0,
        "No occlusions this hour — quiet uterus.",
    ),
    1: IntensityLevel(
        "Mild", 60.0, 300.0, 50.0,
        "Early labour: 1 contraction every ~6 min, 50 % cord pass-through.",
    ),
    2: IntensityLevel(
        "Moderate", 60.0, 150.0, 25.0,
        "Active labour: 1 every 3.5 min, partial occlusion to 25 %.",
    ),
    3: IntensityLevel(
        "Severe", 60.0, 150.0, 0.0,
        "Distressed descent: 1 every 3.5 min, complete UCO each time.",
    ),
    4: IntensityLevel(
        # Implemented as a single hour-long event with low pass-through —
        # represents sustained partial occlusion (e.g., cord compression
        # under tachysystole that does not fully release between contractions).
        "Continuous", 3600.0, 0.0, 25.0,
        "Tachysystole emergency: sustained partial occlusion through the hour.",
    ),
}


# --------------------------------------------------------------------------- #
# Stencils — named illustrative patterns
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Stencil:
    name: str
    description: str
    levels_by_hour: tuple[int, ...]   # one int per hour, indexing INTENSITY_LEVELS
    severity_tunable: bool = True


STENCILS: list[Stencil] = [
    Stencil(
        "Healthy baseline",
        "No occlusions for the whole simulation. Use this for control runs.",
        (0, 0, 0, 0),
        severity_tunable=False,
    ),
    Stencil(
        "Stage 1 labour (early)",
        "Mild, evenly-spaced contractions throughout. Reasonable model for "
        "the latent / early-active phase before significant descent.",
        (1, 1, 1, 1),
    ),
    Stencil(
        "Stage 2 pushing",
        "Moderate, frequent UCOs intensifying through the run as the fetus "
        "descends. Common pattern at the perineum.",
        (1, 2, 2, 3),
    ),
    Stencil(
        "Difficult descent",
        "Sustained moderate UCOs with severe phases — used to model arrested "
        "descent / second-stage struggle.",
        (2, 2, 3, 3),
    ),
    Stencil(
        "Tachysystole emergency",
        "Frequent severe UCOs progressing to continuous compression. The "
        "scenario where intervention is typically considered.",
        (2, 3, 4, 4),
    ),
    Stencil(
        "Wang 1:2.5 (paper Fig 4 left, approx.)",
        "Approximation of Wang et al. 2015 Fig 4 left panel using the wizard's "
        "intensity grid. **For exact paper reproduction, use the "
        "`uco_1to2p5_complete` preset in the sidebar.**",
        (3, 3, 3, 3),
        severity_tunable=False,
    ),
    Stencil(
        "Wang 1:5 (paper Fig 4 right, approx.)",
        "Approximation of Wang et al. 2015 Fig 4 right panel. **For exact "
        "paper reproduction, use the `uco_1to5_complete` preset in the sidebar** "
        "— that preset uses complete UCO at the 1:5 frequency, which the wizard's "
        "intensity grid does not directly express.",
        (1, 1, 1, 1),
        severity_tunable=False,
    ),
]


# --------------------------------------------------------------------------- #
# Segment generation
# --------------------------------------------------------------------------- #


def levels_to_segments(levels: list[int]) -> list[dict]:
    """Translate per-hour intensity levels into the `segments` structure.

    Each level becomes one segment covering its hour. Level 0 (None) emits
    nothing. Pattern values come from `INTENSITY_LEVELS`.
    """
    segments = []
    for hour_idx, lvl in enumerate(levels):
        level = INTENSITY_LEVELS.get(lvl)
        if level is None or lvl == 0:
            continue
        # Skip "no UCO" by checking pass_through_pct == 100
        if level.pass_through_pct >= 100.0:
            continue
        segments.append(
            {
                "start_min": hour_idx * 60.0,
                "end_min": (hour_idx + 1) * 60.0,
                "pattern": {
                    "occlusion_s": float(level.occlusion_s),
                    "recovery_s": float(level.recovery_s),
                    "pass_through_pct": float(level.pass_through_pct),
                },
            }
        )
    return segments


def stencil_to_levels(stencil: Stencil, severity_modifier: float = 50.0) -> list[int]:
    """Apply a severity-modifier (0-100) to a stencil's hourly levels.

    Modifier 50 = no change. Below 50 reduces severity (shifts levels toward 0),
    above 50 increases severity (shifts toward 4). Saturates at 0 and 4.
    """
    if not stencil.severity_tunable or severity_modifier == 50.0:
        return list(stencil.levels_by_hour)
    # Shift in unit of "intensity steps". 0 → -2 steps, 100 → +2 steps.
    shift = round((severity_modifier - 50.0) / 25.0)
    return [max(0, min(4, lvl + shift)) for lvl in stencil.levels_by_hour]


def segments_to_form_dataframe(segments: list[dict]) -> pd.DataFrame:
    """Convert wizard segments to the DataFrame shape used by the Table tab."""
    if not segments:
        # Streamlit data_editor needs at least one row to render the schema.
        return pd.DataFrame(
            [
                {
                    "start_min": 0.0,
                    "end_min": 0.0,
                    "occlusion_s": 60.0,
                    "recovery_s": 150.0,
                    "pass_through_pct": 0.0,
                }
            ]
        )
    rows = [
        {
            "start_min": float(s["start_min"]),
            "end_min": float(s["end_min"]),
            "occlusion_s": float(s["pattern"]["occlusion_s"]),
            "recovery_s": float(s["pattern"]["recovery_s"]),
            "pass_through_pct": float(s["pattern"]["pass_through_pct"]),
        }
        for s in segments
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Preview rendering
# --------------------------------------------------------------------------- #


def build_preview_figure(segments: list[dict], duration_min: float) -> go.Figure:
    """Sample R_um(t) over the full duration and render as % pass-through.

    The same visualisation used in the dashboard's bottom-left panel; here it
    is a stand-alone preview that updates live as wizard inputs change.
    """
    occluder = Occluder.from_pattern(segments=segments)
    duration_s = duration_min * 60.0
    # Sample at 1 s for a smooth step function.
    t_s = np.arange(0.0, duration_s + 1.0, 1.0)
    R = np.array([occluder.R_um(t) for t in t_s])
    pct = 100.0 * occluder.R_baseline / np.maximum(R, occluder.R_baseline)
    t_min = t_s / 60.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_min,
            y=pct,
            mode="lines",
            line_color="#444",
            fill="tozeroy",
            fillcolor="rgba(64,64,64,0.25)",
            name="cord pass-through",
        )
    )
    # Hour markers
    for h in range(1, int(duration_min // 60) + 1):
        fig.add_vline(
            x=float(h * 60),
            line=dict(color="rgba(0,0,0,0.15)", width=1, dash="dot"),
        )
    fig.update_yaxes(title_text="Cord pass-through (%)", range=[-5, 110])
    fig.update_xaxes(title_text="time (min)")
    fig.update_layout(
        height=240,
        margin=dict(l=40, r=20, t=20, b=40),
        showlegend=False,
    )
    return fig


# --------------------------------------------------------------------------- #
# Tab renderer
# --------------------------------------------------------------------------- #


def render_wizard_tab(
    *,
    disabled: bool,
    on_apply: Callable[[list[dict], float], None],
) -> None:
    """Render the wizard tab.

    Parameters
    ----------
    disabled : bool
        Mirrors the running-state lock used by the rest of the app.
    on_apply : callable(segments, duration_min)
        Invoked when the user clicks "Apply to scenario". Caller is expected
        to update its session state (form_state.segments_df,
        form_state.duration_min) and trigger a rerun.
    """

    mode = st.radio(
        "Builder mode",
        ["📋 Stencils (one-click illustrative patterns)", "🎚️ Per-hour intensity sliders"],
        horizontal=True,
        disabled=disabled,
        label_visibility="collapsed",
        key="wizard_mode",
    )

    # Default duration: 4 hours (matches paper); user can adjust.
    duration_hours = st.number_input(
        "Total duration (hours)",
        min_value=1,
        max_value=8,
        value=4,
        step=1,
        disabled=disabled,
        key="wizard_hours",
        help="Number of hourly slots. The wizard always produces hour-aligned segments.",
    )

    if "Stencils" in mode:
        # ---- Stencil mode ----
        st.markdown("**Pick an illustrative pattern** — each one fills in plausible "
                    "intensities for each hour. Use the severity slider to nudge "
                    "the chosen stencil mild-er or sever-er.")
        stencil_names = [s.name for s in STENCILS]
        chosen = st.selectbox(
            "Pattern", stencil_names, index=2,  # default: Stage 2 pushing
            disabled=disabled, key="wizard_stencil_pick",
        )
        stencil = next(s for s in STENCILS if s.name == chosen)
        st.caption(stencil.description)

        if stencil.severity_tunable:
            severity = st.slider(
                "Severity modifier",
                min_value=0, max_value=100, value=50, step=25,
                disabled=disabled,
                help="50 = stencil's default intensities. Lower = milder; higher = more severe.",
                key="wizard_severity",
            )
        else:
            severity = 50.0

        levels = stencil_to_levels(stencil, severity_modifier=severity)
        # Pad / truncate to chosen duration
        if len(levels) < duration_hours:
            levels = list(levels) + [0] * (duration_hours - len(levels))
        elif len(levels) > duration_hours:
            levels = list(levels[:duration_hours])

    else:
        # ---- Per-hour slider mode ----
        st.markdown(
            "**Set an intensity for each hour.** Each level maps to a preset "
            "(contraction frequency, severity) pair as shown in the legend below."
        )
        with st.expander("Legend — what does each intensity mean?", expanded=False):
            for lvl in range(5):
                level = INTENSITY_LEVELS[lvl]
                st.markdown(f"**{lvl} — {level.label}**: {level.note}")

        # Render N sliders horizontally
        cols = st.columns(int(duration_hours))
        levels = []
        for i in range(int(duration_hours)):
            with cols[i]:
                lvl = st.select_slider(
                    f"Hour {i+1}",
                    options=[0, 1, 2, 3, 4],
                    value=0,
                    format_func=lambda x: INTENSITY_LEVELS[x].label,
                    disabled=disabled,
                    key=f"wizard_lvl_{i}",
                )
                levels.append(int(lvl))

    # ---- Compile and preview ----
    segments = levels_to_segments(levels)

    st.markdown("---")
    st.markdown(
        f"**Preview** — {len(segments)} hourly window(s) → "
        f"{Occluder.from_pattern(segments=segments).event_count()} individual UCO events."
    )
    fig = build_preview_figure(segments, duration_min=int(duration_hours) * 60)
    st.plotly_chart(fig, use_container_width=True)

    apply_clicked = st.button(
        "✅ Apply to scenario",
        type="primary",
        disabled=disabled,
        use_container_width=True,
        key="wizard_apply",
    )
    if apply_clicked:
        on_apply(segments, float(duration_hours) * 60.0)
