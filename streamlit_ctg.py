"""CTG playback tab — fetal-monitor strip animation.

Plays back a completed simulation's FHR/MABP/UCO trace as a scrolling
strip-chart, the way clinicians see data in L&D rooms. Uses Plotly frames +
built-in play/pause/slider so no Streamlit-side animation loop is needed.

Drop-in entry point: `render_ctg_tab(df, scenario)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from labor_sim.scenarios import Scenario, load_scenario


# --------------------------------------------------------------------------- #
# Frame construction
# --------------------------------------------------------------------------- #


@dataclass
class _PlaybackConfig:
    window_min: float                # visible window width (minutes)
    advance_min: float               # frame stride (minutes of sim time per frame)
    frame_ms: int                    # ms between frames in the animation
    show_pH: bool
    show_lactate: bool


def _build_uco_series(scenario: Scenario, t_s: np.ndarray) -> np.ndarray:
    """Cord pass-through % over time — 100 = open, 0 = full UCO."""
    R = np.array([scenario.occluder.R_um(t) for t in t_s])
    R_base = float(scenario.occluder.R_baseline)
    return 100.0 * R_base / np.maximum(R, R_base)


def _make_animated_figure(
    df: pd.DataFrame,
    scenario: Scenario,
    cfg: _PlaybackConfig,
) -> go.Figure:
    """Build a Plotly figure with one frame per advance step."""

    t_min = df["t_min"].values
    total_min = float(t_min[-1])
    fhr = df["FHR_bpm"].values
    mabp = df["MABP_mmHg"].values
    uco = _build_uco_series(scenario, df["t_s"].values)
    extra_rows = int(cfg.show_pH) + int(cfg.show_lactate)
    n_rows = 3 + extra_rows

    # Frame timestamps — each frame slides the visible window forward.
    starts = np.arange(0.0, max(total_min - cfg.window_min, 0.001) + 1e-9, cfg.advance_min)
    if len(starts) == 0:
        starts = np.array([0.0])

    # Title with mm:ss display
    def _fmt(t_minutes: float) -> str:
        m = int(t_minutes)
        s = int(round((t_minutes - m) * 60))
        return f"{m:02d}:{s:02d}"

    # Layout — fixed subplot grid; only the data and x-axis range animate.
    from plotly.subplots import make_subplots

    titles = ["FHR (bpm)", "MABP (mmHg)", "UCO pass-through (%)"]
    if cfg.show_pH:
        titles.append("pH")
    if cfg.show_lactate:
        titles.append("Lactate (mM)")

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=titles,
    )

    # Background traces — the full data, dimmed, so the user can see context.
    fig.add_trace(go.Scatter(x=t_min, y=fhr, mode="lines",
                              line=dict(color="rgba(31,119,180,0.25)", width=1),
                              showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_min, y=mabp, mode="lines",
                              line=dict(color="rgba(220,20,60,0.25)", width=1),
                              showlegend=False, hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_min, y=uco, mode="lines",
                              line=dict(color="rgba(64,64,64,0.25)", width=1),
                              showlegend=False, hoverinfo="skip"), row=3, col=1)
    next_row = 4
    pH = df["pH"].values if cfg.show_pH else None
    la = df["Lactate_mM"].values if cfg.show_lactate else None
    if pH is not None:
        fig.add_trace(go.Scatter(x=t_min, y=pH, mode="lines",
                                  line=dict(color="rgba(0,128,0,0.25)", width=1),
                                  showlegend=False, hoverinfo="skip"),
                       row=next_row, col=1)
        next_row += 1
    if la is not None:
        fig.add_trace(go.Scatter(x=t_min, y=la, mode="lines",
                                  line=dict(color="rgba(255,140,0,0.25)", width=1),
                                  showlegend=False, hoverinfo="skip"),
                       row=next_row, col=1)

    # Foreground (active-window) traces — these are what each frame redraws.
    # Initial trace = window starting at t=0.
    def _slice(start: float):
        end = start + cfg.window_min
        mask = (t_min >= start) & (t_min <= end)
        return mask

    m0 = _slice(starts[0])

    fig.add_trace(go.Scatter(x=t_min[m0], y=fhr[m0], mode="lines",
                              line=dict(color="#1f77b4", width=2),
                              name="FHR"), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_min[m0], y=mabp[m0], mode="lines",
                              line=dict(color="crimson", width=2),
                              name="MABP"), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_min[m0], y=uco[m0], mode="lines",
                              line=dict(color="#444", width=2),
                              fill="tozeroy", fillcolor="rgba(64,64,64,0.4)",
                              name="UCO"), row=3, col=1)
    fg_pH_idx = fg_la_idx = None
    cur_row = 4
    if cfg.show_pH:
        fig.add_trace(go.Scatter(x=t_min[m0], y=pH[m0], mode="lines",
                                  line=dict(color="darkgreen", width=2),
                                  name="pH"), row=cur_row, col=1)
        cur_row += 1
    if cfg.show_lactate:
        fig.add_trace(go.Scatter(x=t_min[m0], y=la[m0], mode="lines",
                                  line=dict(color="darkorange", width=2),
                                  name="Lactate"), row=cur_row, col=1)

    # Number of background traces (these stay constant across frames)
    n_bg = 3 + extra_rows

    # Per-frame data: only the foreground traces (indices n_bg, n_bg+1, …) update.
    # x-axis stays fixed at [0, total_min]; the "moving window" is the
    # highlighted foreground that sweeps left→right across the full strip.
    frames = []
    for s in starts:
        mask = _slice(s)
        data = [
            go.Scatter(x=t_min[mask], y=fhr[mask]),
            go.Scatter(x=t_min[mask], y=mabp[mask]),
            go.Scatter(x=t_min[mask], y=uco[mask]),
        ]
        if cfg.show_pH:
            data.append(go.Scatter(x=t_min[mask], y=pH[mask]))
        if cfg.show_lactate:
            data.append(go.Scatter(x=t_min[mask], y=la[mask]))
        frames.append(
            go.Frame(
                data=data,
                traces=list(range(n_bg, n_bg + len(data))),
                name=_fmt(s),
            )
        )
    fig.frames = frames

    # Fixed y-axis ranges so the strip looks stable as the highlight moves.
    fig.update_yaxes(range=[40, 220], row=1, col=1)
    fig.update_yaxes(range=[20, 80], row=2, col=1)
    fig.update_yaxes(range=[-5, 110], row=3, col=1)
    cur_row = 4
    if cfg.show_pH:
        fig.update_yaxes(range=[6.9, 7.5], row=cur_row, col=1)
        cur_row += 1
    if cfg.show_lactate:
        fig.update_yaxes(range=[0, 15], row=cur_row, col=1)

    # x-axis fixed across the full run.
    for r in range(1, n_rows + 1):
        fig.update_xaxes(range=[0, total_min], row=r, col=1)
    fig.update_xaxes(title_text="time (min)", row=n_rows, col=1)

    # Play / Pause / Slider controls
    fig.update_layout(
        height=max(180 * n_rows, 600),
        margin=dict(l=40, r=20, t=70, b=40),
        showlegend=False,
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0, "xanchor": "left",
                "y": 1.10, "yanchor": "top",
                "pad": {"r": 10, "t": 5},
                "showactive": False,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": cfg.frame_ms, "redraw": True},
                            "fromcurrent": True,
                            "transition": {"duration": 0},
                        }],
                    },
                    {
                        "label": "⏸ Pause",
                        "method": "animate",
                        "args": [[None], {
                            "frame": {"duration": 0, "redraw": False},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        }],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "t = ", "suffix": " mm:ss"},
                "x": 0.12, "y": 1.06,
                "xanchor": "left", "yanchor": "top",
                "len": 0.85,
                "pad": {"t": 5, "b": 5},
                "steps": [
                    {
                        "label": _fmt(s),
                        "method": "animate",
                        "args": [
                            [_fmt(s)],
                            {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"},
                        ],
                    }
                    for s in starts
                ],
            }
        ],
    )
    return fig


# --------------------------------------------------------------------------- #
# CSV discovery + reconstruction
# --------------------------------------------------------------------------- #


_DATA_DIRS = (
    Path(__file__).parent / "output",
    Path(__file__).parent / "tests" / "data",
)
_CONFIG_DIR = Path(__file__).parent / "configs"


def _list_csv_sources() -> list[tuple[str, Path]]:
    """List `(display_name, full_path)` pairs for replayable CSVs.

    Includes `*.partial.csv` — these are in-progress runs being written by
    the CLI (`labor-sim run|figs`). Each chunk of simulated time, the CLI
    atomically rewrites the file via `os.replace` so reads are always
    consistent. Showing partials here means the user can scrub through a
    run live while the figs scheduler is still working.
    """
    rows: list[tuple[str, Path]] = []
    for d in _DATA_DIRS:
        if not d.is_dir():
            continue
        finals = []
        partials = []
        for p in sorted(d.glob("*.csv")):
            if p.name.endswith(".partial.csv"):
                partials.append(p)
            else:
                finals.append(p)
        # Show in-progress files at the top (they're "current" runs)
        for p in partials:
            label = f"⏳ {d.name}/{p.name} (in progress)"
            rows.append((label, p))
        for p in finals:
            label = f"{d.name}/{p.name}"
            rows.append((label, p))
    return rows


def _find_matching_yaml(csv_path: Path) -> Optional[Path]:
    """Find configs/<name>.yaml matching the CSV's basename, if it exists.

    Handles both `<name>.csv` and `<name>.partial.csv` filenames so partial
    files map back to the same scenario YAML as their final counterparts.
    """
    stem = csv_path.stem
    if stem.endswith(".partial"):
        stem = stem[: -len(".partial")]
    candidate = _CONFIG_DIR / f"{stem}.yaml"
    return candidate if candidate.is_file() else None


def _ensure_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the columns the playback function needs but the CLI may not have written.

    The CLI's `_run_one` writes FHR_bpm, pH, PCO2_mmHg, BD_mEqL but NOT
    MABP_mmHg, Lactate_mM, t_min. The Streamlit-app's `_result_to_df`
    writes all of them. Re-add the missing ones from raw state.
    """
    if "t_min" not in df.columns:
        df = df.copy()
        df["t_min"] = df["t_s"] / 60.0
    if "MABP_mmHg" not in df.columns:
        # p_a_bar is the low-pass-filtered fetal arterial pressure (MABP state)
        if "p_a_bar" in df.columns:
            df = df.copy()
            df["MABP_mmHg"] = df["p_a_bar"]
    if "Lactate_mM" not in df.columns:
        if "LA_nc" in df.columns:
            df = df.copy()
            df["Lactate_mM"] = df["LA_nc"]
    return df


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #


def render_ctg_tab(df: Optional[pd.DataFrame], scenario: Optional[Scenario], disabled: bool) -> None:
    st.markdown(
        "**CTG-style playback** of a simulation run. Drag the slider or hit "
        "▶ Play to advance. Background traces show the full result; bold "
        "foreground traces are the current visible window — like the live "
        "strip on a fetal monitor."
    )

    # --- Source picker -----------------------------------------------------
    source_options = ["📍 Last in-UI run (live cache)"]
    csv_sources = _list_csv_sources()
    source_options.extend(label for label, _ in csv_sources)
    source_options.append("⬆ Upload a CSV…")

    # Pick a sensible default on first render: live cache if available,
    # otherwise the first auto-discovered CSV, otherwise the upload option.
    # (Subsequent renders honour the user's choice via session state.)
    if "ctg_source" not in st.session_state:
        if df is not None:
            st.session_state.ctg_source = source_options[0]
        elif csv_sources:
            st.session_state.ctg_source = source_options[1]
        else:
            st.session_state.ctg_source = source_options[-1]

    pick = st.radio(
        "Source",
        source_options,
        horizontal=False,
        disabled=disabled,
        key="ctg_source",
    )

    selected_df: Optional[pd.DataFrame] = None
    selected_scn: Optional[Scenario] = None

    if pick == source_options[0]:
        # Live cache
        if df is None or scenario is None:
            st.info(
                "**Live cache is empty.** No simulation has been run inside the "
                "UI this session (or the page was reloaded, which clears the "
                "in-memory cache).\n\n"
                "**To get a playback:**\n"
                "- Pick one of the saved CSVs from the **Source** radio above "
                "(the runs from your overnight job and earlier sessions are "
                "auto-discovered and listed), **or**\n"
                "- Click ▶️ **Run simulation** in the sidebar to populate the "
                "live cache with a fresh run."
            )
            if csv_sources:
                first_label = csv_sources[0][0]

                def _set_source(label: str = first_label) -> None:
                    # on_click callback fires *before* the next script run,
                    # so writing to the radio's session-state key here is
                    # allowed (Streamlit forbids the same write from inside
                    # the run that instantiated the widget).
                    st.session_state.ctg_source = label

                st.button(
                    f"⤴ Quick switch: replay **{first_label}**",
                    disabled=disabled,
                    key="ctg_quick_switch",
                    on_click=_set_source,
                )
            return
        selected_df = df
        selected_scn = scenario

    elif pick == "⬆ Upload a CSV…":
        uploaded = st.file_uploader(
            "Upload a labor_sim CSV",
            type=["csv"],
            disabled=disabled,
            key="ctg_upload",
        )
        if uploaded is None:
            st.info("Choose a labor_sim CSV from disk to replay.")
            return
        try:
            selected_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")
            return
        # User must pick a matching scenario YAML so we can reconstruct the occluder
        yaml_options = sorted(_CONFIG_DIR.glob("*.yaml"))
        if not yaml_options:
            st.error("No configs/*.yaml found — cannot reconstruct the UCO trace.")
            return
        ypick = st.selectbox(
            "Matching scenario YAML",
            yaml_options,
            format_func=lambda p: p.name,
            disabled=disabled,
            key="ctg_yaml_for_upload",
            help="Only used to recover the UCO/occluder schedule for the bottom panel.",
        )
        try:
            selected_scn = load_scenario(ypick)
        except Exception as exc:
            st.error(f"Could not load scenario YAML: {exc}")
            return

    else:
        # One of the discovered CSVs
        csv_label_to_path = dict(csv_sources)
        csv_path = csv_label_to_path[pick]
        is_partial = csv_path.name.endswith(".partial.csv")
        if is_partial:
            ref_col, _ = st.columns([1, 4])
            with ref_col:
                # No body — its existence triggers a rerun, which re-reads
                # the CSV at the top of the script. That's all we need to
                # pick up the latest chunk the CLI has written.
                st.button(
                    "🔄 Refresh from disk",
                    disabled=disabled,
                    key="ctg_refresh",
                    help="In-progress run — click to pick up newly checkpointed data.",
                )
        try:
            selected_df = pd.read_csv(csv_path)
        except Exception as exc:
            st.error(f"Could not read {csv_path}: {exc}")
            return
        yaml_match = _find_matching_yaml(csv_path)
        if yaml_match is None:
            yaml_options = sorted(_CONFIG_DIR.glob("*.yaml"))
            if not yaml_options:
                st.error("No configs/*.yaml found — cannot reconstruct the UCO trace.")
                return
            st.warning(
                f"No `configs/{csv_path.stem}.yaml` matching this CSV — pick one manually:"
            )
            yaml_match = st.selectbox(
                "Matching scenario YAML",
                yaml_options,
                format_func=lambda p: p.name,
                disabled=disabled,
                key="ctg_yaml_for_disk",
            )
        else:
            st.caption(f"Matched scenario YAML: `configs/{yaml_match.name}`")
        try:
            selected_scn = load_scenario(yaml_match)
        except Exception as exc:
            st.error(f"Could not load scenario YAML: {exc}")
            return

    # Normalise columns so the playback always has what it needs.
    selected_df = _ensure_derived_columns(selected_df)
    required = {"t_min", "t_s", "FHR_bpm", "MABP_mmHg", "pH", "Lactate_mM"}
    missing = required - set(selected_df.columns)
    if missing:
        st.error(
            f"CSV is missing required columns {sorted(missing)}. "
            f"Available: {sorted(selected_df.columns)[:12]}…"
        )
        return

    df = selected_df
    scenario = selected_scn

    st.caption(
        f"Loaded {len(df)} rows spanning {df['t_min'].iloc[0]:.1f}-"
        f"{df['t_min'].iloc[-1]:.1f} min. Occluder events: "
        f"{scenario.occluder.event_count()}."
    )

    col_a, col_b, col_c = st.columns(3)
    window_min = col_a.number_input(
        "Window width (min)",
        min_value=2.0,
        max_value=60.0,
        value=10.0,
        step=1.0,
        disabled=disabled,
        help="How much sim time is visible at once. 10 min ≈ standard L&D CTG view.",
        key="ctg_window",
    )
    advance_min = col_b.number_input(
        "Frame stride (min)",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
        disabled=disabled,
        help="Sim minutes advanced per animation frame. Smaller = smoother, more frames.",
        key="ctg_stride",
    )
    speed = col_c.select_slider(
        "Playback speed",
        options=["1×", "2×", "5×", "10×", "30×", "60×"],
        value="10×",
        disabled=disabled,
        help="Playback rate. 60× ≈ 1 sim-min per real second.",
        key="ctg_speed",
    )
    # Map speed → ms between frames given the chosen advance_min stride
    speed_factor = float(speed.replace("×", ""))
    frame_ms = int(max(50, 1000 * advance_min * 60 / speed_factor))

    show_pH = st.checkbox("Show pH row", value=False, disabled=disabled, key="ctg_show_ph")
    show_lactate = st.checkbox(
        "Show Lactate row", value=False, disabled=disabled, key="ctg_show_la"
    )

    cfg = _PlaybackConfig(
        window_min=float(window_min),
        advance_min=float(advance_min),
        frame_ms=frame_ms,
        show_pH=show_pH,
        show_lactate=show_lactate,
    )

    n_frames = int(np.ceil(max(df["t_min"].iloc[-1] - cfg.window_min, 0) / cfg.advance_min) + 1)
    st.caption(
        f"Frames: {n_frames} (advance {cfg.advance_min:.1f} min each, "
        f"speed {speed} → {cfg.frame_ms} ms between frames)."
    )

    fig = _make_animated_figure(df, scenario, cfg)
    st.plotly_chart(fig, use_container_width=True)
