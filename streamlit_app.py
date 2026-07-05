"""Streamlit demo UI for the Fetal Twin engine — runs locally in the browser.

Usage:
    pip install -e ".[ui]"           # engine + streamlit + plotly
    streamlit run streamlit_app.py   # → http://localhost:8501
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml
from plotly.subplots import make_subplots

import streamlit_ctg
import streamlit_math
import streamlit_wizard
from labor_sim.glycolysis import base_deficit, ph_from_h
from labor_sim.metabolic import pco2_from_co2
from labor_sim.parameters import apply_vagotomy
from labor_sim.scenarios import Scenario, load_scenario
from labor_sim.simulate import simulate_chunked

CONFIG_DIR = Path(__file__).parent / "configs"


# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #

st.set_page_config(page_title="Fetal Twin", layout="wide")
st.title("🫀 Fetal Twin")
st.caption(
    "Python implementation of Wang et al. 2015 — fetal cardiovascular, "
    "metabolic, and neural responses to umbilical cord occlusions."
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _preset_yaml_text(name: str) -> str:
    path = CONFIG_DIR / f"{name}.yaml"
    return path.read_text() if path.exists() else ""


def _preset_yaml_dict(name: str) -> dict:
    return yaml.safe_load(_preset_yaml_text(name)) or {}


def _yaml_dict_to_form_state(d: dict) -> dict[str, Any]:
    """Translate a YAML dict into Streamlit form widget defaults."""
    occ = (d.get("occluder") or {}).get("segments") or []
    rows = []
    for seg in occ:
        patt = seg.get("pattern", {})
        rows.append(
            {
                "start_min": float(seg.get("start_min", 0)),
                "end_min": float(seg.get("end_min", 60)),
                "occlusion_s": float(patt.get("occlusion_s", 60)),
                "recovery_s": float(patt.get("recovery_s", 150)),
                "pass_through_pct": float(patt.get("pass_through_pct", 0)),
            }
        )
    if not rows:
        rows = [{"start_min": 0.0, "end_min": 0.0, "occlusion_s": 60.0, "recovery_s": 150.0, "pass_through_pct": 0.0}]
    overrides = d.get("parameters") or {}
    return {
        "name": d.get("name", "custom"),
        "duration_min": float(d.get("duration_min", 240)),
        "segments_df": pd.DataFrame(rows),
        "overrides_text": "\n".join(f"{k}: {v}" for k, v in overrides.items()),
    }


def _form_state_to_yaml_dict(state: dict[str, Any]) -> dict:
    df: pd.DataFrame = state["segments_df"]
    segments = []
    for _, row in df.iterrows():
        # Skip empty rows (end_min <= start_min means "no segment")
        if float(row["end_min"]) <= float(row["start_min"]):
            continue
        segments.append(
            {
                "start_min": float(row["start_min"]),
                "end_min": float(row["end_min"]),
                "pattern": {
                    "occlusion_s": float(row["occlusion_s"]),
                    "recovery_s": float(row["recovery_s"]),
                    "pass_through_pct": float(row["pass_through_pct"]),
                },
            }
        )

    overrides = {}
    for line in (state.get("overrides_text") or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        try:
            overrides[k.strip()] = float(v.strip())
        except ValueError:
            pass  # silently skip malformed lines; surfaced in YAML preview

    return {
        "name": state["name"],
        "duration_min": float(state["duration_min"]),
        "occluder": {"segments": segments},
        "parameters": overrides,
    }


def _make_dashboard(df: pd.DataFrame, scenario: Scenario, height: int = 850) -> go.Figure:
    """3 × 2 dashboard with shared x-axis per row.

    Left column  — cardiovascular   (FHR, MABP, UCO reference)
    Right column — acid-base / resp (PCO₂, BD, Lactate)

    Layout per user spec 2026-05-18: bottom-left UCO reference panel makes
    the occlusion timing the visual anchor for changes in the other panels.
    """
    fig = make_subplots(
        rows=3,
        cols=2,
        shared_xaxes="rows",
        vertical_spacing=0.08,
        horizontal_spacing=0.10,
        subplot_titles=(
            "FHR (bpm)", "PCO₂ (mmHg)",
            "MABP (mmHg) + D_cv burden + B_inj brain injury", "Base deficit (mEq/L)",
            "UCO state (% pass-through)", "Lactate (mM)",
        ),
        # secondary y-axis on the MABP panel for the D_cv decompensation burden
        specs=[[{}, {}], [{"secondary_y": True}, {}], [{}, {}]],
    )

    t = df["t_min"]

    # Row 1
    fig.add_trace(
        go.Scatter(x=t, y=df["FHR_bpm"], mode="lines", line_color="#1f77b4"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=df["PCO2_mmHg"], mode="lines", line_color="steelblue"),
        row=1, col=2,
    )

    # Row 2
    fig.add_trace(
        go.Scatter(x=t, y=df["MABP_mmHg"], mode="lines", line_color="crimson", name="MABP"),
        row=2, col=1, secondary_y=False,
    )
    # CV1 cumulative-hypoxia decompensation burden D_cv ∈ [0,1] — the state that drives
    # the loss of BP defense. Overlaid so the burden rising ⇄ MABP falling is visible.
    if "D_cv" in df.columns:
        fig.add_trace(
            go.Scatter(x=t, y=df["D_cv"], mode="lines", line_color="seagreen",
                       line_dash="dot", name="D_cv burden", showlegend=True),
            row=2, col=1, secondary_y=True,
        )
        fig.update_yaxes(title_text="D_cv / B_inj", range=[0, 1.05], row=2, col=1,
                         secondary_y=True, color="seagreen")
    # CV3 brain-injury burden B_inj ∈ [0,1] — the HI-injury predictand (rises only when
    # sustained decompensation crosses the cerebral-autoregulation limit; decoupled from pH).
    if "B_inj" in df.columns:
        fig.add_trace(
            go.Scatter(x=t, y=df["B_inj"], mode="lines", line_color="firebrick",
                       name="B_inj brain injury", showlegend=True),
            row=2, col=1, secondary_y=True,
        )
    fig.add_trace(
        go.Scatter(x=t, y=df["BD_mEqL"], mode="lines", line_color="purple"),
        row=2, col=2,
    )

    # Row 3 — left: UCO reference as % pass-through (100% = open, 0% = full UCO)
    R_baseline = float(scenario.occluder.R_baseline)
    R_um_series = np.array([scenario.occluder.R_um(ts) for ts in df["t_s"]])
    pass_through_pct = 100.0 * R_baseline / np.maximum(R_um_series, R_baseline)
    fig.add_trace(
        go.Scatter(
            x=t,
            y=pass_through_pct,
            mode="lines",
            line_color="#444",
            fill="tozeroy",
            fillcolor="rgba(64,64,64,0.25)",
        ),
        row=3, col=1,
    )

    # Row 3 — right: Lactate
    fig.add_trace(
        go.Scatter(x=t, y=df["Lactate_mM"], mode="lines", line_color="darkorange"),
        row=3, col=2,
    )

    fig.update_xaxes(title_text="time (min)", row=3, col=1)
    fig.update_xaxes(title_text="time (min)", row=3, col=2)
    fig.update_yaxes(range=[0, 110], row=3, col=1)
    # FHR axis covers physiologic UCO range (decels to 40 bpm, tachy to 250 bpm)
    fig.update_yaxes(range=[40, 250], row=1, col=1)

    fig.update_layout(
        height=height,
        showlegend=False,
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig


def _rmssd_ms(rr_ms: np.ndarray) -> float:
    """Beat-to-beat RR RMSSD (ms) — the short-term HRV the iHRV surrogate drives."""
    rr_ms = np.asarray(rr_ms)
    if rr_ms.size < 3:
        return float("nan")
    return float(np.sqrt(np.mean(np.diff(rr_ms) ** 2)))


def _rr_tachogram(rr_ms: np.ndarray) -> go.Figure:
    """Beat-to-beat RR-interval tachogram — where the iHRV surrogate is visible
    (the reconstructed FHR trace is drawn from the smooth autonomic period and does
    not carry the per-beat jitter)."""
    rr_ms = np.asarray(rr_ms)
    fig = go.Figure()
    if rr_ms.size >= 1:
        fig.add_trace(go.Scatter(
            x=np.arange(1, rr_ms.size + 1), y=rr_ms,
            mode="lines", line_color="#1f77b4",
        ))
    fig.update_layout(height=240, margin=dict(l=50, r=20, t=10, b=40), showlegend=False)
    fig.update_xaxes(title_text="beat number")
    fig.update_yaxes(title_text="RR interval (ms)")
    return fig


def _fmt_hms(seconds: float) -> str:
    """Format a duration in seconds as hh:mm:ss (or mm:ss for short)."""
    if seconds < 0 or not np.isfinite(seconds):
        return "—"
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def _result_to_df(scenario: Scenario, r) -> pd.DataFrame:
    df = pd.DataFrame({"t_min": r.t / 60.0, "t_s": r.t})
    for sname in r.state_names:
        df[sname] = r.series(sname)
    df["FHR_bpm"] = 60.0 / np.clip(
        scenario.params.reg.T_0 + df["DT_s"] + df["DT_va"], 0.24, 1.5
    )
    df["pH"] = df["H_nc"].apply(ph_from_h)
    df["PCO2_mmHg"] = df["CO2_nc"].apply(lambda c: pco2_from_co2(c, scenario.params.met))
    df["BD_mEqL"] = [base_deficit(ph, pc) for ph, pc in zip(df["pH"], df["PCO2_mmHg"])]
    df["MABP_mmHg"] = df["p_a_bar"]
    df["Lactate_mM"] = df["LA_nc"]
    return df


def _scenario_from_yaml_dict(d: dict) -> Scenario:
    """Build a Scenario without going through the on-disk loader."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        yaml.safe_dump(d, fh)
        tmp_path = fh.name
    try:
        return load_scenario(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

if "form" not in st.session_state:
    # Default to the 1:2.5 paper scenario.
    st.session_state.form = _yaml_dict_to_form_state(_preset_yaml_dict("uco_1to2p5_complete"))

# is_running flag: when True, all interactive widgets are disabled so that
# user input does not trigger a Streamlit rerun and interrupt the active
# simulate_chunked loop. Cleared after the loop ends (success or error).
if "is_running" not in st.session_state:
    st.session_state.is_running = False
DISABLED = bool(st.session_state.is_running)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.header("Scenario")

    if DISABLED:
        st.warning(
            "Simulation in progress — controls locked. Reload the page to force-abort."
        )

    preset_options = sorted(
        p.stem for p in CONFIG_DIR.glob("*.yaml") if "smoke" not in p.stem
    )
    preset = st.selectbox(
        "Load preset", ["(keep current)"] + preset_options, index=0, disabled=DISABLED
    )
    if preset != "(keep current)":
        if st.button(f"Load '{preset}'", use_container_width=True, disabled=DISABLED):
            st.session_state.form = _yaml_dict_to_form_state(_preset_yaml_dict(preset))
            st.rerun()

    st.divider()
    st.subheader("Solver")
    chunk_s = st.number_input(
        "Viz-update period (s of simulated time)",
        min_value=10.0,
        max_value=600.0,
        value=60.0,
        step=10.0,
        help=(
            "How often the chart redraws and progress bar updates, in *simulated* "
            "seconds. Also the chunk size passed to solve_ivp. Smaller = smoother "
            "live updates at slight solver-restart overhead."
        ),
        disabled=DISABLED,
    )
    max_step = st.number_input(
        "max_step (s)",
        min_value=0.01,
        max_value=1.0,
        value=0.2,
        step=0.01,
        help="Solver internal time-step ceiling. Smaller = better pulsatile detail but slower.",
        disabled=DISABLED,
    )
    sample_period_s = st.number_input(
        "Output sample period (s)",
        min_value=1.0,
        max_value=60.0,
        value=5.0,
        step=1.0,
        help=(
            "Spacing of rows recorded in the result table. Does **not** affect "
            "viz update frequency (that's the *Viz-update period* above) — only "
            "how dense the downloadable CSV is."
        ),
        disabled=DISABLED,
    )

    st.divider()
    st.subheader("Model")
    ihrv_on = st.toggle(
        "Intrinsic HRV (AR(2) surrogate)",
        value=True,
        help=(
            "Add beat-to-beat variability with a *phenomenological* intrinsic-HRV "
            "surrogate — a pre-generated AR(2) per-beat period jitter (`reg.ihrv_gain` = 1); "
            "it is not a mechanistic pacemaker. The regulated (autonomic/Wang) period "
            "becomes an overlay, modulated per beat by this deviation. Its effect shows in "
            "the beat-to-beat RR tachogram and the RMSSD metric, not in the reconstructed "
            "FHR trace. ON by default; toggle OFF for smooth (deterministic) beat timing. "
            "For a custom intensity, set `reg.ihrv_gain: <0–1>` in Parameter overrides "
            "(that takes precedence over this switch)."
        ),
        disabled=DISABLED,
    )
    vagotomy_on = st.toggle(
        "In-silico vagotomy",
        value=False,
        help=(
            "Ablate the parasympathetic / peripheral-chemoreflex pathways (Lear bilateral "
            "cervical vagotomy): zeroes the chemoreflex bradycardia (`G_chemo_brady`), the tonic "
            "vagal heart-period control (`G_T_va_0`), and the phasic vagal HRV (`sigma_vagal`). A "
            "causal-ablation experiment — removes the reflex deceleration so myocardial hypoxia is "
            "unmasked. With the CV3d myocardial-O₂ decompensation enabled, vagotomy decompensates "
            "EARLIER (Lear direction). OFF by default."
        ),
        disabled=DISABLED,
    )

    st.divider()
    run_button = st.button(
        "▶️ Run simulation",
        type="primary",
        use_container_width=True,
        disabled=DISABLED,
    )


# --------------------------------------------------------------------------- #
# Main — scenario editor (Form ↔ YAML tabs)
# --------------------------------------------------------------------------- #

tab_wizard, tab_form, tab_yaml, tab_math, tab_ctg = st.tabs(
    ["🎨 Wizard", "📝 Table editor", "📄 YAML", "📚 Math model", "🎞 CTG playback"]
)

with tab_wizard:
    def _wizard_on_apply(segments, duration_min):
        st.session_state.form["segments_df"] = streamlit_wizard.segments_to_form_dataframe(
            segments
        )
        st.session_state.form["duration_min"] = float(duration_min)
        st.success(
            f"Applied {len(segments)} hourly window(s). Switch to the "
            f"**📝 Table editor** to inspect the resulting segments, or click "
            f"**▶️ Run simulation** in the sidebar."
        )
        st.rerun()

    streamlit_wizard.render_wizard_tab(disabled=DISABLED, on_apply=_wizard_on_apply)

with tab_form:
    f = st.session_state.form
    col1, col2 = st.columns([2, 1])
    f["name"] = col1.text_input("Scenario name", value=f["name"], disabled=DISABLED)
    f["duration_min"] = col2.number_input(
        "Duration (min)",
        min_value=1.0,
        max_value=720.0,
        value=float(f["duration_min"]),
        step=10.0,
        disabled=DISABLED,
    )

    st.markdown("**Occlusion segments** — each row is a *time window* during which a UCO pattern fires repeatedly.")
    f["segments_df"] = st.data_editor(
        f["segments_df"],
        num_rows="dynamic" if not DISABLED else "fixed",
        use_container_width=True,
        column_config={
            "start_min": st.column_config.NumberColumn("start (min)", min_value=0.0, step=1.0, format="%.1f"),
            "end_min": st.column_config.NumberColumn("end (min)", min_value=0.0, step=1.0, format="%.1f"),
            "occlusion_s": st.column_config.NumberColumn(
                "occlusion (s)", min_value=0.0, max_value=600.0, step=5.0, format="%.0f",
                help="Duration of each UCO pulse within the window.",
            ),
            "recovery_s": st.column_config.NumberColumn(
                "recovery (s)", min_value=0.0, max_value=1800.0, step=10.0, format="%.0f",
                help="Inter-occlusion gap. Together with occlusion_s defines the UCO 'N:M' ratio.",
            ),
            "pass_through_pct": st.column_config.NumberColumn(
                "pass-through %", min_value=0.0, max_value=100.0, step=5.0, format="%.0f",
                help="0 = complete UCO (R_um → ∞); 100 = no UCO; in-between = partial occlusion.",
            ),
        },
        key="segments_editor",
        disabled=DISABLED,
    )

    st.markdown(
        "**Parameter overrides** — one per line as `namespace.field: value` "
        "(e.g. `reg.G_T_va_0: 0.05`, `met.K_9: 2.0`). Empty = use Wang 2015 defaults."
    )
    f["overrides_text"] = st.text_area(
        "Overrides",
        value=f.get("overrides_text", ""),
        height=100,
        label_visibility="collapsed",
        disabled=DISABLED,
    )

with tab_yaml:
    current_yaml = yaml.safe_dump(_form_state_to_yaml_dict(st.session_state.form), sort_keys=False)
    edited_yaml = st.text_area(
        "YAML (edit here, then click *Apply YAML*)",
        value=current_yaml,
        height=420,
        disabled=DISABLED,
    )
    apply = st.button("Apply YAML → form", disabled=DISABLED)
    if apply:
        try:
            new_dict = yaml.safe_load(edited_yaml) or {}
            st.session_state.form = _yaml_dict_to_form_state(new_dict)
            st.success("YAML applied.")
            st.rerun()
        except Exception as exc:
            st.error(f"YAML parse error: {exc}")

with tab_math:
    streamlit_math.render_math_tab()

with tab_ctg:
    _ctg_res = st.session_state.get("last_result")
    if _ctg_res is None:
        streamlit_ctg.render_ctg_tab(df=None, scenario=None, disabled=DISABLED)
    else:
        try:
            _ctg_scn = _scenario_from_yaml_dict(_ctg_res["cfg"])
            streamlit_ctg.render_ctg_tab(
                df=_ctg_res["df"], scenario=_ctg_scn, disabled=DISABLED
            )
        except Exception as exc:
            st.error(f"Cached scenario unavailable for playback: {exc}")


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #

if run_button:
    cfg = _form_state_to_yaml_dict(st.session_state.form)
    try:
        scenario = _scenario_from_yaml_dict(cfg)
    except Exception as exc:
        st.error(f"Could not build scenario: {exc}")
        st.stop()

    # Intrinsic-HRV switch: apply the sidebar toggle UNLESS the user set an
    # explicit reg.ihrv_gain override (power-user intensity path), which wins.
    if "ihrv_gain" not in st.session_state.form.get("overrides_text", ""):
        scenario.params.reg.ihrv_gain = 1.0 if ihrv_on else 0.0

    # In-silico vagotomy switch (causal ablation). Applied last so it overrides any vagal/chemoreflex
    # gains from the scenario or presets. apply_vagotomy zeroes G_chemo_brady + G_T_va_0 + sigma_vagal.
    if vagotomy_on:
        apply_vagotomy(scenario.params)

    # Lock all inputs for the duration of the run. Cleared in `finally:`.
    st.session_state.is_running = True

    info_cols = st.columns(5)
    info_cols[0].metric("Scenario", scenario.name)
    info_cols[1].metric("Duration (min)", f"{scenario.duration_s/60:.0f}")
    info_cols[2].metric("UCO events", scenario.occluder.event_count())
    info_cols[3].metric("Total occluded (s)", f"{scenario.occluder.total_occluded_seconds():.0f}")
    info_cols[4].metric("Viz-update period (s)", f"{chunk_s:.0f}")

    progress_bar = st.progress(0.0, text="Starting…")
    eta_placeholder = st.empty()
    chart_placeholder = st.empty()
    rr_placeholder = st.empty()

    t_wall_start = time.time()
    final_result = None
    last_df = None

    try:
        for frac, partial in simulate_chunked(
            scenario,
            chunk_s=chunk_s,
            sample_period_s=sample_period_s,
            max_step=max_step,
        ):
            df = _result_to_df(scenario, partial)
            last_df = df

            elapsed = time.time() - t_wall_start
            if frac > 0:
                eta = elapsed * (1.0 - frac) / frac
            else:
                eta = float("inf")
            progress_bar.progress(
                frac,
                text=(
                    f"Simulating {df['t_min'].iloc[-1]:.1f} / "
                    f"{scenario.duration_s/60:.0f} min  ({frac*100:.1f}%) — "
                    f"elapsed {_fmt_hms(elapsed)}, ETA {_fmt_hms(eta)}"
                ),
            )
            eta_placeholder.caption(
                f"Latest values: FHR={df['FHR_bpm'].iloc[-1]:.0f} bpm, "
                f"MABP={df['MABP_mmHg'].iloc[-1]:.1f} mmHg, "
                f"pH={df['pH'].iloc[-1]:.3f}, "
                f"[LA]={df['Lactate_mM'].iloc[-1]:.2f} mM, "
                f"RR RMSSD={_rmssd_ms(partial.rr_ms):.1f} ms"
            )
            chart_placeholder.plotly_chart(
                _make_dashboard(df, scenario), use_container_width=True
            )
            _rr_live = np.asarray(partial.rr_ms)
            if _rr_live.size >= 3:
                with rr_placeholder.container():
                    st.markdown("##### Beat-to-beat RR (iHRV surrogate)")
                    st.plotly_chart(_rr_tachogram(_rr_live), use_container_width=True)
            final_result = partial

    except Exception as exc:
        progress_bar.empty()
        st.error(f"Simulation failed mid-run: {exc}")
        st.session_state.is_running = False
        st.stop()
    finally:
        # Clear the lock so widgets re-enable on the next rerun.
        st.session_state.is_running = False

    progress_bar.progress(
        1.0, text=f"Done in {_fmt_hms(time.time() - t_wall_start)}"
    )

    if final_result is None or last_df is None:
        st.warning("No data produced.")
        st.stop()

    # Clear the transient in-loop chart placeholder; persistent render below
    # takes over and survives reruns triggered by the download button.
    chart_placeholder.empty()
    rr_placeholder.empty()

    # Persist the result so that reruns (e.g. from clicking the download
    # button, which has download-implicit-rerun semantics) keep showing it.
    st.session_state.last_result = {
        "df": last_df,
        "cfg": cfg,                              # YAML dict; rebuildable to Scenario
        "wall_seconds": time.time() - t_wall_start,
        "rr_ms": np.asarray(final_result.rr_ms),  # beat-to-beat RR (where iHRV shows)
    }

# ---- Persistent results panel ----
# Renders on the run-completion pass AND on every later rerun (download,
# widget toggle, etc.) as long as `last_result` is in session state.
if st.session_state.get("last_result"):
    res = st.session_state.last_result
    df_res = res["df"]
    try:
        scn_res = _scenario_from_yaml_dict(res["cfg"])
    except Exception as exc:
        st.error(f"Cached scenario failed to rebuild: {exc}")
        st.session_state.pop("last_result", None)
        st.stop()

    if not run_button:
        # Header bar — shown only on re-renders, not duplicated with the
        # progress bar that the run-pass already drew.
        st.caption(
            f"Last run: **{scn_res.name}** ({scn_res.duration_s/60:.0f} min, "
            f"{scn_res.occluder.event_count()} UCO events) — "
            f"completed in {_fmt_hms(res['wall_seconds'])}."
        )
        st.plotly_chart(_make_dashboard(df_res, scn_res), use_container_width=True)

    # Final summary metrics
    final_cols = st.columns(6)
    final_cols[0].metric("Final FHR (bpm)", f"{df_res['FHR_bpm'].iloc[-1]:.0f}")
    final_cols[1].metric("Final MABP (mmHg)", f"{df_res['MABP_mmHg'].iloc[-1]:.1f}")
    final_cols[2].metric("Final pH", f"{df_res['pH'].iloc[-1]:.3f}")
    final_cols[3].metric("Final BD (mEq/L)", f"{df_res['BD_mEqL'].iloc[-1]:.2f}")
    if "D_cv" in df_res.columns:
        final_cols[4].metric("Final D_cv burden", f"{df_res['D_cv'].iloc[-1]:.2f}",
                             help="CV1 cumulative-hypoxia decompensation burden ∈[0,1]; "
                                  "0=intact BP defense, →1=decompensated. Off unless enabled.")
    if "B_inj" in df_res.columns:
        final_cols[5].metric("Final brain injury B_inj", f"{df_res['B_inj'].iloc[-1]:.2f}",
                             help="CV3 cerebral HI-injury burden ∈[0,1]; accrues when sustained "
                                  "MABP falls below the cerebral-autoregulation limit. Off unless enabled.")

    # Beat-to-beat HRV — the iHRV surrogate's visible signature. The reconstructed FHR
    # panels above are drawn from the smooth autonomic period and do NOT carry per-beat
    # jitter, so the Intrinsic HRV (AR(2) surrogate) toggle is only visible here.
    rr_ms = np.asarray(res.get("rr_ms", np.empty(0)))
    if rr_ms.size >= 3:
        st.markdown("##### Beat-to-beat heart-rate variability")
        hrv_cols = st.columns([1, 3])
        hrv_cols[0].metric(
            "RR RMSSD (ms)", f"{_rmssd_ms(rr_ms):.1f}",
            help="Root-mean-square of successive RR differences — short-term beat-to-beat "
                 "HRV. Driven by the Intrinsic HRV (AR(2) surrogate) toggle: near-zero with "
                 "it OFF, several ms with it ON.",
        )
        with hrv_cols[1]:
            st.plotly_chart(_rr_tachogram(rr_ms), use_container_width=True)
        st.caption(
            "RR tachogram from the *phenomenological* AR(2) intrinsic-HRV surrogate — a "
            "per-beat period jitter, not a mechanistic pacemaker. This panel (and RMSSD) is "
            "where the iHRV toggle is visible; the reconstructed FHR panels above are drawn "
            "from the smooth autonomic period and carry no per-beat jitter."
        )

    # Downloads + clear button
    dl_col, clear_col = st.columns([4, 1])
    csv_buf = io.StringIO()
    df_res.to_csv(csv_buf, index=False)
    with dl_col:
        st.download_button(
            "📊 Download full time series (CSV)",
            data=csv_buf.getvalue(),
            file_name=f"{scn_res.name}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with clear_col:
        if st.button("🗑 Clear", use_container_width=True, disabled=DISABLED):
            st.session_state.pop("last_result", None)
            st.rerun()

    with st.expander("Raw state preview"):
        st.dataframe(df_res.head(200), use_container_width=True)

elif not run_button:
    st.info("Build a scenario, then click ▶️ Run simulation in the sidebar.")
    st.markdown(
        """
        ### Quick start
        1. **🎨 Wizard tab** — easiest entry point. Either pick an illustrative *stencil*
           (Stage 2 pushing, Tachysystole emergency, …) or drag per-hour intensity
           sliders. Live preview updates as you go. Click *Apply to scenario*.
        2. *(Optional)* 📝 **Table editor** — refine the resulting hourly segments,
           or hand-edit individual UCO windows.
        3. *(Optional)* 📄 **YAML** — raw YAML for power users and parameter overrides
           (`reg.G_T_va_0: 0.05`).
        4. Click ▶️ **Run simulation** in the sidebar. Live charts update each
           `Viz-update period`; progress bar shows elapsed + ETA in hh:mm:ss.

        ### What you're seeing in the dashboard
        - **FHR** is reconstructed from ΔT_s + ΔT_va, clamped to physiologic UCO range [40, 250] bpm.
        - **pH** comes from the H⁺ state via −log₁₀.
        - **BD** uses Wang Eq 55.
        - **UCO trace** (bottom-left) shows cord pass-through % — the visual anchor
          for changes in the other panels.

        Known quantitative gaps vs Wang Figs 4–7 are described in the README and the accompanying paper.
        """
    )
