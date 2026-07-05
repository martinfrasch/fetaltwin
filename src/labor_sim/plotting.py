"""Paper-figure reproductions (Wang et al. 2015 Figs 4–7).

Each `plot_*` function takes one or more `SimResult` objects and writes a
matplotlib figure to disk. Layouts mirror the published figures (row=scenario,
column=variable) for direct visual comparison.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .glycolysis import base_deficit, bd_from_hco3, ph_from_h, ph_from_hco3_pco2
from .metabolic import pco2_from_co2
from .parameters import Parameters
from .simulate import SimResult

# Shared, calibrated y-ranges per modality so paired panels (e.g. variable-
# frequency vs variable-degree) are directly comparable at the same scale.
FHR_YLIM = (40.0, 200.0)     # bpm — covers severe decels (~80) to post-UCO overshoot
MABP_YLIM = (10.0, 60.0)     # mmHg — fetal range incl. UCO dips
PH_YLIM = (7.00, 7.45)       # spans baseline ~7.4 down through acidemia
# LA / PCO2 / BD share their y-axis across columns via sharey="row" (auto-ranged
# to the data) — a fixed range there would clip the wide acidemia dynamics.


def uco_pattern_pct(occluder, t_s: np.ndarray) -> np.ndarray:
    """Cord pass-through % over time from the scenario occluder (matches the UI).

    100 % = cord fully open (R_um = R_baseline); → 0 % = fully occluded. This is
    the UCO-pattern anchor the Streamlit dashboard plots under the result panels.
    """
    R_base = occluder.R_baseline
    R = np.array([occluder.R_um(float(ts)) for ts in t_s])
    return 100.0 * R_base / np.maximum(R, R_base)


def _plot_uco_row(ax, occluder, t_s: np.ndarray) -> None:
    """Bottom anchor panel: cord pass-through % (occlusions shaded)."""
    pct = uco_pattern_pct(occluder, t_s)
    t_min = t_s / 60.0
    ax.fill_between(t_min, 100.0, pct, color="#95a5a6", alpha=0.55, lw=0)  # occluded
    ax.plot(t_min, pct, color="#34495e", lw=0.6)
    ax.set_ylabel("cord\npass-through %")
    ax.set_ylim(-5, 108)
    ax.set_xlabel("time (min)")


# --------------------------------------------------------------------------- #
# Derived signals
# --------------------------------------------------------------------------- #


def compute_fhr_bpm(r: SimResult, p: Parameters) -> np.ndarray:
    """Instantaneous fetal heart rate from ΔT_s + ΔT_va (NOT peak-counted).

    Clamp matches the regulation module: T ∈ [0.24, 1.5] s = [40, 250] bpm,
    chosen to cover the full physiologic UCO range (severe decels to 40 bpm,
    overshoot tachy to 250 bpm).
    """
    T = p.reg.T_0 + r.series("DT_s") + r.series("DT_va")
    T = np.clip(T, 0.24, 1.5)
    return 60.0 / T


def compute_ph(r: SimResult, p: Parameters | None = None) -> np.ndarray:
    """V2.3: pH from Henderson-Hasselbalch (HCO3_nc + PCO2_nc) when available.

    Falls back to pH-from-H_nc for traces that pre-date V2.3 (no HCO3_nc column).
    """
    if p is None:
        p = Parameters()
    if "HCO3_nc" in r.state_names:
        HCO3 = r.series("HCO3_nc")
        PCO2 = compute_pco2(r, p)
        return np.array([ph_from_hco3_pco2(h, pc, p.met) for h, pc in zip(HCO3, PCO2)])
    return np.array([ph_from_h(h) for h in r.series("H_nc")])


def compute_pco2(r: SimResult, p: Parameters) -> np.ndarray:
    return np.array([pco2_from_co2(c, p.met) for c in r.series("CO2_nc")])


def compute_bd(r: SimResult, p: Parameters) -> np.ndarray:
    """V2.3: BD from HCO3 (Stewart-style) when available, else Wang Eq 55."""
    if "HCO3_nc" in r.state_names:
        HCO3 = r.series("HCO3_nc")
        pH = compute_ph(r, p)
        return np.array([bd_from_hco3(h, ph) for h, ph in zip(HCO3, pH)])
    pH = compute_ph(r, p)
    PCO2 = compute_pco2(r, p)
    return np.array([base_deficit(ph, pc) for ph, pc in zip(pH, PCO2)])


# --------------------------------------------------------------------------- #
# Fig 4 — FHR & MABP for 1:2.5 vs 1:5 over 4 h
# --------------------------------------------------------------------------- #


def plot_fig4(
    r_1to2p5: SimResult,
    r_1to5: SimResult,
    out_path: str | Path,
    p: Parameters | None = None,
    occluders: tuple | None = None,
) -> None:
    if p is None:
        p = Parameters()
    rs = (r_1to2p5, r_1to5)
    labels = ("1:2.5 UCO", "1:5 UCO")
    uco = occluders is not None
    nrows = 3 if uco else 2
    # sharey="row" → both columns of each modality share one calibrated y-axis.
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 7 + 2 * uco), sharex="col", sharey="row")

    for col, (r, label) in enumerate(zip(rs, labels)):
        t_min = r.t / 60.0
        axes[0, col].plot(t_min, compute_fhr_bpm(r, p), lw=0.7, color="C0")
        axes[0, col].set_ylabel("FHR (bpm)")
        axes[0, col].set_title(label)

        axes[1, col].plot(t_min, r.series("p_a_bar"), lw=0.7, color="C3")
        axes[1, col].set_ylabel("MABP (mmHg)")
        if not uco:
            axes[1, col].set_xlabel("time (min)")
        if uco:
            _plot_uco_row(axes[2, col], occluders[col], r.t)

    axes[0, 0].set_ylim(*FHR_YLIM)   # shared across columns via sharey="row"
    axes[1, 0].set_ylim(*MABP_YLIM)
    fig.suptitle("Wang Fig 4 reproduction — FHR & MABP, 4 h UCO scenarios", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig 6 — pH / lactate / PCO2 / BD for 1:2.5 vs 1:5
# --------------------------------------------------------------------------- #


def plot_fig6(
    r_1to2p5: SimResult,
    r_1to5: SimResult,
    out_path: str | Path,
    p: Parameters | None = None,
    occluders: tuple | None = None,
) -> None:
    if p is None:
        p = Parameters()
    rs = (r_1to2p5, r_1to5)
    labels = ("1:2.5 UCO", "1:5 UCO")
    uco = occluders is not None
    nrows = 5 if uco else 4
    fig, axes = plt.subplots(nrows, 2, figsize=(11, 10 + 2 * uco), sharex="col", sharey="row")

    for col, (r, label) in enumerate(zip(rs, labels)):
        t_min = r.t / 60.0
        axes[0, col].plot(t_min, compute_ph(r), color="C0")
        axes[0, col].set_ylabel("pH")
        axes[0, col].set_title(label)

        axes[1, col].plot(t_min, r.series("LA_nc"), color="C1")
        axes[1, col].set_ylabel("[LA] (mM)")

        axes[2, col].plot(t_min, compute_pco2(r, p), color="C2")
        axes[2, col].set_ylabel("PCO₂ (mmHg)")

        axes[3, col].plot(t_min, compute_bd(r, p), color="C3")
        axes[3, col].set_ylabel("BD (mEq/L)")
        if not uco:
            axes[3, col].set_xlabel("time (min)")
        if uco:
            _plot_uco_row(axes[4, col], occluders[col], r.t)

    axes[0, 0].set_ylim(*PH_YLIM)   # shared across columns via sharey="row"
    fig.suptitle("Wang Fig 6 reproduction — pH / LA / PCO₂ / BD, 4 h UCO", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig 5 — Variable-frequency / variable-degree FHR & MABP
# --------------------------------------------------------------------------- #


def plot_fig5(
    r_var_freq: SimResult,
    r_var_deg: SimResult,
    out_path: str | Path,
    p: Parameters | None = None,
    occluders: tuple | None = None,
) -> None:
    if p is None:
        p = Parameters()
    rs = (r_var_freq, r_var_deg)
    labels = ("Variable frequency", "Variable degree")
    uco = occluders is not None
    nrows = 3 if uco else 2
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 7 + 2 * uco), sharex="col", sharey="row")

    for col, (r, label) in enumerate(zip(rs, labels)):
        t_min = r.t / 60.0
        axes[0, col].plot(t_min, compute_fhr_bpm(r, p), lw=0.7, color="C0")
        axes[0, col].set_ylabel("FHR (bpm)")
        axes[0, col].set_title(label)
        for h in (60, 120, 180):
            axes[0, col].axvline(h, color="gray", ls="--", lw=0.4)

        axes[1, col].plot(t_min, r.series("p_a_bar"), lw=0.7, color="C3")
        axes[1, col].set_ylabel("MABP (mmHg)")
        if not uco:
            axes[1, col].set_xlabel("time (min)")
        for h in (60, 120, 180):
            axes[1, col].axvline(h, color="gray", ls="--", lw=0.4)
        if uco:
            _plot_uco_row(axes[2, col], occluders[col], r.t)

    axes[0, 0].set_ylim(*FHR_YLIM)
    axes[1, 0].set_ylim(*MABP_YLIM)
    fig.suptitle("Wang Fig 5 reproduction — variable UCO patterns, 4 h", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig 7 — pH/lactate/PCO2/BD for variable patterns
# --------------------------------------------------------------------------- #


def plot_fig7(
    r_var_freq: SimResult,
    r_var_deg: SimResult,
    out_path: str | Path,
    p: Parameters | None = None,
    occluders: tuple | None = None,
) -> None:
    if p is None:
        p = Parameters()
    rs = (r_var_freq, r_var_deg)
    labels = ("Variable frequency", "Variable degree")
    uco = occluders is not None
    nrows = 5 if uco else 4
    fig, axes = plt.subplots(nrows, 2, figsize=(11, 10 + 2 * uco), sharex="col", sharey="row")

    for col, (r, label) in enumerate(zip(rs, labels)):
        t_min = r.t / 60.0
        axes[0, col].plot(t_min, compute_ph(r), color="C0")
        axes[0, col].set_ylabel("pH")
        axes[0, col].set_title(label)

        axes[1, col].plot(t_min, r.series("LA_nc"), color="C1")
        axes[1, col].set_ylabel("[LA] (mM)")

        axes[2, col].plot(t_min, compute_pco2(r, p), color="C2")
        axes[2, col].set_ylabel("PCO₂ (mmHg)")

        axes[3, col].plot(t_min, compute_bd(r, p), color="C3")
        axes[3, col].set_ylabel("BD (mEq/L)")
        if not uco:
            axes[3, col].set_xlabel("time (min)")
        if uco:
            _plot_uco_row(axes[4, col], occluders[col], r.t)

    axes[0, 0].set_ylim(*PH_YLIM)   # shared across columns via sharey="row"
    fig.suptitle("Wang Fig 7 reproduction — variable UCO, metabolic time-courses", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Interactive (Plotly) cardiovascular figure — zoomable FHR & MABP
# --------------------------------------------------------------------------- #


def plot_cv_plotly(
    r_a: SimResult,
    r_b: SimResult,
    labels: tuple[str, str],
    out_html: str | Path,
    p: Parameters | None = None,
    title: str = "Cardiovascular response (interactive)",
) -> None:
    """Write an interactive Plotly HTML: FHR (top) & MABP (bottom) for two
    scenarios side by side, zoom/pan enabled, y-axes shared per modality.

    Beat-to-beat detail is dense over 4 h, so the static PNGs stay the default;
    this HTML lets you zoom into individual decelerations.
    """
    from plotly.subplots import make_subplots  # local import → optional dep

    if p is None:
        p = Parameters()
    fig = make_subplots(
        rows=2, cols=2, shared_xaxes=True, shared_yaxes="rows",
        subplot_titles=[labels[0], labels[1], "", ""],
        vertical_spacing=0.08, horizontal_spacing=0.06,
    )
    for col, r in enumerate((r_a, r_b), start=1):
        t_min = r.t / 60.0
        fig.add_scatter(x=t_min, y=compute_fhr_bpm(r, p), mode="lines",
                        line=dict(color="#2980b9", width=0.8), name="FHR", row=1, col=col,
                        showlegend=False)
        fig.add_scatter(x=t_min, y=r.series("p_a_bar"), mode="lines",
                        line=dict(color="#c0392b", width=0.8), name="MABP", row=2, col=col,
                        showlegend=False)
    fig.update_yaxes(title_text="FHR (bpm)", range=list(FHR_YLIM), row=1, col=1)
    fig.update_yaxes(range=list(FHR_YLIM), row=1, col=2)
    fig.update_yaxes(title_text="MABP (mmHg)", range=list(MABP_YLIM), row=2, col=1)
    fig.update_yaxes(range=list(MABP_YLIM), row=2, col=2)
    fig.update_xaxes(title_text="time (min)", row=2, col=1)
    fig.update_xaxes(title_text="time (min)", row=2, col=2)
    fig.update_layout(title=title, template="plotly_white", height=650, width=1100)
    fig.write_html(str(out_html), include_plotlyjs="cdn")
