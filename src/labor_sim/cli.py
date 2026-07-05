"""Command-line interface for labor_sim.

Entry point installed via pyproject.toml as ``labor-sim``.

Subcommands
-----------
    labor-sim run CONFIG_YAML [--out OUT_DIR]
        Run a single scenario. Writes an atomic checkpoint CSV after every
        simulated chunk so a crash mid-run leaves you with the data accrued
        so far. On success, the `.partial.csv` is renamed to the final CSV.

    labor-sim figs [--out OUT_DIR]
        Run all 5 paper scenarios and produce Wang Figs 4-7 reproductions.
        Each scenario is checkpointed independently.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .plotting import (
    compute_bd,
    compute_fhr_bpm,
    compute_pco2,
    compute_ph,
    plot_fig4,
    plot_fig5,
    plot_fig6,
    plot_fig7,
)
from .scenarios import load_scenario
from .simulate import SimResult, simulate_chunked


def _result_to_dataframe(r: SimResult, params) -> pd.DataFrame:
    """Materialise a SimResult plus derived metrics into a flat DataFrame.

    Used both during per-chunk checkpointing and for the final CSV write.
    """
    df = pd.DataFrame({"t_s": r.t})
    for sname in r.state_names:
        df[sname] = r.series(sname)
    df["FHR_bpm"] = compute_fhr_bpm(r, params)
    df["pH"] = compute_ph(r)
    df["PCO2_mmHg"] = compute_pco2(r, params)
    df["BD_mEqL"] = compute_bd(r, params)
    return df


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write `df` to `path` atomically (tmp then rename)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _write_rr_csv(r: SimResult, path: Path) -> None:
    """V2.1: write beat-to-beat RR series. No-op if no beats were detected."""
    if r.beat_times.size < 2:
        return
    rr_ms = np.diff(r.beat_times) * 1000.0
    df = pd.DataFrame(
        {
            "beat_idx": np.arange(1, len(r.beat_times)),
            "t_beat_s": r.beat_times[1:],
            "RR_ms": rr_ms,
        }
    )
    _atomic_write_csv(df, path)


def _write_pulsatile_csv(r: SimResult, path: Path) -> None:
    """V2.1: write high-rate pulsatile MABP (p_a) series."""
    if r.pulsatile_t.size == 0:
        return
    df = pd.DataFrame({"t_s": r.pulsatile_t, "p_a_mmHg": r.pulsatile_p_a})
    _atomic_write_csv(df, path)


def _run_one(
    config_path: Path,
    out_dir: Path,
    sample_period_s: float = 5.0,
    max_step: float = 0.2,
    chunk_s: float = 60.0,
    pulsatile_hz: float = 0.0,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    method: str = "BDF",
):
    """Run one scenario with atomic per-chunk checkpointing.

    Checkpoint policy
    -----------------
    After each simulated chunk, the cumulative time-series is atomically
    written to `<out>/<scenario>.partial.csv` (write-then-rename, so an
    interrupted write never leaves a corrupt file). On successful run
    completion, the partial file is renamed to `<scenario>.csv`. If the
    process is killed mid-run, the `.partial.csv` is left in place with
    whatever data accumulated up to the last checkpoint — re-analyse or
    re-run from there.
    """
    scn = load_scenario(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_csv = out_dir / f"{scn.name}.csv"
    partial_csv = out_dir / f"{scn.name}.partial.csv"
    rr_csv = out_dir / f"{scn.name}_RR.csv"
    pulsatile_csv = out_dir / f"{scn.name}_MABP_pulsatile.csv"
    # Clear any stale partial from a previous run with the same name.
    partial_csv.unlink(missing_ok=True)
    pulsatile_period = 1.0 / pulsatile_hz if pulsatile_hz > 0 else None

    print(
        f"[{scn.name}] {scn.duration_s/60:.0f} min, "
        f"{scn.occluder.event_count()} events, chunk={chunk_s:.0f}s — "
        f"checkpoint → {partial_csv.name}",
        flush=True,
    )

    t0 = time.time()

    def _checkpoint(progress: float, partial: SimResult) -> None:
        df = _result_to_dataframe(partial, scn.params)
        _atomic_write_csv(df, partial_csv)
        # V2.1: checkpoint RR/pulsatile alongside the main partial too.
        _write_rr_csv(partial, rr_csv)
        _write_pulsatile_csv(partial, pulsatile_csv)
        elapsed = time.time() - t0
        eta = elapsed * (1 - progress) / progress if progress > 0 else float("inf")
        print(
            f"  [{progress*100:5.1f}%] checkpoint at sim t={partial.t[-1]/60:.1f}min "
            f"(elapsed {elapsed:6.1f}s, ETA {eta:6.1f}s) → {partial_csv.name}",
            flush=True,
        )

    # Drive the simulation; `simulate_chunked` calls _checkpoint after each chunk.
    final = None
    for _, partial in simulate_chunked(
        scn,
        chunk_s=chunk_s,
        sample_period_s=sample_period_s,
        max_step=max_step,
        rtol=rtol,
        atol=atol,
        method=method,
        on_chunk=_checkpoint,
        pulsatile_sample_period_s=pulsatile_period,
    ):
        final = partial

    dt = time.time() - t0
    if final is None:
        print(f"  → no data produced (scenario duration too short?)", flush=True)
        return scn, None

    # Promote partial → final CSV atomically, then remove the .partial marker.
    df = _result_to_dataframe(final, scn.params)
    _atomic_write_csv(df, final_csv)
    _write_rr_csv(final, rr_csv)
    _write_pulsatile_csv(final, pulsatile_csv)
    partial_csv.unlink(missing_ok=True)
    extras = []
    if final.beat_times.size >= 2:
        extras.append(f"{rr_csv.name} ({len(final.beat_times)} beats)")
    if final.pulsatile_t.size > 0:
        extras.append(f"{pulsatile_csv.name} ({len(final.pulsatile_t)} samples)")
    extras_str = (", " + ", ".join(extras)) if extras else ""
    print(
        f"  → {dt:.1f}s wall, success={final.success}, wrote {final_csv.name}{extras_str}",
        flush=True,
    )
    return scn, final


def cmd_run(args: argparse.Namespace) -> int:
    _run_one(
        Path(args.config),
        Path(args.out),
        sample_period_s=args.sample_period_s,
        max_step=args.max_step,
        chunk_s=args.chunk_s,
        pulsatile_hz=args.pulsatile_hz,
        rtol=args.rtol,
        atol=args.atol,
        method=args.method,
    )
    return 0


def cmd_figs(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs = {
        "baseline": "baseline.yaml",
        "uco_1to2p5_complete": "uco_1to2p5_complete.yaml",
        "uco_1to5_complete": "uco_1to5_complete.yaml",
        "uco_variable_frequency": "uco_variable_frequency.yaml",
        "uco_variable_degree": "uco_variable_degree.yaml",
    }
    results = {}
    cfg_dir = Path(args.configs)
    for name, fname in cfgs.items():
        scn, r = _run_one(
            cfg_dir / fname,
            out_dir,
            sample_period_s=args.sample_period_s,
            max_step=args.max_step,
            chunk_s=args.chunk_s,
            pulsatile_hz=args.pulsatile_hz,
            rtol=args.rtol,
            atol=args.atol,
            method=args.method,
        )
        results[name] = (scn, r)

    print("[plot] Fig 4...", flush=True)
    plot_fig4(
        results["uco_1to2p5_complete"][1],
        results["uco_1to5_complete"][1],
        out_dir / "fig4.png",
        results["uco_1to2p5_complete"][0].params,
    )
    print("[plot] Fig 5...", flush=True)
    plot_fig5(
        results["uco_variable_frequency"][1],
        results["uco_variable_degree"][1],
        out_dir / "fig5.png",
        results["uco_variable_frequency"][0].params,
    )
    print("[plot] Fig 6...", flush=True)
    plot_fig6(
        results["uco_1to2p5_complete"][1],
        results["uco_1to5_complete"][1],
        out_dir / "fig6.png",
        results["uco_1to2p5_complete"][0].params,
    )
    print("[plot] Fig 7...", flush=True)
    plot_fig7(
        results["uco_variable_frequency"][1],
        results["uco_variable_degree"][1],
        out_dir / "fig7.png",
        results["uco_variable_frequency"][0].params,
    )
    print(f"\nDone. Outputs in {out_dir}/", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="labor-sim", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_solver_args(p):
        p.add_argument(
            "--chunk-s",
            dest="chunk_s",
            type=float,
            default=60.0,
            help="Simulated seconds per chunk / checkpoint period (default: 60).",
        )
        p.add_argument(
            "--sample-period-s",
            dest="sample_period_s",
            type=float,
            default=5.0,
            help="Output sample spacing in simulated seconds (default: 5).",
        )
        p.add_argument(
            "--max-step",
            dest="max_step",
            type=float,
            default=0.2,
            help="Solver max internal step in seconds (default: 0.2).",
        )
        p.add_argument(
            "--pulsatile-hz",
            dest="pulsatile_hz",
            type=float,
            default=0.0,
            help=(
                "Sample rate (Hz) for {scn}_MABP_pulsatile.csv. 0 disables "
                "(default). 100 Hz is the intended HRV/MABP-variability "
                "use case; 1 h ≈ 5 MB CSV."
            ),
        )
        p.add_argument(
            "--rtol",
            dest="rtol",
            type=float,
            default=1e-6,
            help=(
                "Solver relative tolerance (default: 1e-6). For long "
                "metabolic/decompensation runs where the pH trajectory matters "
                "more than beat-level MABP precision, 1e-4 gives a ~3.25× BDF "
                "speed-up (ΔpH ~5e-4, ΔMABP ~1.2 mmHg)."
            ),
        )
        p.add_argument(
            "--atol",
            dest="atol",
            type=float,
            default=1e-8,
            help="Solver absolute tolerance (default: 1e-8; use 1e-6 with --rtol 1e-4).",
        )
        p.add_argument(
            "--method",
            dest="method",
            default="BDF",
            help="ODE solver method (default: BDF; LSODA ~1.96× w/ near-exact hemodynamics).",
        )

    p_run = sub.add_parser("run", help="run a single scenario")
    p_run.add_argument("config", help="path to scenario YAML")
    p_run.add_argument("--out", default="output", help="output directory")
    _add_solver_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_figs = sub.add_parser("figs", help="reproduce paper figures")
    p_figs.add_argument("--out", default="output", help="output directory")
    p_figs.add_argument("--configs", default="configs", help="config directory")
    _add_solver_args(p_figs)
    p_figs.set_defaults(func=cmd_figs)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
