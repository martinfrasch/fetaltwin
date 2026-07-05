"""YAML scenario loader for labor_sim.

A scenario YAML has the structure:

    duration_min: 240
    occluder:
      segments:
        - start_min: 0
          end_min:   60
          pattern:   { occlusion_s: 60, recovery_s: 300, pass_through_pct: 0 }
        ...
    parameters:
      G_T_va_0: 0.06       # optional overrides into RegulationParams
      cv.R_nc_0: 2.0        # dotted path → which subsystem

Optional P-Growth gestational-age scaling (off by default — absent ⇒ term):

    gestation_fraction: 0.7        # Approach A: fraction of term (28 wk ≈ 0.7)
    # --- OR (Approach B, mutually exclusive) ---
    fetal_mass_kg: 1.2             # measured/target mass + HR, skips the GA→{w,T} maps
    fetal_hr_bpm: 150
    growth:                        # optional anchors (e.g. sheep term values)
      w_term_kg: 3.66
      f_hr_term_bpm: 140
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .growth import GrowthScaler, scale_to_gestation_fraction, scale_to_mass
from .occluder import Occluder
from .parameters import Parameters


@dataclass
class Scenario:
    """Compiled scenario ready for `simulate(scenario=...)`."""

    name: str
    duration_s: float
    occluder: Occluder
    params: Parameters
    pre_roll_s: float = 0.0      # seconds of baseline before the occluder fires


def _apply_overrides(params: Parameters, overrides: dict[str, Any]) -> None:
    """Apply dotted-path overrides, e.g. {'cv.R_nc_0': 2.0, 'G_T_va_0': 0.05}."""
    for key, val in overrides.items():
        if "." in key:
            ns, attr = key.split(".", 1)
            target = getattr(params, ns)
        else:
            # default to regulation namespace if no prefix
            target = params.reg
            attr = key
        if not hasattr(target, attr):
            raise KeyError(f"unknown parameter override: {key}")
        setattr(target, attr, float(val))


def _growth_scaler(data: dict[str, Any]) -> GrowthScaler | None:
    """Build a GrowthScaler from an optional ``growth:`` anchor block, else None."""
    block = data.get("growth", {}) or {}
    unknown = set(block) - {"w_term_kg", "f_hr_term_bpm"}
    if unknown:
        raise KeyError(f"unknown growth keys: {sorted(unknown)} (allowed: w_term_kg, f_hr_term_bpm)")
    kw = {k: float(v) for k, v in block.items()}
    return GrowthScaler(**kw) if kw else None


def _apply_growth_scaling(params: Parameters, data: dict[str, Any]) -> Parameters:
    """Optionally GA-scale params (P-Growth). Returns params UNCHANGED when no
    gestation field is present — the off-by-default guarantee. Scaling is applied
    BEFORE explicit ``parameters:`` overrides so an override is the final say.
    """
    g_frac = data.get("gestation_fraction")
    w_kg = data.get("fetal_mass_kg")
    f_hr = data.get("fetal_hr_bpm")
    has_mass = w_kg is not None or f_hr is not None

    if g_frac is not None and has_mass:
        raise ValueError(
            "scenario: specify EITHER gestation_fraction OR fetal_mass_kg+fetal_hr_bpm, not both"
        )
    scaler = _growth_scaler(data)
    if g_frac is not None:
        return scale_to_gestation_fraction(params, float(g_frac), scaler)
    if has_mass:
        if w_kg is None or f_hr is None:
            raise ValueError("scenario: fetal_mass_kg and fetal_hr_bpm must both be given")
        return scale_to_mass(params, float(w_kg), float(f_hr), scaler)
    return params  # no gestation field → term, byte-identical to today


def load_scenario(path: str | Path) -> Scenario:
    """Load and compile a YAML scenario."""
    path = Path(path)
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}

    name = data.get("name", path.stem)
    duration_min = float(data.get("duration_min", 240.0))
    duration_s = duration_min * 60.0
    pre_roll_s = float(data.get("pre_roll_s", 0.0))

    # Occluder
    occ_block = data.get("occluder", {}) or {}
    segments = occ_block.get("segments", []) or []
    occluder = Occluder.from_pattern(
        segments=segments,
        R_baseline=float(occ_block.get("R_baseline", 5.236)),
        transition_s=float(occ_block.get("transition_s", 0.5)),
    )

    # Parameters: build term defaults → optional P-Growth GA scaling → overrides.
    # Order matters: scale FIRST, then apply explicit overrides so a pinned field
    # wins over the GA scaling (documented contract).
    params = Parameters()
    params = _apply_growth_scaling(params, data)
    overrides = data.get("parameters", {}) or {}
    _apply_overrides(params, overrides)

    return Scenario(
        name=name,
        duration_s=duration_s,
        occluder=occluder,
        params=params,
        pre_roll_s=pre_roll_s,
    )


def baseline_scenario(duration_min: float = 240.0) -> Scenario:
    """Convenience: a no-occlusion baseline scenario."""
    return Scenario(
        name="baseline",
        duration_s=duration_min * 60.0,
        occluder=Occluder(events=[]),     # no events → R_um is constant
        params=Parameters(),
    )
