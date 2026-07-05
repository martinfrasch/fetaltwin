"""P-Growth — optional gestation scaling in load_scenario (off by default).

The scenario loader gains an optional `gestation_fraction` (Approach A) or
`fetal_mass_kg` + `fetal_hr_bpm` (Approach B) field, applied BEFORE explicit
`parameters:` overrides. Absent ⇒ term, byte-identical to today. `simulate()` is
untouched. Full-sim behavior of the scaled params is covered separately.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from labor_sim.growth import scale_to_gestation_fraction, scale_to_mass
from labor_sim.parameters import Parameters
from labor_sim.scenarios import load_scenario

REPO = Path(__file__).resolve().parents[2]


def _write(tmp_path, doc) -> Path:
    p = tmp_path / "scn.yaml"
    p.write_text(yaml.safe_dump(doc))
    return p


def _same(a: Parameters, b: Parameters) -> bool:
    return (a.to_array() == b.to_array()).all() and a.to_dict() == b.to_dict()


def test_absent_field_is_term_identical(tmp_path):
    scn = load_scenario(_write(tmp_path, {"name": "t", "duration_min": 1}))
    assert _same(scn.params, Parameters())


def test_gestation_fraction_one_is_identity(tmp_path):
    scn = load_scenario(_write(tmp_path, {"gestation_fraction": 1.0}))
    assert _same(scn.params, Parameters())


def test_gestation_fraction_scales(tmp_path):
    scn = load_scenario(_write(tmp_path, {"gestation_fraction": 0.7}))
    assert _same(scn.params, scale_to_gestation_fraction(Parameters(), 0.7))
    assert scn.params.cv.c_h_f < Parameters().cv.c_h_f  # genuinely scaled


def test_committed_preterm_config_loads_and_scales():
    scn = load_scenario(REPO / "configs" / "preterm_28wk.yaml")
    assert _same(scn.params, scale_to_gestation_fraction(Parameters(), 0.70))


def test_existing_term_config_is_unchanged():
    # A real shipped config without a gestation field must stay byte-identical.
    scn = load_scenario(REPO / "configs" / "uco_1to2p5_complete.yaml")
    assert _same(scn.params, Parameters())


def test_mass_path_scales(tmp_path):
    doc = {"fetal_mass_kg": 1.2, "fetal_hr_bpm": 150.0}
    scn = load_scenario(_write(tmp_path, doc))
    assert _same(scn.params, scale_to_mass(Parameters(), 1.2, 150.0))


def test_both_axes_is_error(tmp_path):
    doc = {"gestation_fraction": 0.7, "fetal_mass_kg": 1.2, "fetal_hr_bpm": 150}
    with pytest.raises(ValueError):
        load_scenario(_write(tmp_path, doc))


def test_mass_without_hr_is_error(tmp_path):
    with pytest.raises(ValueError):
        load_scenario(_write(tmp_path, {"fetal_mass_kg": 1.2}))


def test_override_applied_after_scaling_wins(tmp_path):
    doc = {"gestation_fraction": 0.7, "parameters": {"cv.c_h_f": 0.5}}
    scn = load_scenario(_write(tmp_path, doc))
    # Override is the final say, beating the GA scaling of c_h_f.
    assert scn.params.cv.c_h_f == 0.5
    # ...while other GA-scaled fields remain scaled.
    assert scn.params.cv.b_h == pytest.approx(
        scale_to_gestation_fraction(Parameters(), 0.7).cv.b_h
    )


def test_growth_anchor_block_consumed(tmp_path):
    # Approach B with anchors == the supplied mass/HR ⇒ identity (proves the
    # growth block is parsed and feeds the scaler).
    doc = {
        "fetal_mass_kg": 3.66,
        "fetal_hr_bpm": 140.0,
        "growth": {"w_term_kg": 3.66, "f_hr_term_bpm": 140.0},
    }
    scn = load_scenario(_write(tmp_path, doc))
    assert _same(scn.params, Parameters())


def test_unknown_growth_key_raises(tmp_path):
    doc = {"gestation_fraction": 0.7, "growth": {"bogus": 1.0}}
    with pytest.raises(KeyError):
        load_scenario(_write(tmp_path, doc))
