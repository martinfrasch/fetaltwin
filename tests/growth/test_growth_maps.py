"""P-Growth — GA↔{weight, cycle} maps (van Willigen Eqs 5-6).

Validates the gestation-fraction → {weight ratio, cardiac-cycle ratio} maps and
the absolute helpers against the paper's Table-1 constants / Fig-5 numbers. No
parameter scaling is wired yet (the exponent registry is empty), so these tests
exercise the maps directly.
"""
from __future__ import annotations

import pytest

from labor_sim.growth import GrowthScaler

S = GrowthScaler()  # default anchors: w_term_kg=3.66, f_hr_term_bpm=140


# --- identity at term (load-bearing for the off-path guarantee) -------------
def test_ratios_exactly_unity_at_term():
    assert S.weight_ratio(1.0) == 1.0
    assert S.cycle_ratio(1.0) == 1.0


# --- Eq 5: fetal weight cubic ----------------------------------------------
@pytest.mark.parametrize(
    "g_frac,expected",
    [(0.5, 0.085274), (0.7, 0.331066), (0.85, 0.627119), (1.0, 1.0)],
)
def test_weight_ratio_matches_eq5(g_frac, expected):
    assert S.weight_ratio(g_frac) == pytest.approx(expected, abs=1e-5)


def test_weight_kg_reproduces_fig5_absolute():
    # van Willigen Fig 5 / plan: ~0.31 kg at g_frac=0.5 → 3.66 kg at term.
    assert S.weight_kg(0.5) == pytest.approx(0.312, abs=2e-3)
    assert S.weight_kg(1.0) == pytest.approx(3.66, abs=1e-9)


# --- Eq 6: fetal heart rate linear -----------------------------------------
@pytest.mark.parametrize(
    "g_frac,expected_bpm",
    [(0.5, 150.0), (0.7, 146.0), (0.85, 143.0), (1.0, 140.0)],
)
def test_fhr_matches_eq6(g_frac, expected_bpm):
    # Stated Table-1 constants (f1=-20, f2=160). NOTE: gives 150 at g_frac=0.5,
    # not the plan prose's "~160" — discrepancy flagged in growth.py for review.
    assert S.fhr_bpm(g_frac) == pytest.approx(expected_bpm, abs=1e-6)


@pytest.mark.parametrize(
    "g_frac,expected", [(0.5, 140.0 / 150.0), (1.0, 1.0)]
)
def test_cycle_ratio_matches_eq6(g_frac, expected):
    assert S.cycle_ratio(g_frac) == pytest.approx(expected, abs=1e-9)


# --- monotonicity / direction ----------------------------------------------
def test_weight_ratio_monotonic_increasing():
    xs = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    vals = [S.weight_ratio(x) for x in xs]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_preterm_cycle_shorter_than_term():
    # Preterm HR is higher ⇒ shorter cardiac cycle ⇒ cycle_ratio < 1.
    assert S.cycle_ratio(0.6) < S.cycle_ratio(0.9) < 1.0


# --- Approach A ↔ B numerical bridge ----------------------------------------
@pytest.mark.parametrize("g_frac", [0.55, 0.7, 0.85])
def test_mass_ratios_match_gestation_ratios(g_frac):
    # scale_to_mass derives its ratios as w/w_term and f_hr_term/f_hr; fed the
    # GA-derived mass+HR, those must equal the Approach-A ratios exactly.
    assert S.weight_kg(g_frac) / S.w_term_kg == pytest.approx(S.weight_ratio(g_frac))
    assert S.f_hr_term_bpm / S.fhr_bpm(g_frac) == pytest.approx(S.cycle_ratio(g_frac))


# --- range validation -------------------------------------------------------
@pytest.mark.parametrize("bad", [-0.1, 0.0, 1.01, 2.0])
def test_ratio_maps_reject_out_of_range(bad):
    with pytest.raises(ValueError):
        S.weight_ratio(bad)
    with pytest.raises(ValueError):
        S.cycle_ratio(bad)


# --- custom (sheep) anchors -------------------------------------------------
def test_custom_anchors_scale_absolute_not_ratio():
    sheep = GrowthScaler(w_term_kg=4.0, f_hr_term_bpm=180.0)
    # Ratios are anchor-free (pure shape) → identical to default.
    assert sheep.weight_ratio(0.7) == pytest.approx(S.weight_ratio(0.7))
    assert sheep.cycle_ratio(0.7) == pytest.approx(S.cycle_ratio(0.7))
    # Absolute helpers track the anchor.
    assert sheep.weight_kg(1.0) == pytest.approx(4.0)
    assert sheep.fhr_bpm(1.0) == pytest.approx(180.0)
