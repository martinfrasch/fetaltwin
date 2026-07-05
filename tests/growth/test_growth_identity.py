"""P-Growth — scaffolding + identity guarantee.

These tests pin the contract that keeps term runs off-path: scaling to term
(``g_frac == 1.0``) returns parameters equal to the base field-by-field, a new
object is always returned (base never mutated), and — while the exponent
registry is empty — scaling is an identity for every ``g_frac``.

When the scaling laws are present, the "empty-registry no-op" tests below will
be replaced by value tests; the identity-at-term and no-mutation guarantees
must continue to hold.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from labor_sim import growth
from labor_sim.growth import (
    GrowthScaler,
    scale_to_gestation_fraction,
    scale_to_mass,
)
from labor_sim.parameters import Parameters


def _params_equal(a: Parameters, b: Parameters) -> bool:
    """Field-by-field equality via the flat param array + dict (robust to floats)."""
    return a == b and np.array_equal(a.to_array(), b.to_array()) and a.to_dict() == b.to_dict()


def test_identity_at_term_field_by_field():
    base = Parameters()
    scaled = scale_to_gestation_fraction(base, 1.0)
    assert _params_equal(scaled, base)


def test_scale_returns_new_object_and_does_not_mutate_base():
    base = Parameters()
    snapshot = copy.deepcopy(base)
    scaled = scale_to_gestation_fraction(base, 1.0)
    assert scaled is not base
    assert scaled.cv is not base.cv  # deep copy, not a shared sub-dataclass
    # Mutating the result must not touch the base.
    scaled.cv.c_h_f *= 2.0
    assert _params_equal(base, snapshot)


def test_registry_keys_and_laws_valid():
    # Every registry key must resolve to a real param field, and every law must
    # be known — guards against typos as later rows are added.
    base = Parameters()
    for dotted, (law, gamma) in growth.GROWTH_EXPONENTS.items():
        assert law in (growth.WEIGHT_LAW, growth.CYCLE_LAW), (dotted, law)
        assert isinstance(growth._get_dotted(base, dotted), float)  # resolves


def test_nonterm_scales_but_does_not_mutate_base():
    # With a populated registry, g_frac < 1.0 genuinely scales registered params,
    # and the base is left untouched (new deep copy).
    base = Parameters()
    snapshot = copy.deepcopy(base)
    scaled = scale_to_gestation_fraction(base, 0.7)
    assert _params_equal(base, snapshot)            # base untouched
    assert not _params_equal(scaled, base)          # something actually changed
    assert scaled.cv.c_h_f != base.cv.c_h_f         # a registered param moved


@pytest.mark.parametrize("bad", [-0.1, 0.0, 1.01, 2.0])
def test_out_of_range_gfrac_raises(bad):
    with pytest.raises(ValueError):
        scale_to_gestation_fraction(Parameters(), bad)


def test_scale_to_mass_at_term_anchors_is_identity():
    base = Parameters()
    s = GrowthScaler()
    scaled = scale_to_mass(base, w_kg=s.w_term_kg, f_hr_bpm=s.f_hr_term_bpm)
    assert _params_equal(scaled, base)


@pytest.mark.parametrize("w,f", [(0.0, 140.0), (-1.0, 140.0), (3.0, 0.0), (3.0, -5.0)])
def test_scale_to_mass_nonpositive_raises(w, f):
    with pytest.raises(ValueError):
        scale_to_mass(Parameters(), w, f)


def test_custom_anchors_are_held():
    s = GrowthScaler(w_term_kg=4.0, f_hr_term_bpm=160.0)
    assert s.w_term_kg == 4.0 and s.f_hr_term_bpm == 160.0
    # Term is still identity regardless of anchors.
    base = Parameters()
    assert _params_equal(s.scale(base, g_frac=1.0), base)
