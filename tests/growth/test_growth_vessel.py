"""P-Growth — vessel scaling (van Willigen Table 4).

Umbilical-cord vessels get the derived geometry exponents (Poiseuille R, thin-tube
C) with the tau_RC consistency gate; the fetal artery/vein compliances get the
S_a/S_v stiffness exponents. The placental resistance (-1.50) is deliberately NOT
wired (its only labor_sim candidate R_ivs is maternal). This module also
holds the authoritative EXACT-registry pin (the vessel rows are the last
registry-expanding step). Full-sim validation of the resulting hemodynamics is
covered separately.
"""
from __future__ import annotations

import pytest

from labor_sim import growth
from labor_sim.growth import GrowthScaler, WEIGHT_LAW, scale_to_gestation_fraction
from labor_sim.parameters import Parameters

# The vessel rows. Derived umbilical exponents reference the computed
# constants (their numeric values -0.74/+1.59 are independently pinned with
# tolerance in test_derived_umbilical_exponents, to avoid float-equality flakiness).
EXPECTED_VESSEL: dict[str, tuple[str, float]] = {
    "cv.R_um_a": (WEIGHT_LAW, growth._GAMMA_R_UM),
    "cv.R_um_v": (WEIGHT_LAW, growth._GAMMA_R_UM),
    "cv.C_um": (WEIGHT_LAW, growth._GAMMA_C_UM),
    "cv.C_a": (WEIGHT_LAW, 0.33),
    "cv.C_v": (WEIGHT_LAW, 0.13),
}


def test_derived_umbilical_exponents():
    # R ∝ η·l/a^4 -> -0.74 ; C ∝ a^3·l/(E·h) -> +1.59.
    assert growth._GAMMA_R_UM == pytest.approx(0.25 + 0.33 - 4 * 0.33, abs=1e-9)
    assert growth._GAMMA_R_UM == pytest.approx(-0.74, abs=1e-9)
    assert growth._GAMMA_C_UM == pytest.approx(3 * 0.33 + 0.33 + 0.60 - 0.33, abs=1e-9)
    assert growth._GAMMA_C_UM == pytest.approx(1.59, abs=1e-9)


def test_tau_rc_consistency_gate():
    # R·C product exponent must match van Willigen's directly-reported tau_RC
    # (+0.80, Table 5) within a small tolerance — internal sanity check.
    tau_rc = growth._GAMMA_R_UM + growth._GAMMA_C_UM
    assert tau_rc == pytest.approx(0.85, abs=1e-9)
    assert abs(tau_rc - 0.80) <= 0.10


def test_vessel_rows_present_and_correct():
    assert EXPECTED_VESSEL.items() <= growth.GROWTH_EXPONENTS.items()


@pytest.mark.parametrize("g_frac", [0.7, 0.85])
def test_each_vessel_param_scaled_by_gamma(g_frac):
    base = Parameters()
    s = GrowthScaler()
    scaled = s.scale(base, g_frac=g_frac)
    wr = s.weight_ratio(g_frac)
    for dotted, (_law, gamma) in EXPECTED_VESSEL.items():
        expected = growth._get_dotted(base, dotted) * wr**gamma
        assert growth._get_dotted(scaled, dotted) == pytest.approx(expected, rel=1e-12)


def test_vessel_spot_values_at_gfrac_070():
    scaled = scale_to_gestation_fraction(Parameters(), 0.7)
    assert scaled.cv.R_um_a == pytest.approx(11.8649, abs=1e-3)  # 5.236·wr^-0.74
    assert scaled.cv.R_um_v == pytest.approx(0.03399, abs=1e-5)  # 0.015·wr^-0.74
    assert scaled.cv.C_um == pytest.approx(0.18970, abs=1e-4)    # 1.1·wr^+1.59
    assert scaled.cv.C_a == pytest.approx(0.55547, abs=1e-4)     # 0.8·wr^+0.33
    assert scaled.cv.C_v == pytest.approx(3.03150, abs=1e-4)     # 3.5·wr^+0.13


def test_preterm_vessel_directions():
    base = Parameters()
    s = scale_to_gestation_fraction(base, 0.7)
    # Smaller preterm vessels: higher umbilical resistance, lower compliance.
    assert s.cv.R_um_a > base.cv.R_um_a and s.cv.R_um_v > base.cv.R_um_v
    assert s.cv.C_um < base.cv.C_um
    assert s.cv.C_a < base.cv.C_a and s.cv.C_v < base.cv.C_v


def test_placental_maternal_resistance_not_scaled():
    # R_ivs is the MATERNAL uteroplacental resistance (not scaled with fetal
    # size); the placental -1.50 row is intentionally absent.
    base = Parameters()
    s = scale_to_gestation_fraction(base, 0.7)
    assert s.cv.R_ivs == base.cv.R_ivs
    assert "cv.R_ivs" not in growth.GROWTH_EXPONENTS


def test_registry_is_complete_and_exact():
    # AUTHORITATIVE pin of the FULL registry (the vessel rows are the last
    # registry-expanding step). If a future change adds/removes/edits a row, update this set.
    full = {
        # cardiac + systemic resistance
        "cv.c_h_f": (WEIGHT_LAW, 0.38),
        "cv.a_h": (WEIGHT_LAW, 0.60),
        "cv.b_h": (WEIGHT_LAW, 1.00),
        "reg.T_0": ("cycle", 1.00),
        "cv.t_max": ("cycle", 1.00),
        "cv.t_min": ("cycle", 1.00),
        "cv.theta": ("cycle", -1.00),
        "cv.phi": ("cycle", -1.00),
        "cv.R_c_a_0": (WEIGHT_LAW, -0.90),
        "reg.R_c_a_min": (WEIGHT_LAW, -0.90),
        "reg.R_c_a_max": (WEIGHT_LAW, -0.90),
        "cv.R_nc_0": (WEIGHT_LAW, growth._GAMMA_R_NC),
        "reg.R_nc_min": (WEIGHT_LAW, growth._GAMMA_R_NC),
        "reg.R_nc_max": (WEIGHT_LAW, growth._GAMMA_R_NC),
        # vessel
        "cv.R_um_a": (WEIGHT_LAW, growth._GAMMA_R_UM),
        "cv.R_um_v": (WEIGHT_LAW, growth._GAMMA_R_UM),
        "cv.C_um": (WEIGHT_LAW, growth._GAMMA_C_UM),
        "cv.C_a": (WEIGHT_LAW, 0.33),
        "cv.C_v": (WEIGHT_LAW, 0.13),
    }
    assert dict(growth.GROWTH_EXPONENTS) == full
