"""P-Growth — cardiac + lumped-resistance scaling (Table 2 + Eq 8 + Table 5).

Pins the first real ``GROWTH_EXPONENTS`` rows and checks each registered
parameter scales by the correct (law, gamma), with hand-computed spot values and
the "what must NOT scale" invariants. Full-sim FHR/MABP/CO validation
is covered separately, not here.
"""
from __future__ import annotations

import pytest

from labor_sim import growth
from labor_sim.growth import (
    CYCLE_LAW,
    GrowthScaler,
    WEIGHT_LAW,
    scale_to_gestation_fraction,
)
from labor_sim.parameters import Parameters

# Independent restatement of the intended scaling per parameter (NOT imported
# from the registry) so this test genuinely guards the wiring.
_G_RNC = growth._GAMMA_R_NC  # CO-weighted mean (~-0.585), computed in growth.py

EXPECTED: dict[str, tuple[str, float]] = {
    "cv.c_h_f": (WEIGHT_LAW, 0.38),
    "cv.a_h": (WEIGHT_LAW, 0.60),
    "cv.b_h": (WEIGHT_LAW, 1.00),
    "reg.T_0": (CYCLE_LAW, 1.00),
    # Eq-8 activation-timing: times +1, HR-reference rates -1.
    "cv.t_max": (CYCLE_LAW, 1.00),
    "cv.t_min": (CYCLE_LAW, 1.00),
    "cv.theta": (CYCLE_LAW, -1.00),
    "cv.phi": (CYCLE_LAW, -1.00),
    "cv.R_c_a_0": (WEIGHT_LAW, -0.90),
    "reg.R_c_a_min": (WEIGHT_LAW, -0.90),
    "reg.R_c_a_max": (WEIGHT_LAW, -0.90),
    "cv.R_nc_0": (WEIGHT_LAW, _G_RNC),
    "reg.R_nc_min": (WEIGHT_LAW, _G_RNC),
    "reg.R_nc_max": (WEIGHT_LAW, _G_RNC),
}


def test_cardiac_rows_present_and_correct():
    # The cardiac + systemic-resistance rows must be present with exactly
    # these (law, gamma). The authoritative EXACT-registry pin (full row set) lives
    # in test_growth_vessel.py, which pins the last registry-expanding step.
    assert EXPECTED.items() <= growth.GROWTH_EXPONENTS.items()


@pytest.mark.parametrize("g_frac", [0.7, 0.85])
def test_each_param_scaled_by_its_law_and_gamma(g_frac):
    base = Parameters()
    s = GrowthScaler()
    scaled = s.scale(base, g_frac=g_frac)
    wr, cr = s.weight_ratio(g_frac), s.cycle_ratio(g_frac)
    for dotted, (law, gamma) in EXPECTED.items():
        ratio = wr if law == WEIGHT_LAW else cr
        expected = growth._get_dotted(base, dotted) * ratio**gamma
        assert growth._get_dotted(scaled, dotted) == pytest.approx(expected, rel=1e-12)


def test_spot_values_at_gfrac_070():
    # Fully-numeric pin (hand-computed from base values + Eq-5/6 ratios).
    scaled = scale_to_gestation_fraction(Parameters(), 0.7)
    assert scaled.cv.c_h_f == pytest.approx(0.59130, abs=1e-4)   # 0.9·wr^0.38
    assert scaled.cv.b_h == pytest.approx(2.08711, abs=1e-4)     # 6.3041·wr
    assert scaled.cv.R_c_a_0 == pytest.approx(28.356, abs=1e-2)  # 10.485·wr^-0.90
    assert scaled.cv.R_nc_0 == pytest.approx(2.8462, abs=1e-3)   # 1.5·wr^-0.579 (CO-weighted)
    assert scaled.reg.T_0 == pytest.approx(0.28959, abs=1e-4)    # 0.302·cr
    # Eq-8 timing: time shorter preterm; HR-reference rate higher preterm.
    assert scaled.cv.t_max == pytest.approx(0.2653 * 0.95890, abs=1e-5)   # ·cr^+1
    assert scaled.cv.theta == pytest.approx(1.1364 / 0.95890, abs=1e-4)   # ·cr^-1


def test_preterm_directions():
    base = Parameters()
    s = scale_to_gestation_fraction(base, 0.7)
    assert s.cv.c_h_f < base.cv.c_h_f      # contractility lower preterm
    assert s.cv.b_h < base.cv.b_h          # smaller heart cavity preterm
    assert s.cv.R_c_a_0 > base.cv.R_c_a_0  # cerebral resistance higher preterm
    assert s.cv.R_nc_0 > base.cv.R_nc_0    # systemic resistance higher preterm
    assert s.reg.T_0 < base.reg.T_0        # shorter period ⇒ faster FHR preterm


def test_contractility_monotonic_rises_toward_term():
    base = Parameters()
    vals = [scale_to_gestation_fraction(base, g).cv.c_h_f for g in (0.6, 0.7, 0.8, 0.9, 1.0)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert vals[-1] == pytest.approx(base.cv.c_h_f)  # term == base


def test_must_not_scale_invariants():
    # GA scales the FETUS hemodynamics only.
    base = Parameters()
    s = scale_to_gestation_fraction(base, 0.7)
    # Maternal compartment is term-fixed.
    assert s.cv.c_h_m == base.cv.c_h_m
    assert s.cv.C_m_a == base.cv.C_m_a and s.cv.R_m_a == base.cv.R_m_a
    # Metabolic / acid-base untouched (this scaling is cardiac/hemodynamic only).
    assert s.to_dict()["met"] == base.to_dict()["met"]
    # Feature toggles unchanged (and iHRV stays ON by default).
    assert s.reg.ihrv_gain == base.reg.ihrv_gain == 1.0
    assert s.reg.G_chemo_brady == base.reg.G_chemo_brady
    assert s.reg.arterial_o2_fw == base.reg.arterial_o2_fw
    # Resolved decision: scale reg.T_0 only — the vestigial cv.T_0 is NOT scaled.
    assert s.cv.T_0 == base.cv.T_0
    # Dimensionless shape constants are NOT scaled (only the timing params are).
    assert s.cv.nu == base.cv.nu and s.cv.eta == base.cv.eta
    assert s.cv.n == base.cv.n and s.cv.m == base.cv.m


def test_eq8_timing_params_scaled_by_units(g_frac=0.7):
    base = Parameters()
    s = scale_to_gestation_fraction(base, g_frac)
    # Times (s) shorten preterm; HR-reference rates (1/s) rise preterm.
    assert s.cv.t_max < base.cv.t_max and s.cv.t_min < base.cv.t_min
    assert s.cv.theta > base.cv.theta and s.cv.phi > base.cv.phi


def test_rnc_exponent_is_flow_weighted_mean():
    # CO-weighted mean over the four systemic regions (~-0.579, from Rudolph &
    # Heymann 1970 CVO fractions), milder than the unweighted -0.67 because the
    # high-flow carcass has the mildest exponents.
    g = growth.GROWTH_EXPONENTS["cv.R_nc_0"][1]
    assert g == pytest.approx(-0.579, abs=3e-3)
    regions = growth._R_NC_CVO_REGIONS
    expected = sum(f * gam for f, gam in regions.values()) / sum(f for f, _ in regions.values())
    assert g == pytest.approx(expected, rel=1e-12)
    assert -0.67 < g < -0.49  # strictly between unweighted-mean and mildest region
