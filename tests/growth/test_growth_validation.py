"""P-Growth — full-sim validation of GA-scaled baselines.

Runs short no-occlusion baselines at term and preterm and asserts the
invariants / trend DIRECTIONS that hold robustly (the substrate is fetal
sheep, so we validate to direction + physiologic band, not absolute human
values). The reporting CLI with the 28/34/40-wk table is
scripts/validate_p_growth.py.

These run the solver, so they are slower than the param-level growth tests
(~seconds each + one-time Numba JIT). Findings observed during validation and encoded
below: all GA baselines are integrator-stable; CO falls toward preterm; MABP
falls toward preterm (down to ~26 mmHg at 28 wk); pH stays ~7.47. FHR is NOT
asserted monotonic — iHRV beat-to-beat noise on a short run makes the mid-GA
point noisy; we assert only a physiologic band.
"""
from __future__ import annotations

import numpy as np
import pytest

from labor_sim.glycolysis import ph_from_hco3_pco2
from labor_sim.growth import scale_to_gestation_fraction
from labor_sim.metabolic import pco2_from_co2
from labor_sim.occluder import Occluder
from labor_sim.parameters import Parameters
from labor_sim.rhs_backend import NumbaRHSBackend
from labor_sim.scenarios import Scenario
from labor_sim.simulate import simulate

DUR = 90.0


def _run(g_frac: float) -> dict:
    params = scale_to_gestation_fraction(Parameters(), g_frac)
    scn = Scenario(name=f"g{g_frac}", duration_s=DUR, occluder=Occluder(events=[]), params=params)
    t_eval = np.arange(0.0, DUR + 1e-9, 0.1)
    r = simulate(scenario=scn, t_eval=t_eval, backend=NumbaRHSBackend(),
                 detect_beats=True, max_step=0.05, rtol=1e-4, atol=1e-6)
    rr = r.rr_ms
    fhr = float(60000.0 / np.mean(rr[len(rr) // 2:])) if rr.size >= 4 else float("nan")
    mabp = float(np.mean(r.series("p_a_bar")[len(t_eval) // 2:]))
    vhf = r.series("V_h_f")
    sv = float(np.max(vhf[t_eval >= DUR - 10.0]) - np.min(vhf[t_eval >= DUR - 10.0]))
    HCO3 = float(np.mean(r.series("HCO3_nc")[len(t_eval) // 2:]))
    CO2 = float(np.mean(r.series("CO2_nc")[len(t_eval) // 2:]))
    pH = ph_from_hco3_pco2(HCO3, pco2_from_co2(CO2, params.met), params.met)
    return dict(ok=bool(r.success and np.all(np.isfinite(r.y))),
                fhr=fhr, mabp=mabp, co=sv * fhr, pH=pH)


@pytest.fixture(scope="module")
def baselines():
    return {"term": _run(1.0), "preterm": _run(0.70)}  # ~40 wk vs ~28 wk


def test_all_baselines_integrator_stable(baselines):
    # The central risk: do the scaled params (steep -0.90 cerebral, timing
    # rescale, umbilical R/C) integrate without NaN/stall?
    assert baselines["term"]["ok"]
    assert baselines["preterm"]["ok"]


def test_cardiac_output_falls_toward_preterm(baselines):
    # van Willigen Fig 7 direction: CO scales DOWN preterm.
    assert baselines["preterm"]["co"] < baselines["term"]["co"]


def test_mabp_falls_toward_preterm_but_stays_positive(baselines):
    # MABP falls preterm (smaller heart, higher resistance) and stays well above 0.
    # NOTE: ~26 mmHg at 28 wk — see the placental-resistance discussion.
    assert baselines["preterm"]["mabp"] < baselines["term"]["mabp"]
    assert baselines["preterm"]["mabp"] > 15.0


def test_term_mabp_physiologic(baselines):
    assert 35.0 <= baselines["term"]["mabp"] <= 45.0


def test_fhr_physiologic_band_all_ga(baselines):
    # Not asserted monotonic (iHRV noise); just a physiologic fetal band.
    for b in baselines.values():
        assert 120.0 <= b["fhr"] <= 165.0


def test_ph_physiologic_no_occlusion(baselines):
    for b in baselines.values():
        assert 7.30 <= b["pH"] <= 7.50
