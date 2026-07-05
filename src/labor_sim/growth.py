"""P-Growth — gestational-age (GA) parameter scaling (van Willigen et al. 2024).

A layer that scales Wang's term-fetus :class:`~labor_sim.parameters.Parameters`
to other gestational ages across the second half of pregnancy, using the
allometric scaling laws of van Willigen et al. 2024 (CNM 40:e3877, Eqs 5-8;
Tables 1-6). The goal is to enable preterm scenarios *without touching the
simulate pipeline*: ``scale`` returns a NEW, deep-copied ``Parameters`` — it
never mutates the caller's term defaults — and ``simulate()`` consumes the
(possibly scaled) parameters exactly as it does today.

Design:

* **Species/GA axis (Approach A).** The scaler is driven by a *gestation
  fraction* ``g_frac ∈ (0.5, 1.0]`` (fraction of term), not absolute human
  weeks — absolute weeks are physiologically meaningless on the fetal-sheep
  substrate Wang is calibrated on. The published allometric *exponents* (the
  mass-ratio part, the classic cross-species invariant) are reused unchanged,
  and the GA-driven {weight, cycle} *ratios* are pure shape (the species-
  specific absolute anchors cancel in the ratio). The anchors (term weight
  ``w_term_kg``, term HR ``f_hr_term_bpm``) come from Wang/labor_sim and are
  used only for absolute reporting and the mass escape hatch — isolated here.
* **Approach B escape hatch.** :func:`scale_to_mass` lets a user pass a measured
  fetal mass + HR directly, skipping the (most species-specific) GA→{w,T} maps.
* **Registry as data.** The map ``dotted-param -> (law, gamma)`` lives in the
  module-level ``GROWTH_EXPONENTS`` dict (mirroring how ``PARAM_INDEX`` is
  built in ``parameters.py``), so adding or auditing a scaled parameter is a
  one-line, reviewable table edit checkable against Tables 2-5.

**Cardiac scaling.** The GA↔{w,T} maps are wired to
the first real ``GROWTH_EXPONENTS`` rows: cardiac contraction (``c_h_f`` +0.38,
``a_h`` +0.60, ``b_h`` +1.0; Table 2), the Eq-8 heart-period base (``reg.T_0``
+1.0, cycle law), cerebral resistance (``R_c_a_0`` and its autoregulation bounds,
-0.90) and the lumped systemic resistance (``R_nc_0`` + bounds, ~-0.67). So at
``g_frac < 1.0`` these parameters now scale; **term (``g_frac == 1.0``) remains
byte-identical** (every ratio is exactly 1.0). The simulate pipeline is still
unchanged and there is still no automatic scaling — a caller must explicitly ask
(``scale_to_gestation_fraction`` / ``scale_to_mass``); default runs are untouched.

The Eq-8 activation-timing params are also
wired (``cv.t_max``/``t_min`` cycle +1, ``cv.theta``/``phi`` cycle -1) and the
``R_nc`` exponent is now the FLOW-(CO-)weighted mean (~-0.579, from the published
Rudolph & Heymann 1970 fetal-lamb CVO fractions) of the Table-5 region exponents
rather than the unweighted -0.67.

**Vessel scaling (Table 4)** wires the umbilical-cord vessels — ``R_um_a`` /
``R_um_v`` (derived Poiseuille exponent -0.74) and ``C_um`` (derived thin-tube
exponent +1.59), with the tau_RC consistency gate -0.74+1.59 = +0.85 ≈ the
reported +0.80 — plus the fetal compliances ``C_a`` (+0.33) / ``C_v`` (+0.13)
from the S_a/S_v stiffness exponents. The placental resistance (-1.50) is NOT
wired: its only labor_sim candidate ``R_ivs`` is maternal (not scaled);
the fetal placental bed is lumped into ``R_um_a``. FLAGGED for review.

The scenario loader adds the optional ``gestation_fraction`` / ``fetal_mass_kg``
field in ``scenarios.load_scenario`` (scale-then-override; no-op when absent).

Full-simulation validation covers the scaled baselines (no occlusion, term +
preterm; ``scripts/validate_p_growth.py``, ``tests/growth/test_growth_validation.py``):
all GA baselines are integrator-stable, cardiac output falls toward preterm
(~1406 -> 674 ml/min, matching van Willigen Fig 7 direction), pH stays ~7.47, and
MABP falls toward preterm (term ~40 -> 28 wk ~26 mmHg). FHR is roughly right at
the extremes (term ~137, 28 wk ~143) but not cleanly monotonic on short runs
(iHRV noise). The low preterm MABP feeds the still-open placental-resistance
calibration (the -1.50 scaling row).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Mapping

from .parameters import Parameters

# Scaling-law tags used in the exponent registry. "weight" = Eq 7
# (Y = Y_40 · (w/w_40)^gamma), "cycle" = Eq 8 (X = X_40 · (T/T_40)^gamma). The
# umbilical R/C derived exponents reuse "weight" with their own
# precomputed gamma, so no extra tag is needed yet.
WEIGHT_LAW = "weight"
CYCLE_LAW = "cycle"
_KNOWN_LAWS = frozenset({WEIGHT_LAW, CYCLE_LAW})

# --- van Willigen Table 1 constants (the GA → {weight, cycle} maps) -----------
# Eq 5: fetal weight w(x) = w1·x³ + w2·x² + w3·x + w4  (kg), x = t_GA / t_40.
#   Constants from Kiserud 2017; reproduce w(0.5) ≈ 0.31 kg → w(1.0) ≈ 3.65 kg.
_W_COEFFS: tuple[float, float, float, float] = (-3.07, 14.06, -9.04, 1.70)
# Eq 6: fetal heart rate f_HR(x) = f1·x + f2  (1/min). Constants from Yigit 2016.
#   These give f_HR(1.0) = 140 bpm (term) and f_HR(0.5) = 150 bpm.
#   NOTE (discrepancy flagged for review): the plan prose says "~160 bpm @20 wk",
#   but the stated Table-1 constants (f1=-20, f2=160) give 150 at g_frac=0.5, not
#   160 (160 would need f1=-40, f2=180). We implement the stated constants; the
#   term anchor 140 is exact, and cycle_ratio is anchor-free so the identity
#   guarantee holds regardless. Resolve the prose-vs-constants question before
#   cycle scaling is wired onto real parameters.
_FHR_COEFFS: tuple[float, float] = (-20.0, 160.0)


def _weight_cubic(x: float) -> float:
    """van Willigen Eq 5 — fetal weight (kg) at gestation fraction x = t_GA/t_40."""
    w1, w2, w3, w4 = _W_COEFFS
    return w1 * x**3 + w2 * x**2 + w3 * x + w4


def _fhr_linear(x: float) -> float:
    """van Willigen Eq 6 — fetal heart rate (bpm) at gestation fraction x."""
    f1, f2 = _FHR_COEFFS
    return f1 * x + f2


# Lumped systemic non-cerebral resistance exponent. Wang collapses
# upper-body/renal/lower-body/splanchnic into one R_nc; van Willigen Table 5 gives
# the per-region weight exponents below. We combine them into ONE R_nc exponent as
# a FLOW-(cardiac-output-)WEIGHTED mean of those exponents.
#
# The CVO weights are the PUBLISHED near-term fetal-lamb cardiac-output fractions
# from Rudolph & Heymann, "Circulatory changes during growth in the fetal lamb,"
# Circ Res 1970;26(3):289-99 (DOI 10.1161/01.res.26.3.289), Results / Figs 3-4:
#   * carcass 32-40% of CVO, split lower 16-23% and upper 15-23% -> ~20% / ~19%
#   * kidneys 1.8-2.9% -> ~2%
#   * gut 5.6-5.9% (near term) + spleen ~1% -> splanchnic ~6.9%
# (Brain, placenta, lungs, myocardium are separate beds, not part of R_nc.)
# Result: flow-weighted gamma ~= -0.579 (vs the unweighted-mean -0.67); the
# high-flow carcass carries the mildest exponents, so weighting raises gamma.
_R_NC_CVO_REGIONS: dict[str, tuple[float, float]] = {
    # region:        (CVO fraction [Rudolph & Heymann 1970], vW Table-5 exponent)
    "upper_body":    (0.19, -0.49),
    "lower_body":    (0.20, -0.55),
    "renal":         (0.02, -0.79),
    "splanchnic":    (0.069, -0.85),
}
_GAMMA_R_NC: float = sum(f * g for f, g in _R_NC_CVO_REGIONS.values()) / sum(
    f for f, _ in _R_NC_CVO_REGIONS.values()
)
# Cerebral resistance (Table 5, R_6) — the steepest micro-circ scaler.
_GAMMA_R_CEREBRAL: float = -0.90

# --- Vessel scaling (van Willigen Table 4, weight law) ---
# Base geometry/material exponents (Table 4, verified against the full text):
_GAMMA_ETA: float = 0.25   # blood viscosity
_GAMMA_A0: float = 0.33    # vessel radius
_GAMMA_L: float = 0.33     # vessel length
_GAMMA_H_UC: float = 0.33  # umbilical-cord wall thickness
_GAMMA_E_UC: float = -0.60  # umbilical-cord Young's modulus
_GAMMA_S_A: float = 0.33   # fetal-artery stiffness parameter -> C_a
_GAMMA_S_V: float = 0.13   # fetal-vein stiffness parameter   -> C_v
# Derived umbilical-cord R/C exponents from the constitutive
# relations van Willigen uses, so they are checkable against Table 4:
#   Poiseuille resistance  R ∝ η·l / a^4   -> gamma_R = eta + l - 4a
#   thin-tube compliance   C ∝ a^3·l/(E·h) -> gamma_C = 3a + l - E - h
_GAMMA_R_UM: float = _GAMMA_ETA + _GAMMA_L - 4.0 * _GAMMA_A0          # = -0.74
_GAMMA_C_UM: float = 3.0 * _GAMMA_A0 + _GAMMA_L - _GAMMA_E_UC - _GAMMA_H_UC  # = +1.59
# Consistency: R·C product => tau_RC exponent = -0.74 + 1.59 = +0.85, which
# matches van Willigen's directly-reported tau_RC scaling (+0.80, Table 5) to
# within 0.05 — an internal sanity gate (asserted in the vessel tests).

#: Exponent registry: ``"cv.<field>" | "met.<field>" | "reg.<field>" -> (law, gamma)``.
#: Populated by the cardiac rows (below) and the vessel rows (Tables 4-5).
#: ``scale`` applies ``base · ratio^gamma`` per row, where ``ratio`` is
#: ``weight_ratio`` (WEIGHT_LAW, Eq 7) or ``cycle_ratio`` (CYCLE_LAW, Eq 8).
#: Every gamma here is reviewable against van Willigen Tables 2-5. Term
#: (g_frac == 1.0) is still identity because every ratio is exactly 1.0 there.
#:
#: The cardiac contraction + lumped-resistance rows and the Eq-8
#: activation-TIMING params (wired with the cycle law).
#: Units fix the exponent: t_max/t_min are TIMES (s) -> scale ∝ T (gamma +1);
#: theta/phi are heart-rate references (1/s) in the t_p(H)/p_p(H) Hill functions
#: -> scale ∝ 1/T (gamma -1). This conserves the activation SHAPE at the GA cycle
#: length (van Willigen Eq-8 intent). Full-sim validation checks morphology/stability.
GROWTH_EXPONENTS: dict[str, tuple[str, float]] = {
    # --- Cardiac contraction (van Willigen Table 2) ---
    # Contractility c (+0.38): "roughly doubles 20->40 wk". Resolved decision —
    # treat Wang's lumped c_h_f as van Willigen's c (the +0.38, not the c·sigma_a net).
    "cv.c_h_f": (WEIGHT_LAW, 0.38),
    # Unloaded passive stress sigma_f,0/sigma_r,0 (+0.60): passive ventricular
    # stiffness rises with GA. a_h is labor_sim's only passive-stiffness knob.
    "cv.a_h": (WEIGHT_LAW, 0.60),
    # Cavity volume at zero pressure V_cav,0 (+1.00 ∝ weight): heart cavity grows
    # ~linearly with body mass. b_h is the unloaded ventricular volume offset.
    "cv.b_h": (WEIGHT_LAW, 1.00),
    # --- Cardiac-cycle base (Eq 8): heart period ∝ T^1 ---
    # Resolved decision — drive FHR by scaling reg.T_0 ONLY (leave cv.T_0), so
    # term stays exactly 0.302 s and preterm gets a shorter period (faster HR).
    "reg.T_0": (CYCLE_LAW, 1.00),
    # --- Eq-8 activation-timing params (resolved: wire with cycle law) ---
    # Systolic timing TIMES (s) scale ∝ T: shorter at the faster preterm rate.
    "cv.t_max": (CYCLE_LAW, 1.00),
    "cv.t_min": (CYCLE_LAW, 1.00),
    # HR-reference rates (1/s) in t_p(H)/p_p(H) scale ∝ 1/T: higher preterm,
    # tracking the GA baseline HR so the activation morphology is conserved.
    "cv.theta": (CYCLE_LAW, -1.00),
    "cv.phi": (CYCLE_LAW, -1.00),
    # --- Micro-circulation (Table 5, Eq 7 ∝ weight) ---
    # Cerebral resistance (-0.90): base + autoregulation envelope scale together.
    "cv.R_c_a_0": (WEIGHT_LAW, _GAMMA_R_CEREBRAL),
    "reg.R_c_a_min": (WEIGHT_LAW, _GAMMA_R_CEREBRAL),
    "reg.R_c_a_max": (WEIGHT_LAW, _GAMMA_R_CEREBRAL),
    # Lumped systemic non-cerebral resistance (~-0.67, see _GAMMA_R_NC note).
    "cv.R_nc_0": (WEIGHT_LAW, _GAMMA_R_NC),
    "reg.R_nc_min": (WEIGHT_LAW, _GAMMA_R_NC),
    "reg.R_nc_max": (WEIGHT_LAW, _GAMMA_R_NC),
    # --- Vessel scaling (van Willigen Table 4) ---
    # Umbilical-CORD vessels: derived geometry exponents (R ∝ η·l/a^4, C ∝ a^3l/Eh).
    # R_um_a is the fetal umbilical arterial path (the occluded vessel); R_um_v the
    # venous return; C_um the cord compliance. The fetal placental bed is lumped
    # into R_um_a here — see the placental note below.
    "cv.R_um_a": (WEIGHT_LAW, _GAMMA_R_UM),
    "cv.R_um_v": (WEIGHT_LAW, _GAMMA_R_UM),
    "cv.C_um": (WEIGHT_LAW, _GAMMA_C_UM),
    # Fetal artery/vein compliances from the stiffness parameters S_a/S_v. Sign
    # gives the physiologic direction: smaller preterm vessels are less compliant.
    "cv.C_a": (WEIGHT_LAW, _GAMMA_S_A),
    "cv.C_v": (WEIGHT_LAW, _GAMMA_S_V),
    # NOTE — placental resistance (van Willigen R_41, -1.50) is NOT wired. Its only
    # labor_sim candidate, cv.R_ivs, is the MATERNAL uteroplacental resistance
    # (q_ivs flows maternal-arterial -> uterine; cardiovascular.py), which the
    # maternal/fetal scaling rule says not to scale with fetal GA. The fetal
    # placental bed has no separate param —
    # it is lumped into R_um_a (scaled by the cord-geometry -0.74 above). FLAGGED:
    # if preterm umbilical-placental resistance should be steeper (toward -1.50),
    # override cv.R_um_a — at the cost of the tau_RC cord-geometry consistency.
}


def _split_dotted(dotted: str) -> tuple[str, str]:
    ns, _, name = dotted.partition(".")
    if not name or ns not in ("cv", "met", "reg"):
        raise KeyError(f"growth: parameter key must be 'cv|met|reg.<field>', got {dotted!r}")
    return ns, name


def _get_dotted(params: Parameters, dotted: str) -> float:
    ns, name = _split_dotted(dotted)
    sub = getattr(params, ns)
    if not hasattr(sub, name):
        raise KeyError(f"growth: {ns!r} has no field {name!r} (key {dotted!r})")
    return getattr(sub, name)


def _set_dotted(params: Parameters, dotted: str, value: float) -> None:
    ns, name = _split_dotted(dotted)
    setattr(getattr(params, ns), name, value)


@dataclass(frozen=True)
class GrowthScaler:
    """Allometric GA scaler (van Willigen 2024). Stateless; returns new params.

    Parameters
    ----------
    w_term_kg:
        Term (g_frac = 1.0) fetal weight anchor. Default is van Willigen's
        Eq-5 value at 40 weeks; override for a sheep term mass.
    f_hr_term_bpm:
        Term fetal heart rate anchor (Eq 6 at 40 weeks).
    exponents:
        The ``dotted-param -> (law, gamma)`` registry. Defaults to a copy of
        the module-level :data:`GROWTH_EXPONENTS`.
    """

    w_term_kg: float = 3.66
    f_hr_term_bpm: float = 140.0
    exponents: Mapping[str, tuple[str, float]] = field(
        default_factory=lambda: dict(GROWTH_EXPONENTS)
    )

    # --- GA -> {weight, cycle} ratio maps (Eqs 5-6) ----------------------
    def weight_ratio(self, g_frac: float) -> float:
        """w(g_frac) / w_term — van Willigen Eq-5 *shape* on the g_frac axis.

        A pure ratio (the absolute anchor cancels), so ``weight_ratio(1.0)`` is
        exactly 1.0. This is the ``(w/w_40)`` factor for the Eq-7 weight law.
        """
        self._check_gfrac(g_frac)
        return _weight_cubic(g_frac) / _weight_cubic(1.0)

    def cycle_ratio(self, g_frac: float) -> float:
        """T(g_frac) / T_term — cardiac-cycle ratio from Eq 6.

        ``T = 60 / f_HR`` ⇒ ``T(g)/T(1) = f_HR(1)/f_HR(g)``. Pure shape, so
        ``cycle_ratio(1.0)`` is exactly 1.0. This is the ``(T/T_40)`` factor for
        the Eq-8 cardiac-cycle law. Preterm HR is higher ⇒ ratio < 1 (shorter T).
        """
        self._check_gfrac(g_frac)
        return _fhr_linear(1.0) / _fhr_linear(g_frac)

    def weight_kg(self, g_frac: float) -> float:
        """Absolute fetal weight (kg) at ``g_frac``, on the configured anchor.

        ``w_term_kg · weight_ratio(g_frac)`` — equals ``w_term_kg`` at term. With
        the default human anchor (3.66) this reproduces van Willigen's Fig-5
        absolute weights (~0.31 kg at g_frac = 0.5).
        """
        return self.w_term_kg * self.weight_ratio(g_frac)

    def fhr_bpm(self, g_frac: float) -> float:
        """Absolute fetal heart rate (bpm) at ``g_frac``, on the configured anchor.

        ``f_hr_term_bpm / cycle_ratio(g_frac)`` — equals ``f_hr_term_bpm`` at term.
        """
        return self.f_hr_term_bpm / self.cycle_ratio(g_frac)

    # --- core ------------------------------------------------------------
    @staticmethod
    def _check_gfrac(g_frac: float) -> None:
        if not (0.0 < g_frac <= 1.0):
            raise ValueError(
                f"g_frac must be in (0.0, 1.0] (fraction of term), got {g_frac!r}"
            )

    def _apply(self, base: Parameters, *, w_ratio: float, T_ratio: float) -> Parameters:
        """Deep-copy ``base`` and apply the exponent registry with the given ratios.

        Identity when both ratios are 1.0 or the registry is empty; ``base`` is
        never mutated.
        """
        scaled = copy.deepcopy(base)
        if not self.exponents or (w_ratio == 1.0 and T_ratio == 1.0):
            return scaled
        ratios = {WEIGHT_LAW: w_ratio, CYCLE_LAW: T_ratio}
        for dotted, (law, gamma) in self.exponents.items():
            if law not in _KNOWN_LAWS:
                raise KeyError(f"growth: unknown scaling law {law!r} for {dotted!r}")
            factor = ratios[law] ** gamma
            _set_dotted(scaled, dotted, _get_dotted(scaled, dotted) * factor)
        return scaled

    def scale(self, base: Parameters, *, g_frac: float) -> Parameters:
        """Return a NEW, deep-copied, GA-scaled ``Parameters`` (Approach A).

        ``g_frac == 1.0`` (or an empty exponent registry) returns an identity
        copy equal to ``base`` field-by-field. ``base`` is never mutated.
        """
        self._check_gfrac(g_frac)
        if g_frac == 1.0:
            return copy.deepcopy(base)
        return self._apply(
            base, w_ratio=self.weight_ratio(g_frac), T_ratio=self.cycle_ratio(g_frac)
        )

    def scale_to_mass(
        self, base: Parameters, *, w_kg: float, f_hr_bpm: float
    ) -> Parameters:
        """Return a NEW, deep-copied, scaled ``Parameters`` from mass+HR (Approach B).

        Skips the GA→{w,T} maps (Eqs 5-6) — the user supplies a measured/target
        fetal mass and heart rate directly. Identity when ``w_kg == w_term_kg``
        and ``f_hr_bpm == f_hr_term_bpm``.
        """
        if w_kg <= 0.0 or f_hr_bpm <= 0.0:
            raise ValueError(f"w_kg and f_hr_bpm must be positive, got {w_kg!r}, {f_hr_bpm!r}")
        # Eq-7 uses (w / w_40); Eq-8 uses (T / T_40) = f_HR_term / f_HR.
        return self._apply(
            base,
            w_ratio=w_kg / self.w_term_kg,
            T_ratio=self.f_hr_term_bpm / f_hr_bpm,
        )


def scale_to_gestation_fraction(
    base: Parameters,
    g_frac: float,
    scaler: GrowthScaler | None = None,
) -> Parameters:
    """Scale ``base`` to a gestation fraction (Approach A). ``g_frac=1.0`` -> identity.

    A NEW ``Parameters`` is returned; ``base`` is untouched, so default (term)
    runs are unaffected.
    """
    return (scaler or GrowthScaler()).scale(base, g_frac=g_frac)


def scale_to_mass(
    base: Parameters,
    w_kg: float,
    f_hr_bpm: float,
    scaler: GrowthScaler | None = None,
) -> Parameters:
    """Scale ``base`` from a directly-supplied fetal mass + HR (Approach B).

    A NEW ``Parameters`` is returned; ``base`` is untouched.
    """
    return (scaler or GrowthScaler()).scale_to_mass(base, w_kg=w_kg, f_hr_bpm=f_hr_bpm)


__all__ = [
    "GrowthScaler",
    "GROWTH_EXPONENTS",
    "scale_to_gestation_fraction",
    "scale_to_mass",
    "WEIGHT_LAW",
    "CYCLE_LAW",
]
