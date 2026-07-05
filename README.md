# Fetal Twin

**Project home: [fetaltwin.org](https://fetaltwin.org)**

Fetal Twin (engine package: `labor_sim`) is a mechanistic, source-available research
simulator of the fetal cardiovascular, metabolic, and autonomic response across
**antepartum development** (gestational-age growth scaling) and **intrapartum stress**
(umbilical-cord occlusions, UCO) — a **ground-truth-labeled testbed** for HRV-based
fetal-monitoring biomarkers, with *known* concurrent latent labels (pH, base deficit,
lactate, perfusion pressure, decompensation/injury state) a real recording can never
provide.

> ⚠️ **Research use only — not a medical device.** See [`NOTICE.md`](NOTICE.md).
> Outputs are *synthetic* and *calibration-grade*; they are not validated against
> patient outcomes and must not inform clinical care.
>
> **Not a clinical digital twin.** Fetal Twin is a *mechanistic, population-level* twin
> used as a research instrument — not a validated, patient-specific clinical predictor.

## Why a synthetic testbed

Continuous mechanistic ground truth during human pregnancy or labor — cerebral
perfusion pressure, the moment of cardiovascular decompensation, the time course of
injury — cannot be measured at scale or ethically. HRV-based predictors of acidemia and
hypoxic-ischemic injury therefore have no ground-truth training signal. This simulator
emits, for every simulated fetus and time step, a synthetic FHR / RR / HRV signal
**co-registered in time** with model-computed latent labels.

## What it is

A Python implementation and extension of the Wang et al. (2015) fetal-UCO model, with
gestational growth scaling after van Willigen et al. (2024). The coupled ODE system
integrates a lumped fetal circulation, an O₂/CO₂/acid-base subsystem (anaerobic
glycolysis, explicit bicarbonate buffer, Henderson–Hasselbalch pH, Stewart base
deficit), an autonomic control loop (baro- and peripheral-chemoreflex afferents;
vagal/sympathetic efferents), and a distilled intrinsic-HRV surrogate.

- **Pipeline:** YAML scenarios → coupled-ODE (BDF) solve → CSV time series +
  beat-to-beat RR / pulsatile-MABP + figure reproductions.
- **Backends:** swappable RHS `Protocol` — pure-Python (reference) and a Numba-JIT
  backend (~5× faster), validated pointwise-equivalent to `rtol = 1e-9`.
- **HRV:** a cardiac-phase-accumulator beat detector (robust on long rate-modulated
  runs), a fast/slow vagal split, an optional fetal-breathing RSA module, and a
  distilled AR(2) intrinsic-HRV surrogate (autonomic modulation as an overlay).
- **Developmental staging:** gestational growth scaling (antepartum) + UCO forcing
  (intrapartum).

## Install

```bash
git clone https://github.com/martinfrasch/fetaltwin
cd fetaltwin
pip install -e .
```

The installable Python package is named `labor_sim` (the engine's internal module
name); the project and repository are `fetaltwin`.

## Quick start

```bash
# run one scenario
labor-sim run configs/uco_1to2p5_complete.yaml --out output/

# reproduce the packaged figures
labor-sim figs --out output/
```

See `configs/` for illustrative scenarios and `scripts/` for the figure-reproduction
analyses.

## Browser demo UI

An interactive Streamlit app runs the engine in the browser — build a scenario
(one-click stencils or per-hour occlusion intensity), watch the simulation, replay
it as a scrolling fetal-monitor (CTG) strip, and browse the model equations.

```bash
pip install -e ".[ui]"          # engine + streamlit + plotly
streamlit run streamlit_app.py  # → http://localhost:8501
```

The UI is a demonstration/research front-end for the open engine; it is **not** a
medical device (see `NOTICE.md`).

**Build a scenario** — one-click illustrative stencils or per-hour occlusion intensity,
with a live cord-occlusion preview:

![Scenario wizard](docs/ui_screenshots/wizard.png)

**Watch the physiology** — FHR, perfusion pressure, PCO₂, base deficit, lactate and the
occlusion trace update live, alongside a beat-to-beat RR tachogram and RMSSD (the
phenomenological AR(2) intrinsic-HRV surrogate — a per-beat period jitter, not a
mechanistic pacemaker):

![Results dashboard](docs/ui_screenshots/dashboard.png)

**Browse the model** — the coupled ODE architecture (maternal circulation, fetal
circulation + metabolism, neural regulation) rendered from the equation set:

![Model architecture](docs/ui_screenshots/architecture.png)

## Reproducing the paper figures

The `scripts/` in this release reproduce the self-contained figures of the accompanying
paper (the beat-detector artifact, the injected-vs-emergent spectral test, the
sampling-fidelity result, the rise-then-collapse negative result, and the antepartum
growth-scaling baselines). The Distance-to-Healthy (DTH) figures additionally require an
external HRV-feature library and are not included in this release.

## Status and limitations

- **Calibration-grade, not validated.** Results reproduce *plausible* physiology; they
  are not fit to specific isolated-heart or chronic-hypoxia data.
- **Single model, single species** (term fetal sheep). A research instrument and
  testbed, not a clinical predictor.
- **HRV layer is a surrogate.** Beat-to-beat variability is currently *injected* via a
  distilled AR(2) process, not *generated* by a mechanistic pacemaker; an emergent
  coupled-clock pacemaker is planned future work.
- Long high-exhaustion runs are stiff; aggressive anaerobic settings can cause
  unphysiologic metabolic runaway past ~120 min.

## License

[PolyForm Noncommercial License 1.0.0](LICENSE) — free for noncommercial research,
education, and personal use. Commercial use, and any commercial practice of the
associated **pending patents** (JoyBeat Medical, Inc.), requires a separate license:
**licensing@joybeatmed.com**.

A commercial license also unlocks the full research program beyond this open engine:
mechanistic (emergent coupled-clock) intrinsic-HRV, and calibrated hypoxia- and
inflammation-response axes for mechanism-dissociable biomarker discovery — together
with the production-calibrated parameter corpora and validated predictors held as
trade secrets. Contact **licensing@joybeatmed.com**.

## Underlying model

Fetal Twin implements and extends the fetal umbilical-cord-occlusion model of Wang et
al. (2015):

> Wang Q, Gold N, Frasch MG, Huang H, Thiriet M, Wang X. **Mathematical Model of
> Cardiovascular and Metabolic Responses to Umbilical Cord Occlusions in Fetal Sheep.**
> *Bulletin of Mathematical Biology* 2015;77(12):2264–2293.
> PubMed: [26582358](https://pubmed.ncbi.nlm.nih.gov/26582358/) ·
> DOI: [10.1007/s11538-015-0122-4](https://doi.org/10.1007/s11538-015-0122-4) ·
> free full text: [PMC5359013](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5359013/)

## Citing

See [`CITATION.cff`](CITATION.cff). Please cite **both** this software **and** the
underlying Wang et al. (2015) model above.
