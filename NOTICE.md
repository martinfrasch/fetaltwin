# NOTICE

## Research use only — not a medical device

Fetal Twin (`fetaltwin`) is a **mechanistic research simulator**. It produces *synthetic*
fetal physiological signals. It is **not** a medical device, is **not** validated
against patient outcomes, and **must not** be used for clinical diagnosis,
treatment, triage, or any decision affecting the care of an actual patient.

The model is **calibration-grade**: its outputs reproduce *plausible* fetal
cardiovascular, metabolic, and HRV physiology but are **not yet fit to** specific
experimental or clinical data. See the limitations section of the README.

## Patent notice

Methods implemented in or derivable from this software are the subject of one or
more **pending U.S. patent applications** assigned to **JoyBeat Medical, Inc.**
(priority filing June 2026), including methods for generating ground-truth-labeled
synthetic fetal-monitoring datasets, fidelity-matched biomarker selection, and
antepartum-reserve-conditioned intrapartum risk prediction.

The PolyForm Noncommercial License grants rights for **noncommercial purposes
only**. It does **not** grant any license to practice the pending patents for any
**commercial** purpose. For commercial licensing of the software or the patented
methods, contact **licensing@joybeatmed.com**.

## Copyright

Required Notice: Copyright (c) 2026 JoyBeat Medical, Inc. (https://joybeatmed.com)

## Attribution of the underlying model

This software implements and extends the mathematical model of
Wang Q, Gold N, Frasch MG, et al. (2015), *Bulletin of Mathematical Biology*
77:2264–2293, https://doi.org/10.1007/s11538-015-0122-4. If you use this software
in academic work, please cite both the original model and this software (see
`CITATION.cff`).
