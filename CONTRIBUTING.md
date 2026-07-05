# Contributing

Thanks for your interest in **Fetal Twin** (engine package `labor_sim`; repository
`fetaltwin`).

## License of contributions

This project is released under the **PolyForm Noncommercial License 1.0.0**. By
submitting a contribution (pull request, patch, or issue with code), you agree
that your contribution is licensed under the same terms, and you grant
JoyBeat Medical, Inc. a perpetual, irrevocable, royalty-free license to use,
modify, and relicense your contribution (including under commercial terms). If
your employer has rights to work you create, ensure you have permission to
contribute.

> Because the project is dual-tracked (open research engine + commercially
> licensed/patented methods), we ask contributors to acknowledge the
> relicensing grant above before substantial code contributions are merged.

## Scope of this repository

This repository is the **research engine** only. The production-calibrated
multi-axis corpora, trained predictors, and the biomarker-discovery service are
maintained separately and are not part of this codebase.

## How to contribute

1. Open an issue describing the change before large PRs.
2. Keep both RHS backends (pure-Python reference + Numba) pointwise-equivalent;
   the test suite enforces `rtol=1e-9`.
3. Run the full `pytest` suite green before submitting.
4. New physiological mechanisms should ship with a short validation note (in the
   pull request) and a literature anchor.

## Not in scope

- Clinical, diagnostic, or device features (this is research software).
- Anything that would require disclosing calibrated commercial parameter sets.
