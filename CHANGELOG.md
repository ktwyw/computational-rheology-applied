# Changelog

## 1.0.0 (2026-11-29)

First public version.

- 18 executed lectures in six parts and 18 notebooks of worked solutions to the 54 exercises,
  built from plain-text sources by `scripts/build_notebooks.py`.
- The `engcomprheo` package (NumPy only): `constants_benchmarks`, `tensors_kinematics`,
  `brownian_chains`, `entangled_tubes`, `shear_banding_instabilities`, `viscoplastic_admm`,
  `viscoelastic_fvm_2d`, `mesoscopic_suspensions_dpd`, `microrheology_rheoml`, and `plotting` for
  the style and the colour palette of the figures.
- 180 checks against exact solutions, identities and independent calculations
  (`scripts/validate.py`, report in `docs/validation.md`), unit tests of the package, and tests
  of the stored notebooks.
- Documents: introduction, the list of the 24 models and methods, an 18-week syllabus, notation,
  and suggested references checked against the publishers' records.
