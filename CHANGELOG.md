# Changelog

## 1.1.0 (2026-12-09)

Repository and package rename to `computational-rheology-applied`, with full scientific, Markdown/MathJax, packaging, and CI hardening.

- Renamed repository and distribution to `computational-rheology-applied`, Python package to
  `computational_rheology_applied` (with lazy-loaded Matplotlib `plotting` helpers), and book title
  to *Applied Computational Rheology in Python*.
- Hardened inline-math CommonMark/GFM rendering across all 36 notebooks and documentation pages
  (eliminating cross-span `_`/`*` emphasis collisions, inline `\\` matrix breaks, and `\{...\}`
  set-brace unescaping), cleaned NumPy 2.x scalar list printouts, and wrapped all 18 gallery
  thumbnails in clickable full-resolution image links.
- Removed unused intermediate conformation variables in `viscoelastic_fvm_2d._log_step_2d_field`,
  added `pyflakes` and an isolated NumPy-only `minimal-core-wheel` job to GitHub Actions CI, and
  added permanent regression guards in `tests/test_notebooks.py`.
- Standardized author metadata (`wangyanwei@gmail.com`, Nazarbayev University Researcher Profile,
  ORCID) and updated companion textbook links (`computational-rheology-advanced`,
  `molecular-simulations-1-foundations`, and `computational-materials-science`).

## 1.0.0 (2026-11-29)

First public version.

- 18 executed lectures in six parts and 18 notebooks of worked solutions to the 54 exercises,
  built from plain-text sources by `scripts/build_notebooks.py`.
- Pure-NumPy package modules: `constants_benchmarks`, `tensors_kinematics`, `brownian_chains`,
  `entangled_tubes`, `shear_banding_instabilities`, `viscoplastic_admm`, `viscoelastic_fvm_2d`,
  `mesoscopic_suspensions_dpd`, `microrheology_rheoml`, and `plotting` for the figure style and
  colour palette.
- 180 checks against exact solutions, identities and independent calculations
  (`scripts/validate.py`, report in `docs/validation.md`), unit tests of the package, and tests
  of the stored notebooks.
- Documents: introduction, the list of the 24 models and methods, an 18-week syllabus, notation,
  and suggested references checked against the publishers' records.
