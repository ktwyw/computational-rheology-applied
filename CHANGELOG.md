# Changelog

## 1.2.0 (2026-12-09)

Scientific, numerical, edge-case, bibliographic, and visual audit hardening across the package, 36 notebooks, and MyST book.

- **Package stability & physical invariants (`computational_rheology_applied`)**:
  - Fixed lazy-loading `RecursionError` in `__init__.__getattr__` via `importlib.import_module`.
  - Added automatic stiffness-bounded RK2 sub-stepping in `viscoplastic_admm.solve_saramito_evp_1d`
    for coarse time grids and scale-relative unyielded strain-rate thresholding in
    `solve_2d_duct_bingham_admm`.
  - Eliminated the `1e-7` step-floor bypass in `entangled_tubes.solve_fenep_fenecr` and
    `tensors_kinematics.integrate_homogeneous_constitutive`, and replaced the pseudo-time loop in
    `fenep_planar_extension_hysteresis` with exact analytical branch roots starting the down-sweep
    from the state actually reached at `max(wi_grid)`.
  - Fixed double-counted `eps_short` and added consistent $+2 c_A\mathbf{A} - c_{B,\mathrm{eq}} n_B\mathbf{B}$
    reaction conformation coupling in `shear_banding_instabilities.solve_1d_vcm_wormlike_micelles`,
    while disclosing the simplified Fickian two-species scission–recombination equations explicitly.
  - Removed the artificial `1e-3` curvature floor in `viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel`
    so straight channels ($\varepsilon = 0$) give $\mathcal{M} = 0$ identically; removed the
    $(N_f - 1)/N_f$ sample-mean covariance bias in `CONNFFESSIT`; added exact radial Boltzmann
    equilibrium sampling for FENE and WLC dumbbells in `brownian_chains.simulate_dumbbell_bd`;
    reduced DPD Irving–Kirkwood stress estimator variance in `mesoscopic_suspensions_dpd.simulate_dpd_shear_2d`;
    and enforced unit-scale invariance (`Pa` to `MPa`), signed shear-rate parity, and `NaN`/SPD
    input guards across all modules.
- **Notebooks, figures, and MyST book**:
  - Calibrated Lecture 13 and `README.md`/`docs/intro.md` to describe the coupled 2-D cavity solver
    accurately as a quasi-steady streamfunction–biharmonic capacitance solver with DEVSS-G and
    post-processed cosine-transform pressure recovery (with Chorin projection in Exercise 3).
  - Fixed stale legend/title labels in Lecture 12 (`checks_12.png`: $N_y = 40$, $t = 6.5$), fixed
    captions in Lectures 15 and 16, added the combined `twinx` legend and converged arrest (`100.0%`
    unyielded at $\mathrm{Bn} = 0.56$) in Lecture 17 (`gallery_17.png`), aligned exercise parameters
    with solution code, formatted plot labels in raw LaTeX strings (`r"..."`) to eliminate MathJax
    `\\` errors in GitHub's `.ipynb` code viewer, reformatted `docs/atlas.md` with rendered LaTeX
    math and zero horizontal table overflow, expanded `docs/notation.md`, and added 8 primary-source
    entries to `docs/references.md` with uniform MyST rendering.

## 1.1.0 (2026-12-09)

Repository and package rename to `computational-rheology-applied`, with Markdown/MathJax, packaging, and CI hardening.

- Renamed repository and distribution to `computational-rheology-applied`, Python package to
  `computational_rheology_applied`, and book title to *Applied Computational Rheology in Python*.
- Hardened inline-math CommonMark/GFM rendering across all 36 notebooks and documentation pages,
  cleaned NumPy 2.x scalar list printouts, and wrapped all 18 gallery thumbnails in clickable
  full-resolution image links.
- Removed unused intermediate conformation variables in `viscoelastic_fvm_2d._log_step_2d_field`,
  added `pyflakes` and an isolated NumPy-only `minimal-core-wheel` job to GitHub Actions CI, and
  standardized author metadata and companion textbook links.

## 1.0.0 (2026-11-29)

First public version.

- 18 executed lectures in six parts and 18 notebooks of worked solutions to the 54 exercises,
  built from plain-text sources by `scripts/build_notebooks.py`.
- Pure-NumPy package modules, 180 validation checks (`scripts/validate.py`, report in
  `docs/validation.md`), unit tests of the package, and tests of the stored notebooks.
