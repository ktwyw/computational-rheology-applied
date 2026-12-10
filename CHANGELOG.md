# Changelog

## 1.3.0 (2026-12-10)

Trilogy alignment (**Computational Rheology: Applied** — Volume II of the Computational Rheology Trilogy), deep physics and numerical hardening across all nine core modules, Josey 2024 visual unification, expanded animations, and packaging/CI upgrades.

- **Core numerical & physics fixes (`computational_rheology_applied`)**:
  - Fixed rectangular 2-D Neumann DCT Poisson bug (`n = a.shape[0]` inside `_dct_axis0`/`_idct_axis0`) in `viscoelastic_fvm_2d._dct2_poisson_neumann_2d`, and replaced the discontinuous `phi_rel` relaxation factor in `_log_step_2d_field` with a smooth eigenbasis Rosenbrock-1 preconditioner `(I - dt * J_rel)^-1` acting on the full advection-plus-source right-hand side.
  - Added exact `log_conformation_decompose_psi(Psi, L)` using `expm1(-delta)` to prevent overflow/underflow at extreme $\mathrm{Wi}$, exact degenerate-eigenvalue Fattal–Kupferman splitting, full 3-D Rodrigues rotation in `audit_frame_indifference`, SVD-safe `finger_cauchy_green_tensors`, exact product-rule FENE-P stiffness, and $\boldsymbol{\Psi}$-space sub-stepping across `tensors_kinematics` and `entangled_tubes` (including softmax `S = A/tr(A)` in `solve_pom_pom_melt`).
  - Rewrote `brownian_chains.solve_fene_cubic_radial` in gap variable $u = 1 - R/\sqrt{b}$ (exact to machine precision for $Y$ up to $10^6$), upgraded `simulate_dumbbell_bd` to the exact discrete Crank–Nicolson second-moment control variate with automatic supercritical fallback and post-step stress accumulation, and concentrated large-$b$ equilibrium quadrature near the thermal peak.
  - Upgraded `shear_banding_instabilities.solve_1d_diffusive_johnson_segalman` to a second-order A-stable vectorized $3\times 3$ implicit midpoint reaction solver coupled with implicit Neumann diffusion (stable down to `WLM_CPYCL` $\beta_s = 0.001923$), rationalized spinodal bracketing, used `abs(gdot)` for band fraction, and lowered the VCM density floor.
  - Corrected the Reynolds squeeze lubrication coefficient from $3\pi$ to $6\pi$ and symmetrized the pair virial shear stress in `mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d`, fixed `n_run = n_steps` in `simulate_dpd_shear_2d`, and made `wyart_cates_dst_flow_curve` scale-invariant and warning-free at $\phi = \phi_J$.
  - Made `constants_benchmarks.waters_king_startup_poiseuille`, `viscoplastic_admm.solve_2d_duct_bingham_admm` (checking both scaled primal and dual residuals), and `solve_saramito_evp_1d` invariant across unit scales; added shear-wave CFL sub-stepping and exact 2-D Beta Boltzmann radial sampling in `viscoelastic_fvm_2d`; fixed the zero-mode analytical branch and origin handling in `microrheology_rheoml`; and added systematic `_validation.py` guards across all modules.
- **Visual unification, animations, lectures & Trilogy alignment**:
  - Unified `plotting.py`, all 36 executed notebooks, the 18 gallery figures, and `models_and_methods.png` on the 14-stop **Josey et al. (*Nature* 636, 635–639, 2024)** colormap and line palette (`josey2024`).
  - Upgraded `docs/images/cavity_and_duct.gif` and added two new animations (`docs/images/shear_banding_couette.gif` and `docs/images/wavy_channel_elastic.gif`).
  - Fixed lecture equations and prompts (FENE-P high-$\mathrm{Wi}$ $N_1$ exponent, de Gennes drag ODE factor of 2, dJS diffusive factor $2 G_0 D$, ADMM over-relaxation notation, odd `ny` wavy-channel symmetry, dense monotonic DPD demo, and `gallery_02`/`10`/`11`/`14`/`15`/`17` polish), switched Colab notebook installs to `@main`, added `tests/test_regressions.py` and `MANIFEST.in`, upgraded CI to Python 3.10–3.13 + `ruff` + `sdist` test gate + Node 22, and aligned the book title, Trilogy tables, and `docs/notation.md` with Volume I (*Computational Rheology: Fundamentals*) and Volume III (*Computational Rheology: Advanced*).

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
  - Fixed double-counted `eps_short` and added consistent $+c _ A\mathbf{A} - c _ {B,\mathrm{eq}} n _ B\mathbf{B}$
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
