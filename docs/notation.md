# Notation and conventions

## Conventions

- **Lectures** are numbered from 0 to 17. Figures are numbered by lecture, Figure 6.1, Figure 6.2,
  and figures of the solutions by Figure S6.1, S6.2.
- **Velocity gradient.** $L_{ij} = \partial u_i/\partial x_j$, so that simple shear
  $\mathbf{u} = (\dot\gamma y, 0, 0)$ has $L_{xy} = \dot\gamma$.
- **Units.** Most demonstrations are dimensionless: time in units of the relaxation time, stress in
  units of the modulus $G_0$ or of $n k_B T$, connector vectors in units of $\sqrt{k_BT/H}$. Where
  a parameter set of `BENCHMARK_FLUIDS_DB` is used, SI units are given.
- **Material parameters** are assumed values, and data that stand for measurements are synthetic;
  both are labelled where they are used.
- **The 24 models and methods** are numbered as in the [list](atlas.md).

## Symbols

| Symbol | Meaning | Lectures |
|---|---|---|
| $\mathbf{L}$, $\mathbf{D}$, $\mathbf{W}$ | velocity gradient, its symmetric part (rate of deformation) and antisymmetric part (vorticity) | 0–2, 13 |
| $\stackrel{\nabla}{\mathbf{A}}$, $\stackrel{\triangle}{\mathbf{A}}$, $\stackrel{\square}{\mathbf{A}}$ | upper-convected, lower-convected and Gordon–Schowalter derivatives | 0, 8 |
| $\xi$ | slip parameter of the Gordon–Schowalter derivative | 0, 8 |
| $\mathbf{F}$, $\mathbf{B}$ | deformation gradient and Finger tensor $\mathbf{F}\mathbf{F}^\top$ | 0 |
| $\mathbf{C}$ | conformation tensor, equal to $\mathbf{I}$ at equilibrium | 1–2, 6, 13–14, 16 |
| $\boldsymbol{\Psi} = \log\mathbf{C}$ | logarithm of the conformation tensor | 2, 13 |
| $\psi(\mathbf{C})$ | free energy density, $\tfrac{G_0}{2}(\mathrm{tr}\,\mathbf{C} - \ln\det\mathbf{C} - d)$ for Hookean dumbbells | 1, 16 |
| $\boldsymbol{\tau} _ p$ | polymer contribution to the stress | all |
| $N_1$, $N_2$ | first and second normal stress differences | 0–1, 6, 14 |
| $\lambda$ | relaxation time (also an eigenvalue of $\mathbf{C}$, as stated) | all |
| $\eta_s$, $\eta_p$, $\beta_s$ | solvent and polymer viscosities; $\beta_s = \eta_s/\eta_p$ in Lecture 8 (monotonicity threshold $1/8$) and $\beta_s = \eta_s/(\eta_s + \eta_p)$ in Lectures 12–14 | 8, 12–14 |
| $\mathrm{Wi}$ | Weissenberg number, relaxation time times deformation rate | all |
| $\mathrm{El}$ | elasticity number $\lambda\eta_0/(\rho H^2)$ | 12 |
| $\mathbf{Q}$, $b$ | connector vector of a dumbbell and the finite-extensibility parameter | 3–4, 6, 12 |
| $h^*$ | hydrodynamic interaction parameter | 5 |
| $\tau_p$ (with mode index) | relaxation time of mode $p$ of a chain | 5 |
| $\tau_d$, $\tau_R$, $\beta _ {\mathrm{CCR}}$ | reptation time, Rouse time and constraint-release parameter of the Rolie-Poly model | 7 |
| $\tau_b$, $\tau_s$, $q$, $\bar\lambda$ | orientation time, stretch time, number of arms and backbone stretch of the Pom-Pom model | 7 |
| $\ell_d$ | stress-diffusion length | 8 |
| $\tau_y$, $\mathrm{Bn}$ | yield stress and Bingham number $\tau_y/(GH)$ | 9–11, 17 |
| $m$ | parameter of the Papanastasiou regularization | 9 |
| $r$ | penalty parameter of the augmented Lagrangian | 10 |
| $\alpha$ | parameter of the DEVSS-G splitting (in Lecture 1, of the Giesekus model) | 1, 13 |
| $M$ | Pakdel–McKinley number | 14, 17 |
| $\phi$, $\phi_0$, $\phi_m$, $\tau^{\ast}$ | volume fraction, frictionless and frictional jamming fractions, and onset stress of the Wyart–Cates model | 15 |
| $G'$, $G''$ | storage and loss moduli | 4–5, 16 |
