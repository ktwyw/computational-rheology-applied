# Notation and conventions

## Conventions

- **Lectures** are numbered from 0 to 17. Figures are numbered by lecture, Figure 6.1, Figure 6.2,
  and figures of the solutions by Figure S6.1, S6.2.
- **Velocity gradient.** $L _ {ij} = \partial u_i/\partial x_j$, so that simple shear
  $\mathbf{u} = (\dot\gamma y, 0, 0)$ has $L _ {xy} = \dot\gamma$.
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
| $\xi$ | slip parameter of the Gordon–Schowalter derivative (in Lecture 9, plug ratio $\tau_y/\tau_w$) | 0, 8–9 |
| $\mathbf{F}$, $\mathbf{B}$ | deformation gradient and Finger tensor $\mathbf{F}\mathbf{F}^\top$ | 0 |
| $\mathbf{C}$ | conformation tensor, equal to $\mathbf{I}$ at equilibrium (in 2-D planar solvers, in-plane trace $\operatorname{tr}\mathbf{C} = C _ {xx} + C _ {yy} = 2$ at rest) | 1–2, 6, 13–14, 16 |
| $\boldsymbol{\Psi} = \log\mathbf{C}$ | logarithm of the conformation tensor | 2, 13 |
| $\psi(\mathbf{C})$ | free energy density, $\tfrac{G_0}{2}(\mathrm{tr}\,\mathbf{C} - \ln\det\mathbf{C} - d)$ for Hookean dumbbells | 1, 16 |
| $G_0$ | plateau or elastic shear modulus | 1, 7–8, 11, 16 |
| $G$, $G_p$ | imposed axial pressure gradient $-\partial p/\partial z$ or $-\partial p/\partial x$ | 9–10, 12, 17 |
| $\boldsymbol{\tau} _ p$, $\sigma$, $\gamma$ | polymer contribution to the stress, total shear stress, and shear strain | all |
| $N_1$, $N_2$ | first and second normal stress differences | 0–1, 6, 14 |
| $\lambda$ | relaxation time (also an eigenvalue of $\mathbf{C}$, as stated) | all |
| $\eta_s$, $\eta_p$, $\beta_s$ | solvent and polymer viscosities; $\beta_s = \eta_s/\eta_p$ in Lecture 8 (monotonicity threshold $1/8$) and $\beta_s = \eta_s/(\eta_s + \eta_p)$ in Lectures 12–14 | 8, 12–14 |
| $\mathrm{Wi}$ | Weissenberg number, relaxation time times deformation rate | all |
| $\mathrm{El}$ | elasticity number $\lambda\eta_0/(\rho H^2)$ | 12 |
| $\mathbf{Q}$, $b$ | connector vector of a dumbbell and the finite-extensibility parameter $Q_0^2/(k_B T/H)$ | 3–4, 6, 12 |
| $\kappa$ | drag-anisotropy coefficient in $\zeta(x)/\zeta_0 = 1 + \kappa x^2$ for coil–stretch hysteresis | 6 |
| $h^{\ast}$ | hydrodynamic interaction parameter $a/\sqrt{\pi k_B T / H}$ | 5 |
| $\tau_p$ (with mode index) | relaxation time of mode $p$ of a chain | 5 |
| $\tau_d$, $\tau_R$, $\beta _ {\mathrm{CCR}}$, $\delta$ | reptation time, Rouse time, constraint-release parameter and stretch exponent of the Rolie-Poly model | 7 |
| $\tau_b$, $\tau_s$, $q$, $\bar\lambda$ | orientation time, stretch time, number of arms and backbone stretch of the Pom-Pom model | 7 |
| $\ell_d$, $n_A$, $n_B$, $\xi _ {\mathrm{sciss}}$ | stress-diffusion length, long/short micelle number densities and flow-scission parameter | 8 |
| $\tau_y$, $\mathrm{Bn}$ | yield stress and Bingham number $\tau_y/(GH)$ | 9–11, 17 |
| $m$ | parameter of the Papanastasiou regularization | 9 |
| $r$, $r _ {\mathrm{aug}}$ | penalty parameter of the augmented Lagrangian | 10 |
| $\alpha$ | parameter of the DEVSS-G splitting (in Lecture 1, of the Giesekus model; in Lecture 16, local MSD log-slope) | 1, 13, 16 |
| $\mathcal{M}$, $\mathcal{R}$ | Pakdel–McKinley number and streamline radius of curvature | 14, 17 |
| $\gamma _ {\mathrm{DPD}}$, $\sigma _ {\mathrm{DPD}}$, $\mu$ | DPD dissipative friction, random force amplitude ($\sigma _ {\mathrm{DPD}}^2 = 2\gamma _ {\mathrm{DPD}} k_B T$), and Coulomb contact friction | 15 |
| $\phi$, $\phi_0$, $\phi_m$, $\tau^{\ast}$ | volume fraction, frictionless and frictional jamming fractions, and onset stress of the Wyart–Cates model | 15 |
| $G'$, $G''$ | storage and loss moduli | 4–5, 16 |

## Translation to the companion projects

### Volume I — Fundamentals

[Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals/blob/main/docs/notation.md) uses the same component-first velocity gradient $L _ {ij} = \partial u_i / \partial x_j$, the same Frobenius contraction $\mathbf{A}:\mathbf{B} = \sum _ {i,j} A _ {ij} B _ {ij}$, and the same upper-convected derivative $\overset{\nabla}{\mathbf{A}} = D\mathbf{A}/Dt - \mathbf{L}\mathbf{A} - \mathbf{A}\mathbf{L}^\top$. Note three local convention differences when moving between Volume I and Volume II:

- **Units:** Volume I works throughout in SI units, whereas most demonstrations here are dimensionless (time in units of $\lambda$, stress in units of $G_0$ or $n k_B T$, connectors in units of $\sqrt{k_B T / H}$) except where a fluid from `BENCHMARK_FLUIDS_DB` is used.
- **Symbol $G$:** Volume I uses $G$ exclusively for an elastic shear modulus (in Pa); here the shear modulus is written $G_0$, while $G$ (or $G_p$) denotes the imposed axial pressure gradient $-\partial p / \partial z$ in Lectures 9–10, 12, and 17.
- **Bingham number $\mathrm{Bn}$:** Volume I defines $\mathrm{Bn} = \tau_y \ell / (\mu_p U)$ using a velocity scale $U$, whereas Lectures 9–10 and 17 define $\mathrm{Bn} = \tau_y / (G H)$ using the imposed pressure gradient $G$ and half-width $H$ (so arrest in a square duct occurs at $\mathrm{Bn} _ {\mathrm{crit}} = 2 / (2 + \sqrt{\pi}) \approx 0.530$).

### Volume III — Advanced

[Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced/blob/main/docs/notation.md) follows Owens and Phillips by defining $(\nabla\mathbf{u}) _ {ij} = \partial u_j / \partial x_i$, which is the transpose of this volume's $\mathbf{L}$:

$$
\mathbf{L}_{\mathrm{Applied}} = (\nabla\mathbf{u})_{\mathrm{Advanced}}^\top.
$$

Consequently, the upper-convected derivative in Volume III places the transpose on the opposite side of $\mathbf{A}$: $(\nabla\mathbf{u})^\top \mathbf{A} + \mathbf{A}(\nabla\mathbf{u})$ matches $\mathbf{L}\mathbf{A} + \mathbf{A}\mathbf{L}^\top$ identically once the transpose convention is translated.

### DPL companions

[Dynamics of Polymeric Liquids](https://github.com/ktwyw/dpl/blob/main/NOTATION.md) follows Bird, Armstrong and Hassager's compressive molecular momentum-flux tensor $\boldsymbol{\pi} _ {\mathrm{DPL}} = p\mathbf{I} + \boldsymbol{\tau} _ {\mathrm{DPL}}$:

| Applied (Volume II) | DPL representation of the same quantity |
|---|---|
| $\boldsymbol{\sigma}$ | $-\boldsymbol{\pi} _ {\mathrm{DPL}}^\top$ |
| $\boldsymbol{\tau} _ p$ | $-\boldsymbol{\tau} _ {p,\mathrm{DPL}}^\top$ |
| $\mathbf{L}$ | $(\nabla\mathbf{v}) _ {\mathrm{DPL}}^\top$ |
| $2\mathbf{D}$ | $\dot{\boldsymbol{\gamma}} _ {\mathrm{DPL}}$ |
| $\mathbf{W}$ | $-\boldsymbol{\omega} _ {\mathrm{DPL}} / 2$ |
| $N_1 = \tau _ {xx} - \tau _ {yy}$ | $-(\tau _ {\mathrm{DPL},xx} - \tau _ {\mathrm{DPL},yy})$ |
| Newtonian $\boldsymbol{\tau} = 2\eta\mathbf{D}$ | $\boldsymbol{\tau} _ {\mathrm{DPL}} = -\eta\dot{\boldsymbol{\gamma}} _ {\mathrm{DPL}}$ |
