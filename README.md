<div align="center">

# Computational Rheology: Applied

**Volume II of the Computational Rheology Trilogy — constitutive models, Brownian dynamics, log-conformation solvers, yield-stress flow, suspensions, and microrheology in 36 executed Jupyter notebooks.**

[![tests](https://github.com/ktwyw/computational-rheology-applied/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/computational-rheology-applied/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/computational-rheology-applied/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/computational-rheology-applied/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![Notebooks](https://img.shields.io/badge/executed%20notebooks-36-orange)](#whats-inside)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)

<a href="docs/images/cavity_and_duct.gif"><img src="docs/images/cavity_and_duct.gif" width="840" alt="Left: polymer stretch log10(tr C) and streamlines of an Oldroyd-B fluid in a lid-driven cavity as the Weissenberg number increases. Right: axial velocity of a Bingham fluid in a square duct as the Bingham number increases, with unyielded regions hatched"></a>

*Parts IV–V in motion (Lectures 10 & 13–14): left, ramping Wi from 0 to 1.4 in a lid-driven cavity intensifies polymer stretch log<sub>10</sub>(tr <b>C</b>) beneath the lid and shifts the primary vortex upstream; right, ramping Bn toward 2/(2 + √π) ≈ 0.530 in a square duct grows the rigid central plug and dead corners until flow arrests completely (`scripts/make_readme_animation.py`).*

</div>

The flow of a polymer solution, a melt, a gel or a dense suspension cannot be computed with a
viscosity alone: the stress depends on the history of deformation, on a microstructure that the
flow stretches and orients, or on a yield stress. This book works through the models that describe
such fluids and the numerical methods that make them computable, from the kinematics of a rotating
frame to a two-dimensional viscoelastic flow solver. The book has **18 lectures in six parts**,
each an executed notebook with **captioned figures and three exercises**, **worked solutions** in
[`solutions/`](solutions), a small tested Python package (**`computational_rheology_applied`**)
whose core needs NumPy alone, a [list of the 24 models and methods](docs/atlas.md) with the
function that implements each one, and a list of **[suggested references](docs/references.md)**.

> **Start in 60 seconds:** open [Lecture 0](notebooks/part1_kinematics_conformation/00_frame_indifference_convected_derivatives.ipynb) here on GitHub (the notebooks are stored with
> their outputs), or browse all 36 executed notebooks on the [live Jupyter Book site](https://ktwyw.github.io/computational-rheology-applied/).

> **Status:** version `1.3.0`. All 18 lectures and all 18 worked-solution notebooks (54 executed exercises) are complete and verified.

## The Computational Rheology Trilogy

| Volume | Audience & Focus | Core Scope |
|---|---|---|
| **Volume I — [Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** | Upper-level undergraduate & entry graduate | Quantities, kinematics, rotational/capillary conversions, GNF & ideal yield-stress channel flows, LVE ODEs & $\theta$-stepping, Prony/WLF memory, identifiability, tensor & Brownian bridges |
| **Volume II — [Applied](https://github.com/ktwyw/computational-rheology-applied)** *(this book)* | Graduate & engineering modeling | Frame-indifferent tensor models (Oldroyd-B, Giesekus, FENE-P, Rolie-Poly, Pom-Pom), Brownian dynamics of dumbbells & chains, shear banding, yield-stress ADMM & Saramito EVP, 2D log-conformation viscoelastic flow, DPD/DST suspensions & microrheology |
| **Volume III — [Advanced](https://github.com/ktwyw/computational-rheology-advanced)** | Research & viscoelastic CFD (after Owens & Phillips) | Viscoelastic PDE change of type & corner singularities, $L_2$/NNLS Tikhonov–GCV & Davies–Anderssen spectrum localization, LBB-stable mixed FEM (Taylor–Hood $Q_2\text{--}Q_1$, Marchal–Crochet $4\times 4$ subcells), SUPG/DG/DEVSS/EEME hyperbolic stress transport, GLL spectral elements (staggered $P_N\text{--}P_{N-2}$, Gordon–Hall, LUST), Schur-PCG / GMRES / alternating $\theta$-splitting & K-BKZ memory quadrature, curvilinear benchmarks (cylinder, sphere negative wake, bipolar bearing), enriched SUPG-EE *p*-adaptivity, 3D FENE Brownian dynamics, Doi–Edwards + CCR, and viscoelastic D2Q9 LBM |

## Why this book?

- **No black boxes.** Convected derivatives, the log-conformation decomposition, the semi-implicit
  FENE step, the Rotne–Prager–Yamakawa mobility, the Rolie-Poly and Pom-Pom models, the augmented
  Lagrangian method for Bingham flow, Brownian configuration fields, a streamfunction–biharmonic
  solver with DEVSS-G and cosine-transform pressure recovery, and dissipative particle dynamics with
  Lees–Edwards boundaries are each written out in NumPy in the `computational_rheology_applied`
  package, and each lecture repeats by hand the calculation of a function it uses.
- **Every method is checked.** Each result is compared with something independent: an exact
  solution such as that of Waters and King for the start-up of channel flow, an identity such as
  $N_2/N_1 = -\xi/2$, a limit such as the critical Bingham number of a square duct, or a second
  implementation.
- **Each lecture looks for a failure.** The second exercise of every lecture finds a way in which a
  method or a common shortcut goes wrong: a time derivative that is not frame indifferent, an
  explicit step that stretches a FENE spring beyond its length, a control variate driven by
  independent random numbers, a regularized yield stress that creeps, a flow curve without stress
  diffusion, a thermostat that damps the flow.
- **From molecules to flows.** The same fluid is described by stochastic dumbbells, by a closed
  constitutive equation and inside a flow solver, and the lectures compare the three.
- **Honest about what the numbers are.** The material parameters are assumed values of the order of
  those reported for fluids of each kind, not fits to data, and are labelled so; data that stand
  for measurements are synthetic.
- **Bridging the Trilogy.** This volume connects the SI foundations and viscometric/LVE bridges of
  [Volume I — Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals) to the
  high-order viscoelastic PDE analysis, mixed finite elements, and spectral-element benchmarks of
  [Volume III — Advanced](https://github.com/ktwyw/computational-rheology-advanced).

## What the checks show

<p align="center">
<a href="docs/images/checks_12.png"><img src="docs/images/checks_12.png" width="820" alt="Centreline velocity and polymer stresses of the finite-volume solver for start-up of channel flow against the exact solution of Waters and King"></a>
</p>

Start-up of plane Poiseuille flow of an Oldroyd-B fluid: the finite-volume solver
`computational_rheology_applied.viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup` against
the exact solution of Waters and King (1970); the relative error of the centreline velocity is
0.08 % ([Lecture 12](notebooks/part5_viscoelastic_flow/12_channel_startup_configuration_fields.ipynb)).
The table collects checks of this kind from the lectures and their solutions.

| Check | Computed | Reference | Agreement |
|---|---|---|---|
| Upper-convected derivative in a 3-D spinning frame (Lecture 0) | | rotated derivative of the fixed frame | $1.1\times10^{-15}$ |
| $N_2/N_1$ of the Johnson–Segalman model (Lecture 0) | | $-\xi/2$ | $1.1\times10^{-16}$ |
| Oldroyd-B Trouton ratio for $\mathrm{Wi} \le 0.40$ (Lecture 1) | | $3/[(1-2\mathrm{Wi})(1+\mathrm{Wi})]$ | $2.1\times10^{-6}$ relative |
| Order of the log-conformation RK2 scheme (Lecture 2) | 1.94 | 2 | |
| Root of the cubic of the semi-implicit FENE step (Lecture 3) | | `np.roots` | $3.6\times10^{-15}$ |
| $\langle Q^2\rangle _ {\mathrm{eq}}$ of the FENE dumbbell, $b = 6$ to 200 (solutions to Lecture 3) | | $3b/(b+5)$ | $2.2\times10^{-14}$ |
| Exponent of the longest Zimm relaxation time, $N = 16$ to 36 (Lecture 5) | 1.503 | 3/2 | 0.2 % |
| Divergence of the Rotne–Prager–Yamakawa mobility (Lecture 5) | $5.2\times10^{-12}$ | 0 | |
| Turning point of the coil–stretch curve (solutions to Lecture 6) | 0.29752 | $2\kappa/(1+\kappa)^2$ | 5 digits |
| Monomer conservation in the two-species micelle model (Lecture 8) | | $n_A + n_B/2$ | $10^{-13}$ |
| Newtonian flow rate in a square duct, $64 \times 64$ (Lecture 10) | 0.5622268 | 0.5623081 (series) | 0.014 %, order 2.00 |
| Critical Bingham number of a square duct (solutions to Lecture 10) | 0.53015890 | $2/(2+\sqrt{\pi})$ | 8 digits |
| Strain of the Saramito model below the yield stress (Lecture 11) | 0.078947 | $\sigma_0/G_0$ | 6 digits |
| Start-up of channel flow, finite volumes (Lecture 12) | | Waters–King solution | 0.08 % |
| Pakdel–McKinley number in Taylor–Couette flow (Lecture 14) | | scaling of Larson, Shaqfeh and Muller | $7.1\times10^{-15}$ |
| Total momentum in dissipative particle dynamics (Lecture 15) | $4.4\times10^{-15}$ | 0 | |
| Moduli of a power-law medium from Mason's relation (Lecture 16) | | exact moduli | $3.1\times10^{-15}$ Pa |

The package is also compared with 180 exact solutions, identities and independent calculations in
[docs/validation.md](docs/validation.md), which `scripts/validate.py` generates and the tests repeat,
alongside targeted regression tests in `tests/test_regressions.py`. Differences at the level of
rounding error vary with the versions of Python and NumPy; the tests and all notebooks run cleanly
on Python 3.10+.

## Physics in motion

<p align="center">
<a href="docs/images/shear_banding_couette.gif"><img src="docs/images/shear_banding_couette.gif" width="840" alt="Non-monotonic Johnson-Segalman flow curve with selected stress plateau and widening shear band in plane Couette flow"></a>
</p>

*Part III (Lecture 8): sweeping the imposed average shear rate across the spinodal of the diffusive Johnson–Segalman model (β<sub>s</sub> = 0.05, ξ = 0.20, ℓ<sub>d</sub> = 0.03) locks total stress onto the unique selected plateau Σ<sub>plat</sub> ≈ 0.805 while a high-rate shear band nucleates and widens linearly across the Couette gap, kinking the velocity profile (`scripts/make_readme_animation.py`).*

<p align="center">
<a href="docs/images/wavy_channel_elastic.gif"><img src="docs/images/wavy_channel_elastic.gif" width="840" alt="First normal stress difference N1 and Pakdel-McKinley instability criterion M lighting up near the throats of a wavy contraction channel as Wi increases"></a>
</p>

*Part V (Lecture 14): ramping Wi from 0.05 to 1.80 through a periodic wavy contraction (ε = 0.32, β<sub>s</sub> = 0.45) concentrates the first normal stress difference N<sub>1</sub> near the narrow throats and drives the local Pakdel–McKinley criterion M(x, y) past the illustration threshold M = 0.38 along curved near-wall streamlines while M = 0 identically on the straight centreline (`scripts/make_readme_animation.py`).*

## Gallery

One figure from each lecture, rendered in the unified 14-stop Josey 2024 palette (click any panel to view at full resolution).

| | |
|---|---|
| [<img src="docs/images/gallery_00.png" width="400" alt="The Lodge integral and the upper-convected Maxwell equation give the same stresses in start-up of shear">](docs/images/gallery_00.png)<br>The Lodge integral and the upper-convected Maxwell equation give the same stresses in start-up of shear ([Lecture 0](notebooks/part1_kinematics_conformation/00_frame_indifference_convected_derivatives.ipynb)) | [<img src="docs/images/gallery_01.png" width="400" alt="The Oldroyd-B Trouton ratio diverges at Wi = 1/2; FENE-P and Giesekus stay finite">](docs/images/gallery_01.png)<br>The Oldroyd-B Trouton ratio diverges at Wi = 1/2; FENE-P and Giesekus stay finite ([Lecture 1](notebooks/part1_kinematics_conformation/01_conformation_tensor_free_energy.ipynb)) |
| [<img src="docs/images/gallery_02.png" width="400" alt="With a coarse step the direct update loses positive definiteness; the log-conformation update keeps it">](docs/images/gallery_02.png)<br>With a coarse step the direct update loses positive definiteness; the log-conformation update keeps it ([Lecture 2](notebooks/part1_kinematics_conformation/02_log_conformation.ipynb)) | [<img src="docs/images/gallery_03.png" width="400" alt="Explicit Euler stretches FENE dumbbells beyond their maximum length; the semi-implicit step does not">](docs/images/gallery_03.png)<br>Explicit Euler stretches FENE dumbbells beyond their maximum length; the semi-implicit step does not ([Lecture 3](notebooks/part2_brownian_dynamics/03_fene_dumbbells_brownian_dynamics.ipynb)) |
| [<img src="docs/images/gallery_04.png" width="400" alt="A Hookean control variate removes most of the noise of the stress at a low shear rate">](docs/images/gallery_04.png)<br>A Hookean control variate removes most of the noise of the stress at a low shear rate ([Lecture 4](notebooks/part2_brownian_dynamics/04_kramers_stress_control_variates.ipynb)) | [<img src="docs/images/gallery_05.png" width="400" alt="The Oseen mobility of two beads loses positive definiteness below r = 1.5a; Rotne–Prager–Yamakawa does not">](docs/images/gallery_05.png)<br>The Oseen mobility of two beads loses positive definiteness below r = 1.5a; Rotne–Prager–Yamakawa does not ([Lecture 5](notebooks/part2_brownian_dynamics/05_rouse_zimm_chains_hydrodynamic_interaction.ipynb)) |
| [<img src="docs/images/gallery_06.png" width="400" alt="Coil–stretch hysteresis of the FENE-P model with drag that grows with extension">](docs/images/gallery_06.png)<br>Coil–stretch hysteresis of the FENE-P model with drag that grows with extension ([Lecture 6](notebooks/part3_closures_tubes_banding/06_closures_fenep_fenecr.ipynb)) | [<img src="docs/images/gallery_07.png" width="400" alt="The Pom-Pom model hardens in extension and thins in shear">](docs/images/gallery_07.png)<br>The Pom-Pom model hardens in extension and thins in shear ([Lecture 7](notebooks/part3_closures_tubes_banding/07_tube_models_rolie_poly_pom_pom.ipynb)) |
| [<img src="docs/images/gallery_08.png" width="400" alt="Two shear bands at one stress in the diffusive Johnson–Segalman model">](docs/images/gallery_08.png)<br>Two shear bands at one stress in the diffusive Johnson–Segalman model ([Lecture 8](notebooks/part3_closures_tubes_banding/08_shear_banding_wormlike_micelles.ipynb)) | [<img src="docs/images/gallery_09.png" width="400" alt="The Papanastasiou model shears inside the plug of the exact Bingham solution">](docs/images/gallery_09.png)<br>The Papanastasiou model shears inside the plug of the exact Bingham solution ([Lecture 9](notebooks/part4_yield_stress/09_yield_stress_regularization.ipynb)) |
| [<img src="docs/images/gallery_10.png" width="400" alt="Bingham flow in a square duct: velocity, central plug and dead corners">](docs/images/gallery_10.png)<br>Bingham flow in a square duct: velocity, central plug and dead corners ([Lecture 10](notebooks/part4_yield_stress/10_augmented_lagrangian_bingham_duct.ipynb)) | [<img src="docs/images/gallery_11.png" width="400" alt="Stress against strain of the Saramito model in oscillation, below and above the yield strain">](docs/images/gallery_11.png)<br>Stress against strain of the Saramito model in oscillation, below and above the yield strain ([Lecture 11](notebooks/part4_yield_stress/11_saramito_elastoviscoplasticity.ipynb)) |
| [<img src="docs/images/gallery_12.png" width="400" alt="Start-up of channel flow overshoots the steady velocity when the elasticity number is large">](docs/images/gallery_12.png)<br>Start-up of channel flow overshoots the steady velocity when the elasticity number is large ([Lecture 12](notebooks/part5_viscoelastic_flow/12_channel_startup_configuration_fields.ipynb)) | [<img src="docs/images/gallery_13.png" width="400" alt="Cavity flow at Wi = 0.9: stream function, stretch, pressure and convergence">](docs/images/gallery_13.png)<br>Cavity flow at Wi = 0.9: stream function, stretch, pressure and convergence ([Lecture 13](notebooks/part5_viscoelastic_flow/13_devss_g_two_dimensional_solver.ipynb)) |
| [<img src="docs/images/gallery_14.png" width="400" alt="Normal stress and Pakdel–McKinley number in a channel with wavy walls">](docs/images/gallery_14.png)<br>Normal stress and Pakdel–McKinley number in a channel with wavy walls ([Lecture 14](notebooks/part5_viscoelastic_flow/14_cavity_flow_pakdel_mckinley.ipynb)) | [<img src="docs/images/gallery_15.png" width="400" alt="Wyart–Cates flow curves: continuous thickening, an S-shaped curve and jamming">](docs/images/gallery_15.png)<br>Wyart–Cates flow curves: continuous thickening, an S-shaped curve and jamming ([Lecture 15](notebooks/part6_suspensions_microrheology/15_lees_edwards_dpd_shear_thickening.ipynb)) |
| [<img src="docs/images/gallery_16.png" width="400" alt="A component-wise network is not equivariant under rotation; a tensor-basis model is">](docs/images/gallery_16.png)<br>A component-wise network is not equivariant under rotation; a tensor-basis model is ([Lecture 16](notebooks/part6_suspensions_microrheology/16_microrheology_stress_models.ipynb)) | [<img src="docs/images/gallery_17.png" width="400" alt="Feed duct and flow curves of the screening calculation">](docs/images/gallery_17.png)<br>Feed duct and flow curves of the screening calculation ([Lecture 17](notebooks/part6_suspensions_microrheology/17_project_contraction_slit_screening.ipynb)) |

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/ktwyw/computational-rheology-applied.git
cd computational-rheology-applied
pip install -e .           # core scientific package only (pure NumPy)
pip install -e ".[book]"   # plus Matplotlib, JupyterLab, Jupyter Book 2, and Pillow
pip install -e ".[test]"   # plus pytest, pyflakes, ruff, and markdown-it-py
pytest -q
```

The notebooks also run without installation: each one adds the repository root to the path if the
package is not installed, and installs it from GitHub (`@main`) when it is opened on Google Colab.
The package needs NumPy alone; Matplotlib is lazy-loaded for figures.

## Quick start

```python
import numpy as np
from computational_rheology_applied import (
    brownian_chains,
    constants_benchmarks,
    shear_banding_instabilities,
    tensors_kinematics,
    viscoplastic_admm,
)

# the logarithm of a conformation tensor and back (Lecture 2)
C = np.array([[3.2, 0.9], [0.9, 0.7]])
L = np.array([[0.0, 2.0], [0.0, 0.0]])
d = tensors_kinematics.log_conformation_decompose(C, L)
np.abs(tensors_kinematics.exp_conformation(d["Psi"]) - C).max()   # 8.9e-16

# the semi-implicit FENE step keeps the connector shorter than sqrt(b) = 6 (Lecture 3)
brownian_chains.solve_fene_cubic_radial(
    np.array([10.0, 100.0]), b_ext=36.0, coeff_alpha=0.25
)  # [5.144, 5.952]

# the two slowest relaxation times of an 8-bead chain: Rouse, then Zimm (Lecture 5)
for h_star, hi in ((0.0, False), (0.25, True)):
    brownian_chains.simulate_rouse_zimm_chain_bd(
        n_beads=8, h_star=h_star, n_steps=1, n_chains=1, use_hi=hi
    )["relaxation_modes"][:2]  # [3.284, 0.854]; [2.827, 0.933]

# a non-monotonic flow curve and the rates at its maximum and minimum (Lecture 8)
curve = shear_banding_instabilities.steady_johnson_segalman_curve(
    np.linspace(0.1, 10, 50), G0=1.0, lam=1.0, eta_s=0.05, xi_slip=0.2
)
curve["is_non_monotonic"], curve["spinodal_rates"]   # True, (1.866, 6.820)

# Bingham flow in a square duct below and above Bn_crit = 0.530 (Lecture 10)
for tau_y in (0.32, 0.58):
    viscoplastic_admm.solve_2d_duct_bingham_admm(
        nx=24, ny=24, tau_y=tau_y
    )["flow_rate"]  # 0.1384; 2e-07 (no flow)

# start-up of channel flow: the centreline velocity overshoots its steady value (Lecture 12)
w = constants_benchmarks.waters_king_startup_poiseuille(
    np.array([0.0]), np.linspace(0, 12, 601), eta_s=0.1, eta_p=0.9, lam=1.2
)
w["u_centerline"].max() / w["u_steady"][0]   # 1.84
```

## What's inside

**Part I. Objectivity, the conformation tensor and the log-conformation formulation**

| Lecture | Topics | Checked against |
|---|---|---|
| [0. Frame indifference, convected derivatives and finite strain](notebooks/part1_kinematics_conformation/00_frame_indifference_convected_derivatives.ipynb) | frame indifference; upper-convected, corotational and Gordon–Schowalter derivatives; the Finger tensor; the Lodge integral | the transformation under a 3-D rotating frame; $N_2/N_1 = -\xi/2$; the upper-convected Maxwell equation |
| [1. The conformation tensor: positive definiteness, free energy and dissipation](notebooks/part1_kinematics_conformation/01_conformation_tensor_free_energy.ipynb) | the conformation tensor; positive definiteness; free energy and dissipation; Oldroyd-B, FENE-P and Giesekus in extension and shear | the power balance; exact Trouton ratios |
| [2. The high Weissenberg number problem and the log-conformation formulation](notebooks/part1_kinematics_conformation/02_log_conformation.ipynb) | why direct integration fails at high Weissenberg number; the log-conformation decomposition; its limit for equal eigenvalues | the identity $\mathbf{L}\mathbf{C} + \mathbf{C}\mathbf{L}^\top$; second-order convergence |

**Part II. Brownian dynamics of dumbbells and chains**

| Lecture | Topics | Checked against |
|---|---|---|
| [3. Stochastic differential equations and FENE dumbbells](notebooks/part2_brownian_dynamics/03_fene_dumbbells_brownian_dynamics.ipynb) | stochastic differential equations of dumbbells; Hookean, FENE and wormlike-chain springs; the semi-implicit FENE step | `np.roots`; $\langle Q^2\rangle _ {\mathrm{eq}} = 3b/(b+5)$ |
| [4. The Kramers stress and variance reduction with control variates](notebooks/part2_brownian_dynamics/04_kramers_stress_control_variates.ipynb) | the Kramers expression for the stress; statistical error; a Hookean control variate driven by the same random numbers | the exact Hookean start-up; $1/(1 - \rho^2)$ |
| [5. Rouse and Zimm chains with Rotne–Prager–Yamakawa hydrodynamic interactions](notebooks/part2_brownian_dynamics/05_rouse_zimm_chains_hydrodynamic_interaction.ipynb) | Rouse and Zimm relaxation times; the Rotne–Prager–Yamakawa mobility; Brownian dynamics of chains with hydrodynamic interaction | eigenvalues of the Rouse matrix; Gaussian chain statistics; zero divergence of the mobility |

**Part III. Closures, tube models and shear banding**

| Lecture | Topics | Checked against |
|---|---|---|
| [6. Closure approximations: FENE-P, FENE-CR and coil–stretch hysteresis](notebooks/part3_closures_tubes_banding/06_closures_fenep_fenecr.ipynb) | the Peterlin closure; FENE-P and FENE-CR; the closure against Brownian dynamics; coil–stretch hysteresis | the cubic of steady shear; the closed-form steady states |
| [7. Tube models: Rolie-Poly and Pom-Pom](notebooks/part3_closures_tubes_banding/07_tube_models_rolie_poly_pom_pom.ipynb) | the Rolie-Poly model with constraint release; the Pom-Pom model of branched melts | the linear viscoelastic envelope; $\min(q, (1 - \mathrm{Wi} _ s)^{-1})$ |
| [8. Non-monotonic flow curves and shear banding in wormlike micelles](notebooks/part3_closures_tubes_banding/08_shear_banding_wormlike_micelles.ipynb) | non-monotonic flow curves of the Johnson–Segalman model; stress diffusion and the selected stress; a two-species model of wormlike micelles | the limit $\beta_s = 1/8$; uniform total stress; conservation of $n_A + n_B/2$ |

**Part IV. Yield-stress fluids and elastoviscoplasticity**

| Lecture | Topics | Checked against |
|---|---|---|
| [9. Yield-stress fluids: exact Bingham solutions and the error of regularization](notebooks/part4_yield_stress/09_yield_stress_regularization.ipynb) | exact Bingham and Herschel–Bulkley flow in channels and pipes; the Papanastasiou regularization and its creep below the yield stress | the Buckingham–Reiner flow rate; the $1/m$ law |
| [10. The augmented Lagrangian method for Bingham flow in a square duct](notebooks/part4_yield_stress/10_augmented_lagrangian_bingham_duct.ipynb) | the augmented Lagrangian method for Bingham flow; plug and dead corners in a square duct; the critical Bingham number | the series solution for a Newtonian fluid; $2/(2+\sqrt{\pi})$; the exact plane-channel profile |
| [11. Elastoviscoplasticity: the Saramito model, yielding and recoil](notebooks/part4_yield_stress/11_saramito_elastoviscoplasticity.ipynb) | the Saramito model: elastic below the yield stress, viscoelastic above; start-up, oscillation and recoil | the Kelvin–Voigt solution below the yield stress |

**Part V. Micro-macro methods and two-dimensional viscoelastic flow**

| Lecture | Topics | Checked against |
|---|---|---|
| [12. Start-up of viscoelastic channel flow: the Waters–King solution and Brownian configuration fields](notebooks/part5_viscoelastic_flow/12_channel_startup_configuration_fields.ipynb) | start-up of plane Poiseuille flow of an Oldroyd-B fluid; Brownian configuration fields and independent ensembles | the Waters–King solution |
| [13. DEVSS-G stabilization and a coupled two-dimensional log-conformation solver](notebooks/part5_viscoelastic_flow/13_devss_g_two_dimensional_solver.ipynb) | streamfunction–biharmonic capacitance and cosine-transform Poisson solvers; the two-dimensional log-conformation step; DEVSS-G; cavity flow (and Chorin projection in Exercise 3) | a manufactured solution; plane Poiseuille flow; independence of $\alpha$ |
| [14. Viscoelastic cavity flow, constricted channels and the Pakdel–McKinley criterion](notebooks/part5_viscoelastic_flow/14_cavity_flow_pakdel_mckinley.ipynb) | vortex shift in cavity flow; regularized lid; a channel with wavy walls; the Pakdel–McKinley criterion | the Taylor–Couette scaling of Larson, Shaqfeh and Muller |

**Part VI. Suspensions, microrheology and data-driven stress models**

| Lecture | Topics | Checked against |
|---|---|---|
| [15. Lees–Edwards shear, dissipative particle dynamics and discontinuous shear thickening](notebooks/part6_suspensions_microrheology/15_lees_edwards_dpd_shear_thickening.ipynb) | Lees–Edwards boundaries; dissipative particle dynamics; the Wyart–Cates model; a frictional particle simulation | conservation of momentum; the onset $\phi _ {\mathrm{DST}}$ by differentiation |
| [16. Passive microrheology and a frame-invariant, thermodynamically consistent stress model](notebooks/part6_suspensions_microrheology/16_microrheology_stress_models.ipynb) | a probe in a viscoelastic medium; Mason's form of the generalized Stokes–Einstein relation; a tensor-basis stress model with non-negative weights | the exact mean-square displacement; a power-law medium; rotations |
| [17. Project: screening a contraction and slit-die design across scales](notebooks/part6_suspensions_microrheology/17_project_contraction_slit_screening.ipynb) | a screening calculation for a feed duct and a wavy slit that uses the methods of all six parts (assumed parameters and limits) | the lubrication integral; the critical Bingham number |

Worked solutions to all 54 exercises are in [`solutions/`](solutions), one notebook for each lecture.
The 24 models and methods are listed in [docs/atlas.md](docs/atlas.md), a plan for a semester is in
[docs/syllabus.md](docs/syllabus.md), and the symbols and cross-volume conventions are collected in
[docs/notation.md](docs/notation.md).

<p align="center">
<a href="docs/images/models_and_methods.png"><img src="docs/images/models_and_methods.png" width="860" alt="The 24 models and methods as tiles coloured by the part of the course, each with its number, its name, the lecture that introduces it and the function of the package that implements it"></a>
<br>
<sub>The 24 models and methods, with the lecture that introduces each one and the function of the package that implements it; the colour is the part of the course. (<code>scripts/make_readme_map.py</code>)</sub>
</p>

## The `computational_rheology_applied` package

| Module | Purpose |
|---|---|
| `constants_benchmarks` | six sets of assumed material parameters, the critical Bingham number of a square duct, the Waters–King start-up solution, and the list of the 24 models and methods |
| `tensors_kinematics` | convected derivatives, a 3-D test of frame indifference, strain tensors, the free energy of the conformation tensor, the log-conformation decomposition (`log_conformation_decompose_psi`), and an integrator for the Oldroyd-B, Giesekus and FENE-P models |
| `brownian_chains` | the semi-implicit FENE step, Brownian dynamics of Hookean, FENE and wormlike-chain dumbbells with a control variate, the Rotne–Prager–Yamakawa mobility, and Rouse and Zimm chains |
| `entangled_tubes` | the FENE-P and FENE-CR models, coil–stretch hysteresis, and the Rolie-Poly and Pom-Pom models |
| `shear_banding_instabilities` | flow curves of the Johnson–Segalman model, the implicit-midpoint diffusive model in Couette flow, a two-species model of wormlike micelles, and the Pakdel–McKinley number |
| `viscoplastic_admm` | exact Bingham flow in a channel and a pipe, the Papanastasiou regularization, the augmented Lagrangian method in a square duct, and the Saramito model |
| `viscoelastic_fvm_2d` | start-up of channel flow with an Oldroyd-B equation, configuration fields or independent ensembles; cavity flow with the Rosenbrock-1 log-conformation formulation and DEVSS-G; a channel with wavy walls |
| `mesoscopic_suspensions_dpd` | Lees–Edwards boundaries, dissipative particle dynamics in shear, the Wyart–Cates model, and a two-dimensional frictional particle simulation |
| `microrheology_rheoml` | a probe in a viscoelastic medium, Mason's relation for the moduli, a tensor-basis stress model with non-negative weights, and a component-wise network for comparison |
| `plotting` | lazy-loaded publication style and the 14-stop `josey2024` colour palette and colormap (Josey et al., *Nature* 636, 635–639, 2024) |

Run the tests with `pytest -q`. They include unit tests of all nine modules, the 180 checks of
`scripts/validate.py`, targeted physics and numerical regression tests in `tests/test_regressions.py`,
and checks that all 36 notebooks are stored executed, free of errors, synchronized with their
plain-text generators, and with every figure captioned.

## Repository layout

```text
computational_rheology_applied/              the Python package (pure NumPy core + lazy plotting)
notebooks/part1_kinematics_conformation/     Lectures 0-2, executed
notebooks/part2_brownian_dynamics/           Lectures 3-5
notebooks/part3_closures_tubes_banding/      Lectures 6-8
notebooks/part4_yield_stress/                Lectures 9-11
notebooks/part5_viscoelastic_flow/           Lectures 12-14
notebooks/part6_suspensions_microrheology/   Lectures 15-17
solutions/                                   worked solutions to the exercises, executed
tests/                                       unit, validation, regression, and notebook hygiene tests
docs/                                        introduction, list of models and methods, syllabus, notation,
                                             validation report, references, gallery PNGs, and 3 GIFs
scripts/                                     plain-text notebook sources, builder, validator, gallery & animations
MANIFEST.in                                  source-distribution manifest for full sdist testability
myst.yml                                     Jupyter Book 2 configuration
```

The notebooks are built from plain-text sources: edit `scripts/lectures_*.py` or
`scripts/lecture_figures.py` and run `python scripts/build_notebooks.py`, which executes every
notebook in a fresh kernel. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Suggested references

The notebooks are self-contained and do not follow any book. Original papers are named in the
lectures where a model or a method is introduced, and are listed with books for further study in
[docs/references.md](docs/references.md), from Oldroyd's formulation of rheological equations of
state, *Proc. R. Soc. Lond. A* **200**, 523 (1950), to the log-conformation formulation of Fattal
and Kupferman, *J. Non-Newtonian Fluid Mech.* **123**, 281 (2004).

## Companion books

- [computational-rheology-fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals): **Volume I** of the Computational Rheology Trilogy — SI quantities, kinematics, rheometry, GNF and yield-stress channel flows, linear viscoelasticity, Prony spectra, and identifiability.
- [computational-rheology-advanced](https://github.com/ktwyw/computational-rheology-advanced): **Volume III** of the Computational Rheology Trilogy — viscoelastic PDE spectra, LBB inf-sup mixed finite elements, high-order spectral elements, and benchmark singularities.
- [melt-printing](https://github.com/ktwyw/melt-printing): printing molten plastic — hot-end rheology, contact melting, road deposition, cooling, welding, and warping.
- [sheet-die-design](https://github.com/ktwyw/sheet-die-design): coat-hanger sheet dies — non-Newtonian distribution, viscous heating, and die design.
- [dpl](https://github.com/ktwyw/dpl): dynamics of polymeric liquids companion notes and notation.
- [engrheo](https://github.com/ktwyw/engrheo): engineering rheology — viscometric kinematics, linear viscoelasticity, and generalized Newtonian flows.
- [engcfd](https://github.com/ktwyw/engcfd): computational fluid dynamics and finite-volume transport for Newtonian fluids.
- [molecular-simulations-1-foundations](https://github.com/ktwyw/molecular-simulations-1-foundations): molecular dynamics and Monte Carlo simulation from scratch.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational methods in soft matter.
- [engtransport](https://github.com/ktwyw/engtransport): heat and mass transfer through worked problems.
- [computational-materials-science](https://github.com/ktwyw/computational-materials-science): computational materials science across electronic, atomistic, phase-field, and continuum scales.
- [engthink](https://github.com/ktwyw/engthink): computational thinking for engineers.
- [engml-1-foundations](https://github.com/ktwyw/engml-1-foundations), [engml-2-applied](https://github.com/ktwyw/engml-2-applied) and [engml-3-frontier](https://github.com/ktwyw/engml-3-frontier): machine learning and physics-informed modelling, in three volumes.
- [error-analysis](https://github.com/ktwyw/error-analysis): evaluating, propagating and reporting uncertainty.
- [from-formulas-to-programs](https://github.com/ktwyw/from-formulas-to-programs): a first course in programming for engineers.

## Scope and limitations

- **Assumed parameters.** The six parameter sets of `BENCHMARK_FLUIDS_DB` carry the names of kinds
  of fluid (a Boger fluid, a polystyrene melt, a branched polyethylene, a wormlike micellar
  solution, a Carbopol gel, a dense suspension). Their values are assumed and are not fitted to
  measurements.
- **Lectures 0 to 2.** Homogeneous flows only. The integrator is second order and explicit (with
  automatic stiffness-bounded $\boldsymbol{\Psi}$-space sub-stepping).
- **Lectures 3 to 5.** Ensembles are small (hundreds to a few thousand trajectories), so the
  statistical errors are visible; the chains have at most 100 beads and no excluded volume. The
  Zimm relaxation times use pre-averaged hydrodynamic interaction.
- **Lectures 6 to 8.** Single-mode models, except one exercise. The shear-banding calculations are
  one-dimensional with 36 to 96 cells, and the selected stress depends slightly on the grid.
- **Lectures 9 to 11.** The duct solver is for fully developed flow of a Bingham fluid in a square
  duct on grids of up to $64 \times 64$; the yield surfaces are resolved to one cell.
- **Lectures 12 to 14.** The two-dimensional solver uses first-order upwind advection on uniform
  grids of 16 to 28 cells in each direction and is limited to Weissenberg numbers of order 1. The
  channel with wavy walls uses a prescribed velocity field. The Pakdel–McKinley numbers are
  computed with these fields and are not predictions of instability in a real die.
- **Lectures 15 and 16.** The particle simulations are two-dimensional with 28 to 120 particles.
  The stress model of Lecture 16 is fitted to synthetic data.
- **Lecture 17.** The screening calculation is an illustration: its limits on the Pakdel–McKinley
  number are assumed.
- **The code** is written to be read. It is not a replacement for production solvers.

## Roadmap

- Multi-mode constitutive models beyond single-mode closures.
- A higher-order advection scheme for the two-dimensional viscoelastic solver and flow past a
  cylinder.
- Worked examples calibrated against published experimental datasets.

Corrections and suggestions are welcome through the
[issue tracker](https://github.com/ktwyw/computational-rheology-applied/issues).

## Author

**Yanwei Wang**, School of Engineering, Nazarbayev University, Astana, Kazakhstan ·
`wangyanwei@gmail.com` ·
[NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) ·
[GitHub @ktwyw](https://github.com/ktwyw) ·
[ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

## Citing

To cite this book or the `computational_rheology_applied` package, use the **Cite this repository**
button on this page (from [`CITATION.cff`](CITATION.cff)), or:

```bibtex
@software{Wang2026comprheoapplied,
  author  = {Wang, Yanwei},
  title   = {Computational Rheology: Applied},
  version = {1.3.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/computational-rheology-applied}
}
```

## License

- **Code** (`computational_rheology_applied/`, `tests/`, `scripts/` and the code cells of the notebooks): [MIT](LICENSE).
- **Text, figures and notebook outputs** (`docs/`, `notebooks/`, `solutions/`): [CC BY 4.0](DATA_LICENSE.md).
