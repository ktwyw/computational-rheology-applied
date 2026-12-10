# Computational Rheology: Applied

**Volume II of the Computational Rheology Trilogy — Learning by Computing**

*How the flow of polymer solutions, melts, gels and suspensions is computed, with every model and
method written out in NumPy and checked against an exact solution or an independent calculation.*

![Left: stretch of the polymer and streamlines of an Oldroyd-B fluid in a lid-driven cavity as the Weissenberg number increases. Right: axial velocity of a Bingham fluid in a square duct as the Bingham number increases, with unyielded regions hatched.](images/cavity_and_duct.gif)

*Parts IV–V in motion (Lectures 10 & 13–14): on the left, ramping $\mathrm{Wi}$ from $0$ to $1.4$ in a lid-driven cavity intensifies polymer stretch ($\log _ {10}\operatorname{tr}\mathbf{C}$) beneath the moving lid and shifts the primary vortex upstream; on the right, ramping $\mathrm{Bn}$ towards $2/(2+\sqrt{\pi}) \approx 0.530$ in a square duct grows the rigid central plug and dead corners until flow arrests completely (`scripts/make_readme_animation.py`).*

## Place in the Computational Rheology Trilogy

| Volume | Scope & Level | Core Methods |
|---|---|---|
| **Volume I — [Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** | Upper-level undergraduate / entry graduate first course | SI quantities & kinematics, cone/plate/capillary conversions, GNF & ideal yield-stress flows, 1D channel quadratures, LVE ODEs & $\theta$-stepping, Prony/WLF memory, identifiability, tensor & Langevin bridges |
| **Volume II — [Applied](https://github.com/ktwyw/computational-rheology-applied)** *(this book)* | Graduate & engineering modeling | Frame-indifferent tensor models (Oldroyd-B, Giesekus, FENE-P, Rolie-Poly, Pom-Pom), Brownian dynamics of dumbbells & chains, shear banding, yield-stress ADMM & Saramito EVP, 2D log-conformation viscoelastic flow, DPD/DST suspensions & microrheology |
| **Volume III — [Advanced](https://github.com/ktwyw/computational-rheology-advanced)** | Research & viscoelastic CFD (after Owens & Phillips) | Viscoelastic PDE change of type & corner singularities, $L_2$/NNLS Tikhonov–GCV & Davies–Anderssen spectrum localization, LBB-stable mixed FEM (Taylor–Hood $Q_2\text{--}Q_1$, Marchal–Crochet $4\times 4$ subcells), SUPG/DG/DEVSS/EEME hyperbolic stress transport, GLL spectral elements (staggered $P_N\text{--}P_{N-2}$, Gordon–Hall, LUST), Schur-PCG / GMRES / alternating $\theta$-splitting & K-BKZ memory quadrature, curvilinear benchmarks (cylinder, sphere negative wake, bipolar bearing), enriched SUPG-EE *p*-adaptivity, 3D FENE Brownian dynamics, Doi–Edwards + CCR, and viscoelastic D2Q9 LBM |

The book has six parts. The first treats the kinematics that any constitutive equation must
respect: frame indifference, convected derivatives, the conformation tensor with its free energy,
and the log-conformation formulation that keeps the tensor positive definite at high Weissenberg
number. The second computes the stress of a polymer solution from stochastic simulations of
dumbbells and chains, with a semi-implicit step for finitely extensible springs, variance reduction
and hydrodynamic interaction. The third closes the stochastic models into constitutive equations
(FENE-P, Rolie-Poly, Pom-Pom), compares closures with the simulations, and treats flow curves that
are not monotonic and the shear bands that follow. The fourth treats yield-stress fluids: exact
solutions, the error of regularization, the augmented Lagrangian method that needs none, and a
model that is elastic below the yield stress. The fifth couples the stress to the momentum
equation: start-up of channel flow with configuration fields, and a two-dimensional solver for
cavity flow. The sixth treats particle simulations of suspensions, passive microrheology and a
stress model fitted to data under the constraints of frame indifference and non-negative
dissipation, and closes with a project that uses the methods of all six parts.

Each lecture is an executed Jupyter notebook of about one hour. It states the model and its
equations, works through four short demonstrations, and then repeats by hand the calculation of a
function of the package that it has used. The notebooks share a small Python package,
`computational_rheology_applied`, written to be read as much as to be used; its core needs NumPy
alone. Each lecture has numbered, captioned figures and ends with three exercises: one that
verifies a result, one that looks for a way in which the method fails, and one that asks the reader
to write a solver. A worked solution to every exercise is given in the *Worked solutions* part of
the book.

The material parameters are assumed values of the order of those reported for fluids of each kind;
they are not fitted to measurements. Data that stand for measurements are synthetic: they are
generated in the notebooks from stated laws, so that the answer is known and a method can be judged
against it.

The level is that of graduate students and final-year undergraduates in engineering or the
physical sciences. The lectures assume continuum mechanics at the level of the Navier–Stokes
equations, linear algebra, a little probability, and Python with NumPy (or prior completion of
[Volume I — Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)). The 24
models and methods are listed in the [list of models and methods](atlas.md), symbols and
cross-volume conventions in [Notation and conventions](notation.md), a plan for a semester in the
[syllabus](syllabus.md), the checks of the package in the [validation report](validation.md), and
original papers and books for further study in [Suggested references](references.md).

## Part I. Objectivity, the conformation tensor and the log-conformation formulation

| Lecture | Topics |
|---|---|
| [0. Frame indifference, convected derivatives and finite strain](../notebooks/part1_kinematics_conformation/00_frame_indifference_convected_derivatives.ipynb) | frame indifference; upper-convected, corotational and Gordon–Schowalter derivatives; the Finger tensor; the Lodge integral |
| [1. The conformation tensor: positive definiteness, free energy and dissipation](../notebooks/part1_kinematics_conformation/01_conformation_tensor_free_energy.ipynb) | the conformation tensor; positive definiteness; free energy and dissipation; Oldroyd-B, FENE-P and Giesekus in extension and shear |
| [2. The high Weissenberg number problem and the log-conformation formulation](../notebooks/part1_kinematics_conformation/02_log_conformation.ipynb) | why direct integration fails at high Weissenberg number; the log-conformation decomposition; its limit for equal eigenvalues |

## Part II. Brownian dynamics of dumbbells and chains

| Lecture | Topics |
|---|---|
| [3. Stochastic differential equations and FENE dumbbells](../notebooks/part2_brownian_dynamics/03_fene_dumbbells_brownian_dynamics.ipynb) | stochastic differential equations of dumbbells; Hookean, FENE and wormlike-chain springs; the semi-implicit FENE step |
| [4. The Kramers stress and variance reduction with control variates](../notebooks/part2_brownian_dynamics/04_kramers_stress_control_variates.ipynb) | the Kramers expression for the stress; statistical error; a Hookean control variate driven by the same random numbers |
| [5. Rouse and Zimm chains with Rotne–Prager–Yamakawa hydrodynamic interactions](../notebooks/part2_brownian_dynamics/05_rouse_zimm_chains_hydrodynamic_interaction.ipynb) | Rouse and Zimm relaxation times; the Rotne–Prager–Yamakawa mobility; Brownian dynamics of chains with hydrodynamic interaction |

## Part III. Closures, tube models and shear banding

| Lecture | Topics |
|---|---|
| [6. Closure approximations: FENE-P, FENE-CR and coil–stretch hysteresis](../notebooks/part3_closures_tubes_banding/06_closures_fenep_fenecr.ipynb) | the Peterlin closure; FENE-P and FENE-CR; the closure against Brownian dynamics; coil–stretch hysteresis |
| [7. Tube models: Rolie-Poly and Pom-Pom](../notebooks/part3_closures_tubes_banding/07_tube_models_rolie_poly_pom_pom.ipynb) | the Rolie-Poly model with constraint release; the Pom-Pom model of branched melts |
| [8. Non-monotonic flow curves and shear banding in wormlike micelles](../notebooks/part3_closures_tubes_banding/08_shear_banding_wormlike_micelles.ipynb) | non-monotonic flow curves of the Johnson–Segalman model; stress diffusion and the selected stress; a two-species model of wormlike micelles |

## Part IV. Yield-stress fluids and elastoviscoplasticity

| Lecture | Topics |
|---|---|
| [9. Yield-stress fluids: exact Bingham solutions and the error of regularization](../notebooks/part4_yield_stress/09_yield_stress_regularization.ipynb) | exact Bingham and Herschel–Bulkley flow in channels and pipes; the Papanastasiou regularization and its creep below the yield stress |
| [10. The augmented Lagrangian method for Bingham flow in a square duct](../notebooks/part4_yield_stress/10_augmented_lagrangian_bingham_duct.ipynb) | the augmented Lagrangian method for Bingham flow; plug and dead corners in a square duct; the critical Bingham number |
| [11. Elastoviscoplasticity: the Saramito model, yielding and recoil](../notebooks/part4_yield_stress/11_saramito_elastoviscoplasticity.ipynb) | the Saramito model: elastic below the yield stress, viscoelastic above; start-up, oscillation and recoil |

## Part V. Micro-macro methods and two-dimensional viscoelastic flow

| Lecture | Topics |
|---|---|
| [12. Start-up of viscoelastic channel flow: the Waters–King solution and Brownian configuration fields](../notebooks/part5_viscoelastic_flow/12_channel_startup_configuration_fields.ipynb) | start-up of plane Poiseuille flow of an Oldroyd-B fluid; Brownian configuration fields and independent ensembles |
| [13. DEVSS-G stabilization and a coupled two-dimensional log-conformation solver](../notebooks/part5_viscoelastic_flow/13_devss_g_two_dimensional_solver.ipynb) | streamfunction–biharmonic capacitance and cosine-transform Poisson solvers; the two-dimensional log-conformation step; DEVSS-G; cavity flow (and Chorin projection in Exercise 3) |
| [14. Viscoelastic cavity flow, constricted channels and the Pakdel–McKinley criterion](../notebooks/part5_viscoelastic_flow/14_cavity_flow_pakdel_mckinley.ipynb) | vortex shift in cavity flow; regularized lid; a channel with wavy walls; the Pakdel–McKinley criterion |

## Part VI. Suspensions, microrheology and data-driven stress models

| Lecture | Topics |
|---|---|
| [15. Lees–Edwards shear, dissipative particle dynamics and discontinuous shear thickening](../notebooks/part6_suspensions_microrheology/15_lees_edwards_dpd_shear_thickening.ipynb) | Lees–Edwards boundaries; dissipative particle dynamics; the Wyart–Cates model; a frictional particle simulation |
| [16. Passive microrheology and a frame-invariant, thermodynamically consistent stress model](../notebooks/part6_suspensions_microrheology/16_microrheology_stress_models.ipynb) | a probe in a viscoelastic medium; Mason's form of the generalized Stokes–Einstein relation; a tensor-basis stress model with non-negative weights |
| [17. Project: screening a contraction and slit-die design across scales](../notebooks/part6_suspensions_microrheology/17_project_contraction_slit_screening.ipynb) | a screening calculation for a feed duct and a wavy slit that uses the methods of all six parts (assumed parameters and limits) |

## Where to start

| If you are… | Read |
|---|---|
| new to constitutive equations | Lectures 0 and 1 |
| writing a viscoelastic flow solver | Lectures 2, 12, 13 and 14 |
| simulating polymer molecules | Lectures 3 to 5 |
| choosing a model for a melt or a micellar solution | Lectures 6 to 8 |
| computing the flow of a paste or a gel | Lectures 9 to 11 |
| working with suspensions or microrheology | Lectures 15 and 16 |
| short of time | Lectures 0, 2, 3, 10 and 12 |

## Companion books

- [computational-rheology-fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals): Volume I of the Computational Rheology Trilogy — SI quantities, kinematics, rheometry, GNF and yield-stress channel flows, linear viscoelasticity, Prony spectra, and identifiability.
- [computational-rheology-advanced](https://github.com/ktwyw/computational-rheology-advanced): Volume III of the Computational Rheology Trilogy — viscoelastic PDE spectra, LBB inf-sup mixed finite elements, high-order spectral elements, and benchmark singularities.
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

## Author and licence

- **Author:** Yanwei Wang, School of Engineering, Nazarbayev University, Astana, Kazakhstan (`wangyanwei@gmail.com`) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [GitHub @ktwyw](https://github.com/ktwyw) · [ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)
- **Repository:** [github.com/ktwyw/computational-rheology-applied](https://github.com/ktwyw/computational-rheology-applied)
- **Licence:** Source code under the [MIT Licence](https://github.com/ktwyw/computational-rheology-applied/blob/main/LICENSE); original explanatory prose, figures, and notebook outputs under [CC BY 4.0](https://github.com/ktwyw/computational-rheology-applied/blob/main/DATA_LICENSE.md).
