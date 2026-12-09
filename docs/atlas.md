# The 24 models and methods

Each entry is a constitutive model or a numerical method of the book, with the lecture that introduces it (Lectures 0–16; Lecture 17 combines all six parts in a screening study), the package function that implements it, and the physical or numerical property verified in the lecture. The metadata table is stored in `computational_rheology_applied.constants_benchmarks.RHEO_ATLAS_DB`.

![The 24 models and methods as tiles coloured by the part of the course](images/models_and_methods.png)

## Part I. Objectivity, the conformation tensor and the log-conformation formulation

| Entry | Lec. | Module & function | Groups | Property checked |
|---|:-:|---|---|---|
| 1. Frame indifference | [0](../notebooks/part1_kinematics_conformation/00_frame_indifference_convected_derivatives.ipynb) | *tensors_kinematics*<br>`audit_frame_indifference` | $\mathrm{Wi},\,\mathrm{De}$ | $\mathbf{Q}(t)\mathbf{T}(t)\mathbf{Q}(t)^\top$ invariant under rigid-body spin $\boldsymbol{\Omega} _ f$ |
| 2. Convected derivatives | [0](../notebooks/part1_kinematics_conformation/00_frame_indifference_convected_derivatives.ipynb) | *tensors_kinematics*<br>`convected_derivatives` | $\mathrm{Wi},\,\xi$ | $N_2 / N_1 = -\xi / 2$ in steady simple shear |
| 3. Positive-definite conformation and free energy | [1](../notebooks/part1_kinematics_conformation/01_conformation_tensor_free_energy.ipynb) | *tensors_kinematics*<br>`check_spd_conformation` | $\mathrm{Wi}$ | $\det\mathbf{C} > 0$ and $\psi(\mathbf{C}) = \tfrac{1}{2}G_0(\operatorname{tr}\mathbf{C} - \ln\det\mathbf{C} - d) \ge 0$ |
| 4. Log-conformation decomposition | [2](../notebooks/part1_kinematics_conformation/02_log_conformation.ipynb) | *tensors_kinematics*<br>`log_conformation_decompose` | $\mathrm{Wi} \gg 1$ | $\mathbf{L} = \boldsymbol{\Omega} + \mathbf{B} + \mathbf{N}\mathbf{C}^{-1}$ keeps $\mathbf{C} = \exp\boldsymbol{\Psi}$ strictly SPD |

## Part II. Brownian dynamics of dumbbells and chains

| Entry | Lec. | Module & function | Groups | Property checked |
|---|:-:|---|---|---|
| 5. Semi-implicit FENE step | [3](../notebooks/part2_brownian_dynamics/03_fene_dumbbells_brownian_dynamics.ipynb) | *brownian_chains*<br>`solve_fene_cubic_radial` | $\mathrm{Wi},\,b$ | Unique cubic root $R \in [0, \sqrt{b})$ prevents $Q \ge Q_0$ for any $\Delta t > 0$ |
| 6. Control variate for the stress | [4](../notebooks/part2_brownian_dynamics/04_kramers_stress_control_variates.ipynb) | *brownian_chains*<br>`simulate_dumbbell_bd` | $\mathrm{Wi} \ll 1$ | Coupled Wiener noise cancels $O(1)$ thermal stress fluctuations |
| 7. Rotne–Prager–Yamakawa mobility | [5](../notebooks/part2_brownian_dynamics/05_rouse_zimm_chains_hydrodynamic_interaction.ipynb) | *brownian_chains*<br>`rpy_mobility_tensor` | $h^{\ast} = \frac{a}{\sqrt{\pi k_B T / H}}$ | Symmetric positive-definite $3N\times 3N$ mobility and $\nabla\cdot\mathbf{D} = \mathbf{0}$ for all $r _ {ij} \ge 0$ |
| 8. Rouse and Zimm relaxation times | [5](../notebooks/part2_brownian_dynamics/05_rouse_zimm_chains_hydrodynamic_interaction.ipynb) | *brownian_chains*<br>`simulate_rouse_zimm_chain_bd` | $\mathrm{De} _ 1,\,h^{\ast}$ | Longest mode $\tau_1$ scales from $N^2$ (Rouse) to $N^{3/2}$ (pre-averaged Zimm) |

## Part III. Closures, tube models and shear banding

| Entry | Lec. | Module & function | Groups | Property checked |
|---|:-:|---|---|---|
| 9. FENE-P and FENE-CR closures | [6](../notebooks/part3_closures_tubes_banding/06_closures_fenep_fenecr.ipynb) | *entangled_tubes*<br>`solve_fenep_fenecr` | $\mathrm{Wi},\,b$ | Pre-averaging $f(\operatorname{tr}\mathbf{C})$ overestimates transient overshoot against FENE BD |
| 10. Coil–stretch hysteresis | [6](../notebooks/part3_closures_tubes_banding/06_closures_fenep_fenecr.ipynb) | *entangled_tubes*<br>`fenep_planar_extension_hysteresis` | $\mathrm{Wi} _ {\mathrm{ext}},\,\kappa$ | Conformation-dependent drag creates bistable loop on $[2\kappa/(1+\kappa)^2,\,1/2]$ |
| 11. Rolie-Poly model | [7](../notebooks/part3_closures_tubes_banding/07_tube_models_rolie_poly_pom_pom.ipynb) | *entangled_tubes*<br>`solve_rolie_poly` | $\mathrm{Wi} _ d,\,\mathrm{Wi} _ R,\,\beta _ {\mathrm{CCR}}$ | Convective constraint release restores monotonic shear stress when $\mathrm{Wi} _ d > 1$ |
| 12. Pom-Pom model | [7](../notebooks/part3_closures_tubes_banding/07_tube_models_rolie_poly_pom_pom.ipynb) | *entangled_tubes*<br>`solve_pom_pom_melt` | $\mathrm{Wi} _ b,\,\mathrm{Wi} _ s,\,q$ | Backbone stretch $\bar{\lambda} \le q$ gives extensional hardening with shear thinning |
| 13. Diffusive Johnson–Segalman model | [8](../notebooks/part3_closures_tubes_banding/08_shear_banding_wormlike_micelles.ipynb) | *shear_banding_instabilities*<br>`solve_1d_diffusive_johnson_segalman` | $\mathrm{Wi},\,\beta_s,\,\xi,\,\ell_d/H$ | Stress diffusion $\ell_d^2 \partial_y^2\boldsymbol{\tau}$ selects a perturbation-independent plateau stress |
| 14. Two-species micelle scission model | [8](../notebooks/part3_closures_tubes_banding/08_shear_banding_wormlike_micelles.ipynb) | *shear_banding_instabilities*<br>`solve_1d_vcm_wormlike_micelles` | $\mathrm{Wi},\,\xi _ {\mathrm{sciss}},\,\epsilon,\,\ell_d/H$ | Reversible $A \rightleftharpoons 2B$ scission conserves total monomer $\langle n_A + \tfrac{1}{2}n_B\rangle$ |

## Part IV. Yield-stress fluids and elastoviscoplasticity

| Entry | Lec. | Module & function | Groups | Property checked |
|---|:-:|---|---|---|
| 15. Regularized Bingham flow | [9](../notebooks/part4_yield_stress/09_yield_stress_regularization.ipynb) | *viscoplastic_admm*<br>`papanastasiou_1d_channel` | $\mathrm{Bn} = \frac{\tau_y}{GH},\,\frac{m\tau_y}{\eta_p}$ | Papanastasiou viscosity creeps at $O(1/m)$ below $\tau_y$; exact Bingham plug has $\dot{\gamma}=0$ |
| 16. Augmented Lagrangian for Bingham flow | [10](../notebooks/part4_yield_stress/10_augmented_lagrangian_bingham_duct.ipynb) | *viscoplastic_admm*<br>`solve_2d_duct_bingham_admm` | $\mathrm{Bn} = \frac{\tau_y}{GH}$ | Exact arrest at $\mathrm{Bn} _ {\mathrm{crit}} = 2/(2 + \sqrt{\pi})$ with stagnant corners and core plug |
| 17. Saramito model | [11](../notebooks/part4_yield_stress/11_saramito_elastoviscoplasticity.ipynb) | *viscoplastic_admm*<br>`solve_saramito_evp_1d` | $\mathrm{Wi},\,\mathrm{Bn}$ | Kelvin–Voigt solid below $\tau_y$; stored elastic stress drives negative recoil on unloading |

## Part V. Micro-macro methods and two-dimensional viscoelastic flow

| Entry | Lec. | Module & function | Groups | Property checked |
|---|:-:|---|---|---|
| 18. Waters–King start-up solution | [12](../notebooks/part5_viscoelastic_flow/12_channel_startup_configuration_fields.ipynb) | *constants_benchmarks*<br>`waters_king_startup_poiseuille` | $\mathrm{El},\,\beta_s$ | Underdamped shear-wave modes overshoot the steady Poiseuille velocity |
| 19. Brownian configuration fields | [12](../notebooks/part5_viscoelastic_flow/12_channel_startup_configuration_fields.ipynb) | *viscoelastic_fvm_2d*<br>`solve_1d_channel_viscoelastic_startup` | $\mathrm{Wi},\,\mathrm{El},\,N_f$ | Spatially correlated $d\mathbf{W} _ k(t)$ keeps $\partial_y\tau _ {p,xy}$ smooth compared with CONNFFESSIT |
| 20. DEVSS-G with log-conformation | [13](../notebooks/part5_viscoelastic_flow/13_devss_g_two_dimensional_solver.ipynb) | *viscoelastic_fvm_2d*<br>`solve_2d_viscoelastic_cavity` | $\mathrm{Wi},\,\mathrm{Re},\,\beta_s$ | Elliptic DEVSS-G biharmonic split stabilizes coupled 2-D cavity flow at small $\beta_s$ |
| 21. Pakdel–McKinley criterion | [14](../notebooks/part5_viscoelastic_flow/14_cavity_flow_pakdel_mckinley.ipynb) | *shear_banding_instabilities*<br>`pakdel_mckinley_criterion` | $\mathcal{M} = \sqrt{\frac{\lambda U}{\mathcal{R}}\frac{\tau _ {11}}{\eta_0\dot{\gamma}}}$ | Vanishes on straight streamlines ($\mathcal{R} = \infty$) and reproduces the Taylor–Couette scaling |

## Part VI. Suspensions, microrheology and data-driven stress models

| Entry | Lec. | Module & function | Groups | Property checked |
|---|:-:|---|---|---|
| 22. Lees–Edwards dissipative particle dynamics | [15](../notebooks/part6_suspensions_microrheology/15_lees_edwards_dpd_shear_thickening.ipynb) | *mesoscopic_suspensions_dpd*<br>`simulate_dpd_shear_2d` | $\mathrm{Pe},\,\sigma^2 = 2\gamma k_B T$ | Pairwise antisymmetric forces conserve total momentum and preserve Galilean shear |
| 23. Wyart–Cates model | [15](../notebooks/part6_suspensions_microrheology/15_lees_edwards_dpd_shear_thickening.ipynb) | *mesoscopic_suspensions_dpd*<br>`wyart_cates_dst_flow_curve` | $\tau / \tau^{\ast},\,\phi$ | Stress-activated friction shifts jamming $\phi_0 \to \phi_m$, producing S-shaped DST |
| 24. Tensor-basis stress model | [16](../notebooks/part6_suspensions_microrheology/16_microrheology_stress_models.ipynb) | *microrheology_rheoml*<br>`fit_thermodynamic_tensor_rheoml` | $\mathrm{De}(\omega),\,I_1,\,\det\mathbf{C}$ | $\boldsymbol{\tau} _ p = 2\mathbf{C}\,\partial\psi/\partial\mathbf{C}$ with $w_k \ge 0$ guarantees $\mathrm{SO}(d)$ equivariance and non-negative dissipation |
