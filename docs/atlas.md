# The 24 models and methods

Each entry is a constitutive model or a numerical method of the book, with the lecture that introduces it, the function of the package that implements it, and the property that the lecture checks. The list is stored in `computational_rheology_applied.constants_benchmarks.RHEO_ATLAS_DB`.

![The 24 models and methods as tiles coloured by the part of the course](images/models_and_methods.png)

## Part I. Objectivity, the conformation tensor and the log-conformation formulation

| Entry | Lecture | Function | Dimensionless groups | Property checked |
|---|:-:|---|---|---|
| 1. Frame indifference | [0](../notebooks/part1_kinematics_conformation/00_frame_indifference_convected_derivatives.ipynb) | `tensors_kinematics.audit_frame_indifference` | `Wi, De` | `Q(t) T(t) Q(t)^T invariant under rigid-body spin W_frame` |
| 2. Convected derivatives | [0](../notebooks/part1_kinematics_conformation/00_frame_indifference_convected_derivatives.ipynb) | `tensors_kinematics.convected_derivatives` | `Wi, xi` | `N2 / N1 = -xi / 2 in steady simple shear` |
| 3. Positive-definite conformation and free energy | [1](../notebooks/part1_kinematics_conformation/01_conformation_tensor_free_energy.ipynb) | `tensors_kinematics.check_spd_conformation` | `Wi` | `det(C) > 0 and psi(C) = (G/2)(tr C - ln det C - d) >= 0` |
| 4. Log-conformation decomposition | [2](../notebooks/part1_kinematics_conformation/02_log_conformation.ipynb) | `tensors_kinematics.log_conformation_decompose` | `Wi >> 1` | `L = Omega + B + N C^-1 guarantees C = exp(Psi) is strictly SPD` |

## Part II. Brownian dynamics of dumbbells and chains

| Entry | Lecture | Function | Dimensionless groups | Property checked |
|---|:-:|---|---|---|
| 5. Semi-implicit FENE step | [3](../notebooks/part2_brownian_dynamics/03_fene_dumbbells_brownian_dynamics.ipynb) | `brownian_chains.solve_fene_cubic_radial` | `Wi, b = Q0^2/(kT/H)` | `Unique cubic root R in [0, sqrt(b)) prevents Q >= Q0 for all dt > 0` |
| 6. Control variate for the stress | [4](../notebooks/part2_brownian_dynamics/04_kramers_stress_control_variates.ipynb) | `brownian_chains.simulate_dumbbell_bd` | `Wi << 1` | `Coupled Wiener noise cancels O(1) thermal stress fluctuations` |
| 7. Rotne-Prager-Yamakawa mobility | [5](../notebooks/part2_brownian_dynamics/05_rouse_zimm_chains_hydrodynamic_interaction.ipynb) | `brownian_chains.rpy_mobility_tensor` | `h* = a / sqrt(pi kT / H)` | `Symmetric positive-definite 3N x 3N mobility for all r_ij >= 0` |
| 8. Rouse and Zimm relaxation times | [5](../notebooks/part2_brownian_dynamics/05_rouse_zimm_chains_hydrodynamic_interaction.ipynb) | `brownian_chains.simulate_rouse_zimm_chain_bd` | `De_1, h*` | `tau_1 scales from N^2 (free-draining Rouse) to N^(3/2) (Zimm HI)` |

## Part III. Closures, tube models and shear banding

| Entry | Lecture | Function | Dimensionless groups | Property checked |
|---|:-:|---|---|---|
| 9. FENE-P and FENE-CR closures | [6](../notebooks/part3_closures_tubes_banding/06_closures_fenep_fenecr.ipynb) | `entangled_tubes.solve_fenep_fenecr` | `Wi, b` | `Pre-averaging f(tr C) creates transient overshoot against exact FENE BD` |
| 10. Coil-stretch hysteresis | [6](../notebooks/part3_closures_tubes_banding/06_closures_fenep_fenecr.ipynb) | `entangled_tubes.fenep_planar_extension_hysteresis` | `Wi_ext, b >> 1` | `Bistable coil and stretched states near Wi_crit = 1/2` |
| 11. Rolie-Poly model | [7](../notebooks/part3_closures_tubes_banding/07_tube_models_rolie_poly_pom_pom.ipynb) | `entangled_tubes.solve_rolie_poly` | `Wi_d = rate*tau_d, Wi_R = rate*tau_R, beta_CCR` | `CCR restores monotonic shear stress when Wi_d > 1, Wi_R < 1` |
| 12. Pom-Pom model | [7](../notebooks/part3_closures_tubes_banding/07_tube_models_rolie_poly_pom_pom.ipynb) | `entangled_tubes.solve_pom_pom_melt` | `Wi_b, Wi_s, q` | `Backbone stretch caps at q arms: extensional hardening + shear thinning` |
| 13. Diffusive Johnson-Segalman model | [8](../notebooks/part3_closures_tubes_banding/08_shear_banding_wormlike_micelles.ipynb) | `shear_banding_instabilities.solve_1d_diffusive_johnson_segalman` | `Wi, beta, xi, l_d/H` | `Curvature diffusion l_d^2 d^2(tau)/dy^2 selects unique plateau stress` |
| 14. Two-species micelle model | [8](../notebooks/part3_closures_tubes_banding/08_shear_banding_wormlike_micelles.ipynb) | `shear_banding_instabilities.solve_1d_vcm_wormlike_micelles` | `Wi, xi_sciss, l_d/H` | `Conserved monomer n_A + n_B/2 = const under flow-induced scission` |

## Part IV. Yield-stress fluids and elastoviscoplasticity

| Entry | Lecture | Function | Dimensionless groups | Property checked |
|---|:-:|---|---|---|
| 15. Regularized Bingham flow | [9](../notebooks/part4_yield_stress/09_yield_stress_regularization.ipynb) | `viscoplastic_admm.papanastasiou_1d_channel` | `Bn = tau_y H / (eta_p U), m_reg` | `Regularized viscosity creeps at O(1/m) below yield; exact Bn plug has d=0` |
| 16. Augmented Lagrangian for Bingham flow | [10](../notebooks/part4_yield_stress/10_augmented_lagrangian_bingham_duct.ipynb) | `viscoplastic_admm.solve_2d_duct_bingham_admm` | `Bn = tau_y / (G_p H)` | `Exact arrest at Bn_crit = 2/(2 + sqrt(pi)) with dead corners + core plug` |
| 17. Saramito model | [11](../notebooks/part4_yield_stress/11_saramito_elastoviscoplasticity.ipynb) | `viscoplastic_admm.solve_saramito_evp_1d` | `Wi, Bn` | `Hookean solid below tau_y; stored elastic strain drives negative recoil` |

## Part V. Micro-macro methods and two-dimensional viscoelastic flow

| Entry | Lecture | Function | Dimensionless groups | Property checked |
|---|:-:|---|---|---|
| 18. Waters-King start-up solution | [12](../notebooks/part5_viscoelastic_flow/12_channel_startup_configuration_fields.ipynb) | `constants_benchmarks.waters_king_startup_poiseuille` | `El = Wi / Re, beta` | `Underdamped modes overshoot the steady velocity` |
| 19. Brownian configuration fields | [12](../notebooks/part5_viscoelastic_flow/12_channel_startup_configuration_fields.ipynb) | `viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup` | `Wi, El, N_f` | `Spatially correlated dW_k(t) makes div(tau_p) smooth against CONNFFESSIT` |
| 20. DEVSS-G with log-conformation | [13](../notebooks/part5_viscoelastic_flow/13_devss_g_two_dimensional_solver.ipynb) | `viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity` | `Wi, Re, beta` | `Elliptic velocity-gradient split stabilizes beta -> 0 collocated FVM` |
| 21. Pakdel-McKinley criterion | [14](../notebooks/part5_viscoelastic_flow/14_cavity_flow_pakdel_mckinley.ipynb) | `shear_banding_instabilities.pakdel_mckinley_criterion` | `M_PM = sqrt((lam U / R) * (tau_11 / (eta0 * rate)))` | `Purely elastic instability at Re -> 0 when M_PM >= M_crit` |

## Part VI. Suspensions, microrheology and data-driven stress models

| Entry | Lecture | Function | Dimensionless groups | Property checked |
|---|:-:|---|---|---|
| 22. Lees-Edwards dissipative particle dynamics | [15](../notebooks/part6_suspensions_microrheology/15_lees_edwards_dpd_shear_thickening.ipynb) | `mesoscopic_suspensions_dpd.simulate_dpd_shear_2d` | `Pe, sigma^2 = 2 gamma kT` | `Pairwise antisymmetric forces conserve momentum & Galilean shear` |
| 23. Wyart-Cates model | [15](../notebooks/part6_suspensions_microrheology/15_lees_edwards_dpd_shear_thickening.ipynb) | `mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve` | `tau / tau*, phi` | `Stress-activated friction shifts jamming phi_0 -> phi_m, triggering DST` |
| 24. Tensor-basis stress model | [16](../notebooks/part6_suspensions_microrheology/16_microrheology_stress_models.ipynb) | `microrheology_rheoml.fit_thermodynamic_tensor_rheoml` | `De(omega), I_1, det C` | `tau_p = 2 C d(psi)/dC guarantees SO(d) equivariance & dissipation >= 0` |
