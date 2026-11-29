# An 18-week syllabus

One lecture a week, each with its three exercises. The lectures take about an hour to read and run;
the exercises take two to four hours.

| Week | Lecture | Exercises |
|---|---|---|
| 1 | 0. Frame indifference, convected derivatives and finite strain | verify the identity between the convected derivatives; a sample on a turntable; a Lodge integral with flow reversal |
| 2 | 1. The conformation tensor | Trouton ratios; a tensor that is not positive definite; a Giesekus integrator |
| 3 | 2. The log-conformation formulation | derivative of the matrix exponential; failure of the direct update; a three-dimensional integrator |
| 4 | 3. Stochastic differential equations and FENE dumbbells | the equilibrium distribution; overstretching of the explicit scheme; a vectorized semi-implicit code |
| 5 | 4. The Kramers stress and control variates | equilibrium averages; a control variate with independent random numbers; moduli from oscillatory shear |
| 6 | 5. Rouse and Zimm chains | Gaussian chain statistics; failure of the Oseen tensor; a Cholesky-based integrator |
| 7 | 6. FENE-P, FENE-CR and coil–stretch hysteresis | the cubic of steady shear; two implementation errors; the three branches of steady states |
| 8 | 7. Rolie-Poly and Pom-Pom | limits of the Pom-Pom model; no stretch limit and no constraint release; three modes |
| 9 | 8. Shear banding | the limit $\beta_s = 1/8$; no stress diffusion; interface width |
| 10 | 9. Exact Bingham solutions and regularization | flow rate in a pipe; creep below the yield stress; Herschel–Bulkley profiles |
| 11 | 10. The augmented Lagrangian method | the critical Bingham number; a plane-channel estimate for a duct; a one-dimensional solver |
| 12 | 11. The Saramito model | loading below the yield stress; a model without elasticity; flow in a channel |
| 13 | 12. Start-up of channel flow and configuration fields | underdamped range; refinement with independent ensembles; a separate implementation |
| 14 | 13. DEVSS-G and a two-dimensional solver | independence of $\alpha$; low solvent viscosity; a projection step |
| 15 | 14. Cavity flow and the Pakdel–McKinley criterion | critical Weissenberg number; a uniform lid and a straight channel; locating the vortex |
| 16 | 15. Dissipative particle dynamics and shear thickening | onset of the S-shaped curve; friction on laboratory velocities; controlled rate |
| 17 | 16. Microrheology and a stress model fitted to data | plateau and long-time diffusion; rotation and negative dissipation; use in an integrator |
| 18 | 17. Project | pressure drop and start-up pressure; a Newtonian calculation; a search for the largest admissible rate |

## Shorter courses

- **Six weeks on viscoelastic flow computation:** Lectures 0, 1, 2, 12, 13 and 14.
- **Six weeks on stochastic simulation of polymers:** Lectures 3, 4, 5, 6, 12 and 15.
- **Four weeks on yield-stress fluids:** Lectures 9, 10, 11 and 17.
