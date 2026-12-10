"""Text and code of lectures 06 to 11, as plain data for scripts/build_notebooks.py."""

LECTURES_06_11 = [
    {
        "num": r'''06''',
        "slug": r'''06_closures_fenep_fenecr''',
        "title": r'''6. Closure approximations: FENE-P, FENE-CR and coil–stretch hysteresis''',
        "hook": r'''The simulations of Part II resolve the distribution of molecular extensions, but they are too expensive to run in every cell of a flow calculation, where one would prefer to transport a single tensor $\mathbf{C}$. For the FENE spring no closed equation for $\mathbf{C}$ exists: the nonlinear force couples the second moment of the extension to all higher moments. A closure approximation replaces the average of the force by the force at the average extension, $\langle Q_i Q_j / (1 - Q^2/Q_0^2)\rangle \approx f(\operatorname{tr}\mathbf{C})\,C _ {ij}$. This gives the FENE-P model (the approximation of Peterlin) and its variant FENE-CR (Chilcott and Rallison), which has a constant shear viscosity.

This lecture derives both models and compares FENE-P with the Brownian dynamics simulation that it approximates; in start-up of shear the closure overestimates the peak of the stress (Keunings, 1997). It then adds a drag that depends on the conformation, which leads to the coil–stretch hysteresis predicted by de Gennes (1974).''',
        "objectives": [
            r'''Derive the function $f(\mathbf{C}) = (b - 3)/(b - \operatorname{tr}\mathbf{C})$, with $f(\mathbf{I}) = 1$, and compare the FENE-P and FENE-CR models in shear (`entangled_tubes.solve_fenep_fenecr`).''',
            r'''Check the cubic equation $f^3 - f^2 = 2\,\mathrm{Wi}^2/b$ of steady shear for FENE-P, and the constant shear viscosity of FENE-CR.''',
            r'''Measure the error of the closure in start-up of shear against a Brownian dynamics simulation of FENE dumbbells (`brownian_chains.simulate_dumbbell_bd`).''',
            r'''Compute the coil–stretch hysteresis in planar extension with a conformation-dependent drag (`entangled_tubes.fenep_planar_extension_hysteresis`).''',
        ],
        "sec1_md": r'''## 1. Closure approximations: FENE-P and FENE-CR

The equation for the second moment of the connector of a FENE dumbbell contains the average $\langle (1 - Q^2/b)^{-1}\mathbf{Q}\mathbf{Q}^\top\rangle$, which is not a function of the second moment. This lecture uses the normalization in which the conformation tensor at equilibrium is $\mathbf{C} _ {\mathrm{eq}} = \mathbf{I}$, so that $\operatorname{tr}\mathbf{C} _ {\mathrm{eq}} = 3 < b$. The approximation of Peterlin replaces $Q^2$ in the denominator of the spring force by its average, which is proportional to $\operatorname{tr}\mathbf{C}$, with a factor chosen so that $f(\mathbf{I}) = 1$:

$$
f(\mathbf{C}) = \frac{b - 3}{b - \operatorname{tr}\mathbf{C}}, \qquad \operatorname{tr}\mathbf{C} < b
$$

Two models follow, depending on whether the term $\mathbf{I}$ of the relaxation is also multiplied by $f(\mathbf{C})$:

| Model | Evolution equation | Polymer stress $\boldsymbol{\tau} _ p$ | Shear viscosity $\eta_p(\mathrm{Wi})$ |
| :--- | :--- | :--- | :--- |
| FENE-P (Peterlin, 1966; Bird et al., 1980) | $\stackrel{\nabla}{\mathbf{C}} = -\frac{1}{\lambda}\bigl(f(\mathbf{C})\mathbf{C} - \mathbf{I}\bigr)$ | $G_0\bigl(f(\mathbf{C})\mathbf{C} - \mathbf{I}\bigr)$ | decreases: $\eta _ {p,0}/f \propto \mathrm{Wi}^{-2/3}$ at high $\mathrm{Wi}$ |
| FENE-CR (Chilcott and Rallison, 1988) | $\stackrel{\nabla}{\mathbf{C}} = -\frac{f(\mathbf{C})}{\lambda}(\mathbf{C} - \mathbf{I})$ | $G_0\,f(\mathbf{C})(\mathbf{C} - \mathbf{I})$ | constant: $\eta_p = \eta _ {p,0}$ |

In steady simple shear ($L _ {xy} = \dot{\gamma}$, $\mathrm{Wi} = \lambda\dot{\gamma}$) the components of $\mathbf{C}$ can be eliminated from the FENE-P equations, which leaves a cubic equation for the steady value of $f$:

$$
f^3 - f^2 - \frac{2\,\mathrm{Wi}^2}{b} = 0, \qquad \eta_p^{\mathrm{FENE\text{-}P}}(\mathrm{Wi}) = \frac{\eta_{p,0}}{f(\mathrm{Wi})}, \qquad N_1^{\mathrm{FENE\text{-}P}}(\mathrm{Wi}) = \frac{2\,G_0\,\mathrm{Wi}^2}{f(\mathrm{Wi})^2}
$$''',
        "demo1_code": r'''heading("Demonstration 1: steady shear of the FENE-P and FENE-CR models")
b_demo1 = 50.0
lam_d1, eta_p_d1 = 1.0, 1.0
wi_sweep = np.geomspace(0.25, 14.0, 9)
eta_fp, eta_fcr, eta_fp_exact = [], [], []
n1_fp, n1_fcr = [], []

for wi_val in wi_sweep:
    t_end = max(10.0, 18.0 / min(1.0, wi_val))
    t_g = np.linspace(0.0, t_end, 220)
    L_sh = lambda _t, g=wi_val: np.array([[0.0, g, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    sol_p = entangled_tubes.solve_fenep_fenecr(L_sh, t_g, lam=lam_d1, eta_p=eta_p_d1, b_ext=b_demo1, variant="fenep")
    sol_cr = entangled_tubes.solve_fenep_fenecr(L_sh, t_g, lam=lam_d1, eta_p=eta_p_d1, b_ext=b_demo1, variant="fenecr")

    eta_fp.append(float(sol_p["tau_p"][-1, 0, 1] / wi_val))
    eta_fcr.append(float(sol_cr["tau_p"][-1, 0, 1] / wi_val))
    n1_fp.append(float(sol_p["tau_p"][-1, 0, 0] - sol_p["tau_p"][-1, 1, 1]))
    n1_fcr.append(float(sol_cr["tau_p"][-1, 0, 0] - sol_cr["tau_p"][-1, 1, 1]))

    # Exact real root >= 1 of f^3 - f^2 - 2*Wi^2/b = 0:
    roots = np.roots([1.0, -1.0, 0.0, -2.0 * (wi_val**2) / b_demo1])
    f_real = float(np.max(roots[np.isclose(roots.imag, 0.0)].real))
    eta_fp_exact.append(eta_p_d1 / f_real)

eta_fp = np.array(eta_fp)
eta_fcr = np.array(eta_fcr)
eta_fp_exact = np.array(eta_fp_exact)

print(f"{'Wi':>6s} | {'eta_p (FENE-P)':>15s} | {'Exact Cubic':>12s} | {'eta_p (FENE-CR)':>16s} | {'N1 (FENE-P)':>12s}")
print("-" * 72)
for w, ep, ex, ecr, n1v in zip(wi_sweep, eta_fp, eta_fp_exact, eta_fcr, n1_fp):
    print(f"{w:6.2f} | {ep:15.5f} | {ex:12.5f} | {ecr:16.5f} | {n1v:12.4f}")

assert np.allclose(eta_fcr, eta_p_d1, rtol=2e-3, atol=2e-3)
assert np.allclose(eta_fp, eta_fp_exact, rtol=4e-3, atol=4e-3)
assert eta_fp[-1] < 0.45 * eta_p_d1

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].semilogx(wi_sweep, eta_fcr, "s-", color="#4d66b3", lw=2.0, label=r"FENE-CR (constant $\eta_p$)")
axes[0].semilogx(wi_sweep, eta_fp, "o-", color="#b82531", lw=2.0, label=r"FENE-P (log-$\mathbf{C}$ RK2)")
axes[0].semilogx(wi_sweep, eta_fp_exact, "k--", lw=1.5, label=r"Exact cubic $f^3 - f^2 = 2\mathrm{Wi}^2/b$")
axes[0].set_xlabel(r"Weissenberg number $\mathrm{Wi} = \lambda\dot{\gamma}$")
axes[0].set_ylabel(r"Normalized polymer viscosity $\eta_p / \eta_{p,0}$")
axes[0].set_title(r"Polymer viscosity ($b = 50$)")
axes[0].legend(fontsize=8)

axes[1].loglog(wi_sweep, n1_fcr, "s-", color="#4d66b3", lw=2.0, label="FENE-CR $N_1$")
axes[1].loglog(wi_sweep, n1_fp, "o-", color="#b82531", lw=2.0, label="FENE-P $N_1$")
axes[1].set_xlabel(r"Weissenberg number $\mathrm{Wi} = \lambda\dot{\gamma}$")
axes[1].set_ylabel(r"First normal stress difference $N_1 / G_0$")
axes[1].set_title(r"First normal stress difference")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** The FENE-CR model multiplies both relaxation terms by $f(\mathbf{C})$, so that $C _ {yy} = C _ {zz} = 1$ in simple shear and the shear viscosity is constant, $\eta_p(\mathrm{Wi}) = \eta _ {p,0}$, as in a Boger fluid. The FENE-P model follows the cubic equation $f^3 - f^2 = 2\,\mathrm{Wi}^2/b$ to within 0.2 %.

---

## 2. The error of the closure: FENE-P against Brownian dynamics

The FENE-P model does not reproduce the Brownian dynamics simulation in all flows. In a fast start-up ($\mathrm{Wi} \gg 1$) the dumbbells of the simulation have a broad distribution of lengths $Q$. Those that stretch first reach the steep part of the spring force, $(1 - Q^2/b)^{-1}$, and resist further stretching while the others are still short. In the FENE-P model every dumbbell has the stiffness of the average extension, $f(\langle Q^2\rangle)$. The model is therefore too soft early in the start-up, until $\operatorname{tr}\mathbf{C}$ approaches $b$, and its stress then overshoots that of the simulation (Keunings, 1997; Herrchen and Öttinger, 1997).''',
        "demo2_code": r'''heading("Demonstration 2: start-up of shear: FENE-P against Brownian dynamics of FENE dumbbells")
b_d2 = 50.0
wi_d2 = 6.0
t_d2 = np.linspace(0.0, 5.0, 201)
L_startup = lambda _t: np.array([[0.0, wi_d2, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

# Match exact zero-shear FENE dumbbell viscosity eta_p0 = b / (b + 5) in dimensionless BD units:
eta_match = b_d2 / (b_d2 + 5.0)
fp_start = entangled_tubes.solve_fenep_fenecr(
    L_startup, t_d2, lam=1.0, eta_p=eta_match, b_ext=b_d2, variant="fenep"
)
bd_start = brownian_chains.simulate_dumbbell_bd(
    L_startup, t_d2, model="fene", b_ext=b_d2, n_trajectories=1800, control_variate=True, seed=42
)

txy_fp_t = fp_start["tau_p"][:, 0, 1]
txy_bd_t = bd_start["tau_xy"]
peak_fp = float(np.max(txy_fp_t))
peak_bd = float(np.max(txy_bd_t))
steady_fp = float(txy_fp_t[-1])
steady_bd = float(np.mean(txy_bd_t[-25:]))
overshoot_excess_pct = 100.0 * (peak_fp - peak_bd) / peak_bd

print(f"Peak transient shear stress  : FENE-P = {peak_fp:.4f} against FENE Brownian dynamics = {peak_bd:.4f} (+{overshoot_excess_pct:.1f}% closure overshoot)")
print(f"Steady-state shear stress    : FENE-P = {steady_fp:.4f} against FENE Brownian dynamics = {steady_bd:.4f}")
print(f"FENE BD overstretched springs: {bd_start['overstretched_count']} (strictly < sqrt(b) = {math.sqrt(b_d2):.2f})")

assert bd_start["overstretched_count"] == 0
assert peak_fp > 1.07 * peak_bd
assert abs(steady_fp - steady_bd) / steady_bd < 0.05

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(t_d2, txy_fp_t, color="#b82531", lw=2.2, label="Pre-averaged FENE-P closure")
axes[0].plot(t_d2, txy_bd_t, color="#4d66b3", lw=1.9, label="FENE Brownian dynamics ($N=1800$, CV)")
axes[0].fill_between(
    t_d2,
    txy_bd_t - 1.96 * bd_start["std_err_tau_xy"],
    txy_bd_t + 1.96 * bd_start["std_err_tau_xy"],
    color="#4d66b3",
    alpha=0.20,
    label="BD 95% CI",
)
axes[0].set_xlabel(r"Dimensionless time $t / \lambda$")
axes[0].set_ylabel(r"Shear stress $\tau_{xy} / (n k_B T)$")
axes[0].set_title(r"Shear stress in start-up ($\mathrm{Wi} = 6$, $b = 50$)")
axes[0].legend(fontsize=8)

axes[1].plot(t_d2, fp_start["trace_C"] * (b_d2 / (b_d2 + 5.0)), color="#b82531", lw=2.2, label=r"FENE-P scaled $\operatorname{tr}\mathbf{C}$")
axes[1].plot(t_d2, bd_start["mean_Q2"], color="#4d66b3", lw=1.9, label=r"FENE Brownian dynamics $\langle Q^2\rangle$")
axes[1].axhline(b_d2, color="black", ls=":", lw=1.2, label=f"Limit $b = {b_d2:.0f}$")
axes[1].set_xlabel(r"Dimensionless time $t / \lambda$")
axes[1].set_ylabel(r"Mean-square extension $\langle Q^2\rangle$")
axes[1].set_title(r"Mean-square extension")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** With the zero-shear viscosity matched, $\eta _ {p,0} = b/(b+5)$, the FENE-P model overestimates the peak of the shear stress in start-up by about 10 %, and its steady value is within 2 % of that of the simulation.

---

## 3. Coil–stretch hysteresis with a conformation-dependent drag

In planar extension, $\mathbf{L} = \operatorname{diag}(\dot{\varepsilon}, -\dot{\varepsilon}, 0)$, the FENE-P model with a constant friction coefficient passes smoothly and reversibly from the coiled to the stretched state near $\mathrm{Wi} _ {\mathrm{ext}} = \lambda\dot{\varepsilon} = 1/2$. Experiments on single DNA molecules (Schroeder, Babcock, Shaqfeh and Chu, 2003) showed hysteresis instead: over a range of $\mathrm{Wi} _ {\mathrm{ext}}$ a molecule can be either coiled or stretched, depending on its history.

De Gennes (1974) had predicted this. In a coil the outer segments shield the inner ones from the flow, and the drag $\zeta_0$ is small. A stretched molecule exposes its whole length, and the drag is larger, $\zeta(x)/\zeta_0 \approx 1 + \kappa x^2$ for the fractional extension $x = Q/Q_0$ ($\kappa = 4.5$ in the demonstration below). In the zero-thermal-noise high-extensibility limit ($b \gg 1$, where $\operatorname{tr}\mathbf{C} \approx b\,x^2$), the balance along the stretching axis between the flow and the FENE spring force divided by this drag is

$$
\frac{dx}{dt} = \mathrm{Wi}_{\mathrm{ext}}\,x - \frac{x}{2(1 - x^2)(1 + \kappa x^2)}
$$

The non-zero steady states satisfy $\mathrm{Wi} _ {\mathrm{ext}}(x) = \frac{1}{2(1 - x^2)(1 + \kappa x^2)}$. For $\kappa > 1$ this function is not monotonic, so that two stable states exist over a range of $\mathrm{Wi} _ {\mathrm{ext}}$ and a cycle of increasing and decreasing rate encloses a loop.''',
        "demo3_code": r'''heading("Demonstration 3: coil-stretch hysteresis with a conformation-dependent drag")
wi_ext_grid = np.linspace(0.14, 0.72, 32)
b_d3 = 120.0

hys_drag = entangled_tubes.fenep_planar_extension_hysteresis(
    wi_ext_grid, b_ext=b_d3, include_conformation_dependent_drag=True
)
hys_const = entangled_tubes.fenep_planar_extension_hysteresis(
    wi_ext_grid, b_ext=b_d3, include_conformation_dependent_drag=False
)

max_gap_drag = float(np.max(hys_drag["trC_down"] - hys_drag["trC_up"]))
max_gap_const = float(np.max(np.abs(hys_const["trC_down"] - hys_const["trC_up"])))
print(f"Conformation-dependent drag ON : loop area = {hys_drag['hysteresis_area']:7.3f}, max branch gap = {max_gap_drag:6.2f}")
print(f"Constant bead friction (OFF)   : loop area = {hys_const['hysteresis_area']:7.3f}, max branch gap = {max_gap_const:6.2f}")

assert hys_drag["hysteresis_area"] > 15.0
assert hys_const["hysteresis_area"] < 0.5
assert max_gap_drag > 0.65 * b_d3

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(hys_drag["wi"], hys_drag["trC_up"] / b_d3, "o-", color="#4d66b3", ms=4, lw=2.0, label=r"Up-sweep (coil $\to$ stretch)")
axes[0].plot(hys_drag["wi"], hys_drag["trC_down"] / b_d3, "s--", color="#b82531", ms=4, lw=2.0, label=r"Down-sweep (stretch $\to$ coil)")
axes[0].fill_between(
    hys_drag["wi"], hys_drag["trC_up"] / b_d3, hys_drag["trC_down"] / b_d3, color="#fbccb4", alpha=0.35, label="Range with two stable states"
)
axes[0].axvline(0.5, color="gray", ls=":", lw=1.2, label=r"Coil$\to$stretch $\mathrm{Wi}_c = 0.5$")
axes[0].set_xlabel(r"Extensional Weissenberg number $\mathrm{Wi}_{\mathrm{ext}} = \lambda_0\dot{\varepsilon}$")
axes[0].set_ylabel(r"Fractional square stretch $\operatorname{tr}\mathbf{C} / b$")
axes[0].set_title(r"Drag that grows with extension")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

axes[1].plot(hys_const["wi"], hys_const["trC_up"] / b_d3, "o-", color="#4d99bf", ms=4, lw=2.0, label="Up-sweep (constant drag)")
axes[1].plot(hys_const["wi"], hys_const["trC_down"] / b_d3, "k--", lw=1.5, label="Down-sweep (constant drag)")
axes[1].axvline(0.5, color="gray", ls=":", lw=1.2)
axes[1].set_xlabel(r"Extensional Weissenberg number $\mathrm{Wi}_{\mathrm{ext}} = \lambda_0\dot{\varepsilon}$")
axes[1].set_ylabel(r"Fractional square stretch $\operatorname{tr}\mathbf{C} / b$")
axes[1].set_title(r"Constant drag")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** With the conformation-dependent drag, a stretched molecule stays on the upper branch down to $\mathrm{Wi} _ {\mathrm{ext}} \approx 0.30$, well below the value $\mathrm{Wi} _ c = 0.5$ at which a coil stretches, because the drag on the stretched molecule is larger by the factor $1 + \kappa x^2$.

---

## 4. Uniaxial extension: the effect of the extensibility $b$

In Lecture 1 the stress of the Oldroyd-B model diverged in uniaxial extension ($\mathbf{L} = \operatorname{diag}(\dot{\varepsilon}, -\dot{\varepsilon}/2, -\dot{\varepsilon}/2)$) for every $\mathrm{Wi} _ {\mathrm{ext}} = \lambda\dot{\varepsilon} \geq 1/2$. The demonstration computes start-up at $\mathrm{Wi} _ {\mathrm{ext}} = 2.0$ for $b = 20$, 50 and 120, and shows that $b$ sets the plateau of the Trouton ratio, $\mathrm{Tr} _ {\infty} = \eta_E / \eta _ {p,0} \approx 2\,b$:

$$
\eta_E^+(\dot{\varepsilon}, t) = \frac{\tau_{xx}(t) - \tau_{yy}(t)}{\dot{\varepsilon}}, \qquad \lim_{\mathrm{Wi}_{\mathrm{ext}} \gg 1} \frac{\eta_E}{\eta_{p,0}} = 2\,b
$$''',
        "demo4_code": r'''heading("Demonstration 4: start-up of uniaxial extension for several values of b")
wi_uni = 2.0
t_uni = np.linspace(0.0, 3.2, 220)
L_uni_fn = lambda _t: np.diag([wi_uni, -0.5 * wi_uni, -0.5 * wi_uni])
b_values = [20.0, 50.0, 120.0]
colors_b = ["#4d66b3", "#e48066", "#b82531"]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
trouton_meas, trouton_asymp = [], []

for b_val, col in zip(b_values, colors_b):
    sol_u = entangled_tubes.solve_fenep_fenecr(L_uni_fn, t_uni, lam=1.0, eta_p=1.0, b_ext=b_val, variant="fenep")
    eta_e_t = (sol_u["tau_p"][:, 0, 0] - sol_u["tau_p"][:, 1, 1]) / wi_uni
    tr_max = float(np.max(sol_u["trace_C"]))
    tr_plat = float(eta_e_t[-1])
    # Exact high-Wi uniaxial balance: f * C_xx ~ 2 * Wi * C_xx -> f ~ 2*Wi, tr_C ~ b*(1 - (b-3)/(2*b*Wi))
    f_exact_uni = 2.0 * wi_uni
    c_xx_approx = b_val - (b_val - 3.0) / f_exact_uni
    tr_theory = float(f_exact_uni * c_xx_approx / wi_uni)
    trouton_meas.append(tr_plat)
    trouton_asymp.append(2.0 * b_val)
    print(f"b = {b_val:5.1f} | max(tr C) = {tr_max:6.2f} < b | Trouton eta_E/eta_p0 = {tr_plat:7.2f} (2*b ceiling = {2.0*b_val:6.1f})")
    assert tr_max < b_val
    assert abs(tr_plat - tr_theory) / tr_theory < 0.08

    axes[0].semilogy(t_uni, np.maximum(eta_e_t, 1e-2), lw=2.1, color=col, label=rf"$b = {b_val:.0f}$ ($\eta_E/\eta_{{p,0}} \to {tr_plat:.0f}$)")
    axes[1].plot(t_uni, sol_u["trace_C"] / b_val, lw=2.1, color=col, label=f"$b = {b_val:.0f}$")

assert trouton_meas[0] < trouton_meas[1] < trouton_meas[2]
axes[0].axhline(3.0, color="black", ls=":", lw=1.2, label="Newtonian Trouton limit $3$")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda$")
axes[0].set_ylabel(r"Transient extensional viscosity $\eta_E^+(t) / \eta_{p,0}$")
axes[0].set_title(r"Extensional viscosity at $\mathrm{Wi}_{\mathrm{ext}} = 2$")
axes[0].legend(fontsize=8)

axes[1].axhline(1.0, color="black", ls="--", lw=1.2, label=r"Finite extensibility bound $\operatorname{tr}\mathbf{C}/b = 1$")
axes[1].set_xlabel(r"Dimensionless time $t / \lambda$")
axes[1].set_ylabel(r"Normalized trace $\operatorname{tr}\mathbf{C}(t) / b$")
axes[1].set_title(r"Trace of $\mathbf{C}$ divided by $b$")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The function `entangled_tubes.solve_fenep_fenecr` keeps $\mathbf{C}$ positive definite and $\operatorname{tr}\mathbf{C} < b$ at high $\mathrm{Wi}$ because it evolves $\boldsymbol{\Psi} = \log\mathbf{C}$ with the decomposition of Lecture 2 (`tensors_kinematics.log_conformation_decompose`). Both relaxation terms, $\mathbf{R} _ {\mathrm{FENE\text{-}P}}(\mathbf{C}) = -(f\mathbf{C} - \mathbf{I})/\lambda$ and $\mathbf{R} _ {\mathrm{FENE\text{-}CR}}(\mathbf{C}) = -f(\mathbf{C} - \mathbf{I})/\lambda$, are isotropic functions of $\mathbf{C}$ and commute with it. Their contribution to the equation for $\boldsymbol{\Psi}$ is therefore $\mathbf{C}^{-1}\mathbf{R}(\mathbf{C})$, which in the principal axes $\mathbf{C} = \mathbf{R}\boldsymbol{\Lambda}\mathbf{R}^\top$ is a division of each diagonal entry by the eigenvalue.

### Check against the package

The cell below prints the source of `entangled_tubes.solve_fenep_fenecr`, repeats its midpoint step of the log-conformation equation in NumPy, and checks that the two agree to rounding error ($< 10^{-13}$) in a flow that combines shear and planar extension.''',
        "inside_code": r'''heading("Inside the algorithm: a log-conformation solver for FENE-P and FENE-CR")
print(show_source(entangled_tubes.solve_fenep_fenecr))


def numpy_fenep_log_rk2(L_mat: np.ndarray, t_grid: np.ndarray, lam: float, eta_p: float, b_ext: float) -> np.ndarray:
    """Standalone NumPy log-conformation RK2 integrator for 3-D FENE-P."""
    G0 = eta_p / lam
    I3 = np.eye(3)
    Psi = np.zeros((3, 3))
    tau_out = np.zeros((t_grid.size, 3, 3))

    def rhs(P: np.ndarray) -> np.ndarray:
        ev_p, V_p = np.linalg.eigh(0.5 * (P + P.T))
        C_m = (V_p * np.exp(ev_p)[None, :]) @ V_p.T
        dec = tensors_kinematics.log_conformation_decompose(C_m, L_mat)
        fp = (b_ext - 3.0) / (b_ext - float(np.trace(C_m)))
        rel_c = -(fp * C_m - I3) / lam
        R = dec["eigenvectors"]
        ev = dec["eigenvalues"]
        rel_psi = R @ ((1.0 / ev)[:, None] * (R.T @ rel_c @ R)) @ R.T
        res = dec["dPsi_dt_kinematic"] + 0.5 * (rel_psi + rel_psi.T)
        return 0.5 * (res + res.T)

    for k in range(t_grid.size - 1):
        dt = float(t_grid[k + 1] - t_grid[k])
        k1 = rhs(Psi)
        k2 = rhs(Psi + 0.5 * dt * k1)
        Psi = Psi + dt * k2
        ev_n, V_n = np.linalg.eigh(0.5 * (Psi + Psi.T))
        C_n = (V_n * np.exp(ev_n)[None, :]) @ V_n.T
        fp_n = (b_ext - 3.0) / (b_ext - float(np.trace(C_n)))
        tau_out[k + 1] = G0 * (fp_n * C_n - I3)
    return tau_out


L_mix = np.array([[0.8, 3.5, 0.0], [0.0, -0.8, 0.0], [0.0, 0.0, 0.0]])
t_in = np.linspace(0.0, 2.0, 101)
tau_hand = numpy_fenep_log_rk2(L_mix, t_in, lam=0.8, eta_p=1.6, b_ext=45.0)
tau_lib = entangled_tubes.solve_fenep_fenecr(lambda _t: L_mix, t_in, lam=0.8, eta_p=1.6, b_ext=45.0, variant="fenep")["tau_p"]

max_diff = float(np.max(np.abs(tau_hand - tau_lib)))
print(f"Max |NumPy - solve_fenep_fenecr| across all tensor components = {max_diff:.3e}")
assert np.allclose(tau_hand, tau_lib, rtol=1e-13, atol=1e-13)''',
        "check_code": r'''heading("Self-check for the exercises")
assert np.allclose(eta_fcr, eta_p_d1, rtol=2e-3, atol=2e-3)
assert np.allclose(eta_fp, eta_fp_exact, rtol=4e-3, atol=4e-3)
assert peak_fp > 1.07 * peak_bd
assert hys_drag["hysteresis_area"] > 15.0 and hys_const["hysteresis_area"] < 0.5
assert np.allclose(tau_hand, tau_lib, rtol=1e-13, atol=1e-13)
print("All checks passed.")''',
        "ex1_problem": r'''Derive the cubic equation $f^3 - f^2 = 2\,\mathrm{Wi}^2/b$ for $f = (b - 3)/(b - \operatorname{tr}\mathbf{C})$ in steady shear of the FENE-P model, compare `solve_fenep_fenecr` with its root for $b = 60$, and check the power laws at high Weissenberg number, $\eta_p \approx \eta _ {p,0}(b/2)^{1/3}\mathrm{Wi}^{-2/3}$ and $N_1 \approx 2\,G_0(b/2)^{2/3}\mathrm{Wi}^{2/3}$.''',
        "ex1_code": r'''heading("Exercise 1: the cubic equation of steady shear and the power laws at high Wi")
b_ex1 = 60.0
wi_dense = np.geomspace(0.2, 5.0e4, 80)
f_cubic = np.array(
    [float(np.max(np.roots([1.0, -1.0, 0.0, -2.0 * (w**2) / b_ex1]).real)) for w in wi_dense]
)
eta_cubic = 1.0 / f_cubic
n1_cubic = 2.0 * (wi_dense**2) / (f_cubic**2)

# Verify numerical ODE integration at representative Wi values:
wi_pts = np.array([0.5, 2.5, 10.0, 25.0])
eta_num, n1_num = [], []
for wv in wi_pts:
    tg = np.linspace(0.0, max(6.0, 14.0 / min(1.0, wv)), 360)
    sol = entangled_tubes.solve_fenep_fenecr(
        lambda _t, g=wv: np.array([[0.0, g, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        tg,
        lam=1.0,
        eta_p=1.0,
        b_ext=b_ex1,
        variant="fenep",
    )
    eta_num.append(float(sol["tau_p"][-1, 0, 1] / wv))
    n1_num.append(float(sol["tau_p"][-1, 0, 0] - sol["tau_p"][-1, 1, 1]))

f_pts = np.array([float(np.max(np.roots([1.0, -1.0, 0.0, -2.0 * (w**2) / b_ex1]).real)) for w in wi_pts])
assert np.allclose(eta_num, 1.0 / f_pts, rtol=5e-3)
assert np.allclose(n1_num, 2.0 * (wi_pts**2) / (f_pts**2), rtol=6e-3)

# Fit asymptotic log-log slopes on Wi in [5e3, 5e4]:
hi_mask = wi_dense >= 5.0e3
slope_eta = float(np.polyfit(np.log(wi_dense[hi_mask]), np.log(eta_cubic[hi_mask]), 1)[0])
slope_n1 = float(np.polyfit(np.log(wi_dense[hi_mask]), np.log(n1_cubic[hi_mask]), 1)[0])
print(f"Asymptotic log-log slope of eta_p(Wi): {slope_eta:+.4f} (exact theory = {-2/3:+.4f})")
print(f"Asymptotic log-log slope of N1(Wi)   : {slope_n1:+.4f} (exact theory = {+2/3:+.4f})")
assert abs(slope_eta - (-2.0 / 3.0)) < 0.015
assert abs(slope_n1 - (2.0 / 3.0)) < 0.015

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
axes[0].loglog(wi_dense, eta_cubic, "k-", lw=2.0, label=r"Exact cubic $\eta_p = \eta_{p,0}/f$")
axes[0].loglog(wi_pts, eta_num, "ro", ms=6, label=r"Log-$\mathbf{C}$ ODE steady state")
axes[0].loglog(wi_dense[hi_mask], ((b_ex1 / 2.0) ** (1.0 / 3.0)) * (wi_dense[hi_mask] ** (-2.0 / 3.0)), "b--", lw=1.5, label=r"$(b/2)^{1/3}\mathrm{Wi}^{-2/3}$")
axes[0].set_xlabel(r"$\mathrm{Wi}$")
axes[0].set_ylabel(r"$\eta_p / \eta_{p,0}$")
axes[0].set_title(r"Polymer viscosity")
axes[0].legend(fontsize=8)

axes[1].loglog(wi_dense, n1_cubic, "k-", lw=2.0, label=r"Exact cubic $N_1 = 2G_0\mathrm{Wi}^2/f^2$")
axes[1].loglog(wi_pts, n1_num, "ro", ms=6, label=r"Log-$\mathbf{C}$ ODE steady state")
axes[1].loglog(wi_dense[hi_mask], 2.0 * ((b_ex1 / 2.0) ** (2.0 / 3.0)) * (wi_dense[hi_mask] ** (2.0 / 3.0)), "b--", lw=1.5, label=r"$2(b/2)^{2/3}\mathrm{Wi}^{2/3}$")
axes[1].set_xlabel(r"$\mathrm{Wi}$")
axes[1].set_ylabel(r"$N_1 / G_0$")
axes[1].set_title(r"First normal stress difference")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** In steady shear the FENE-P model gives $C _ {yy} = C _ {zz} = 1/f$, $C _ {xy} = \mathrm{Wi}/f^2$ and $C _ {xx} = (1 + 2\,\mathrm{Wi}^2/f^2)/f$, so that $\operatorname{tr}\mathbf{C} = \frac{3}{f} + \frac{2\,\mathrm{Wi}^2}{f^3}$. The definition of $f$ gives $\operatorname{tr}\mathbf{C} = b - \frac{b-3}{f}$. Equating the two and multiplying by $f^3/b$ leaves $f^3 - f^2 = \frac{2\,\mathrm{Wi}^2}{b}$. At high Weissenberg number $f \approx (2\,\mathrm{Wi}^2/b)^{1/3}$; the fitted slopes are $-0.666$ for the viscosity and $+0.669$ for $N_1$, against $-2/3$ and $+2/3$.''',
        "ex2_problem": r'''Reproduce two errors of implementation of the FENE-P model and correct them. (1) The function $f(\mathbf{C}) = (1 - \operatorname{tr}\mathbf{C}/b)^{-1}$ is used with the stress $\boldsymbol{\tau} _ p = G_0(f\mathbf{C} - \mathbf{I})$ and the initial state $\mathbf{C} = \mathbf{I}$, without flow ($b = 30$, $G_0 = 100\text{ Pa}$): compute the stress at rest, which should be zero, and follow $\operatorname{tr}\mathbf{C}(t)$. (2) The dependence of the drag on the conformation is left out of `fenep_planar_extension_hysteresis`: compare the area of the hysteresis loop with and without it.''',
        "ex2_code": r'''heading("Exercise 2: stress at rest with the wrong FENE-P function, and hysteresis without variable drag")
b_bug, G0_bug, lam_bug = 30.0, 100.0, 1.0
t_rest = np.linspace(0.0, 4.0, 161)
I3 = np.eye(3)

# Unnormalized FENE-P form without flow (L = 0):
C_bug = I3.copy()
tr_bug_hist, p_stress_bug = [], []
dt_r = float(t_rest[1] - t_rest[0])
for _ in t_rest:
    f_bad = 1.0 / (1.0 - float(np.trace(C_bug)) / b_bug)
    tau_bad = G0_bug * (f_bad * C_bug - I3)
    tr_bug_hist.append(float(np.trace(C_bug)))
    p_stress_bug.append(float(np.trace(tau_bad) / 3.0))
    C_bug = C_bug - dt_r * (f_bad * C_bug - I3) / lam_bug

# Normalized form (Bird) in solve_fenep_fenecr without flow (L = 0):
sol_rest_ok = entangled_tubes.solve_fenep_fenecr(
    lambda _t: np.zeros((3, 3)), t_rest, lam=lam_bug, eta_p=G0_bug * lam_bug, b_ext=b_bug, variant="fenep"
)
p_stress_ok = np.trace(sol_rest_ok["tau_p"], axis1=1, axis2=2) / 3.0

expected_spurious_p0 = 3.0 * G0_bug / (b_bug - 3.0)
print(f"Stress at rest with f(I) != 1       : {p_stress_bug[0]:.4f} Pa (exact 3*G0/(b-3) = {expected_spurious_p0:.4f} Pa)")
print(f"Trace with f(I) != 1                : tr(C) changed from 3.0000 to {tr_bug_hist[-1]:.4f} (3*b/(b+3) = {3*b_bug/(b_bug+3):.4f})")
print(f"With f(I) = 1, max |stress at rest| : {np.max(np.abs(sol_rest_ok['tau_p'])):.3e} Pa")

assert np.isclose(p_stress_bug[0], expected_spurious_p0, rtol=1e-12)
assert abs(tr_bug_hist[-1] - 3.0) > 0.24
assert np.max(np.abs(sol_rest_ok["tau_p"])) < 1e-14
assert np.allclose(sol_rest_ok["trace_C"], 3.0, atol=1e-14)

# Part (b): Drag omission destroying coil-stretch hysteresis:
wi_g = np.linspace(0.15, 0.70, 28)
h_bad = entangled_tubes.fenep_planar_extension_hysteresis(wi_g, b_ext=120.0, include_conformation_dependent_drag=False)
h_good = entangled_tubes.fenep_planar_extension_hysteresis(wi_g, b_ext=120.0, include_conformation_dependent_drag=True)
print(f"Hysteresis area with constant drag  : {h_bad['hysteresis_area']:.4f} against, with conformation-dependent drag, {h_good['hysteresis_area']:.4f}")
assert h_bad["hysteresis_area"] == 0.0 and h_good["hysteresis_area"] > 15.0

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
axes[0].plot(t_rest, tr_bug_hist, "r--", lw=2.0, label=r"$f = (1-\operatorname{tr}\mathbf{C}/b)^{-1}$")
axes[0].plot(t_rest, sol_rest_ok["trace_C"], "b-", lw=2.0, label=r"$f = (b-3)/(b-\operatorname{tr}\mathbf{C})$")
axes[0].set_xlabel(r"Quiescent time $t / \lambda$")
axes[0].set_ylabel(r"Quiescent trace $\operatorname{tr}\mathbf{C}(t)$")
axes[0].set_title(r"Trace of $\mathbf{C}$ at rest")
axes[0].legend(fontsize=8)

axes[1].bar(["Constant drag", "Conformation-\ndependent drag"], [h_bad["hysteresis_area"], h_good["hysteresis_area"]], color=["#b8c4cf", "#b82531"])
axes[1].set_ylabel("Coil–stretch loop area")
axes[1].set_title(r"Area of the hysteresis loop")
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The function $(1 - \operatorname{tr}\mathbf{C}/b)^{-1}$ belongs to the convention in which the equilibrium conformation is $\frac{b}{b+3}\mathbf{I}$. Used with $\mathbf{C} _ {\mathrm{eq}} = \mathbf{I}$ it gives an isotropic stress of $\frac{3G_0}{b-3} = 11.1$ Pa at rest, and the trace relaxes from 3 to 2.73, the value $3b/(b+3)$ of the other convention. With $f = (b-3)/(b - \operatorname{tr}\mathbf{C})$ the stress at rest is zero. A constitutive function should be tested for zero stress at equilibrium before it is used in a flow. In the second case the hysteresis loop has an area of 16.7 with the conformation-dependent drag and 0 without it: with a constant drag the stretch is a single-valued function of the extension rate.''',
        "ex3_problem": r'''Write `solve_scurve_all_branches(b_ext=120.0, kappa_drag=4.5)` in NumPy to compute all steady states of the model with conformation-dependent drag as the curve $\bigl(\mathrm{Wi} _ {\mathrm{ext}}(x),\, b\,x^2\bigr)$, with the fractional extension $x$ between 0 and 1. Find the turning points, where $d\mathrm{Wi} _ {\mathrm{ext}}/dx = 0$, determine which states are stable, and plot the unstable branch together with the result of `fenep_planar_extension_hysteresis`.''',
        "ex3_code": r'''heading("Exercise 3: all steady states of the coil-stretch curve")


def solve_scurve_all_branches(b_ext: float = 120.0, kappa_drag: float = 4.5) -> dict:
    """Parametric steady locus Wi(x) = 1 / [2*(1 - x^2)*(1 + kappa*x^2)] and exact fold turning point."""
    x = np.linspace(0.01, 0.992, 600)
    wi_locus = 0.5 / ((1.0 - x**2) * (1.0 + kappa_drag * (x**2)))
    trC_locus = b_ext * (x**2)
    # Derivative d/dx[(1 - x^2)*(1 + k*x^2)] = 2*x*(k - 1 - 2*k*x^2) == 0 -> x_fold^2 = (k - 1)/(2*k):
    x_fold = math.sqrt((kappa_drag - 1.0) / (2.0 * kappa_drag)) if kappa_drag > 1.0 else 0.0
    wi_fold_min = 0.5 / ((1.0 - x_fold**2) * (1.0 + kappa_drag * (x_fold**2)))
    # Jacobian d(dx/dt)/dx at fixed point = 2*Wi - d/dx[x / ((1-x^2)(1+k*x^2))] has sign opposite to dWi/dx:
    dwi_dx = np.gradient(wi_locus, x)
    is_stable = dwi_dx > 0.0
    return {
        "x": x,
        "wi_locus": wi_locus,
        "trC_locus": trC_locus,
        "is_stable": is_stable,
        "x_fold": x_fold,
        "wi_fold_min": wi_fold_min,
        "wi_coil_crit": 0.5,
    }


sc = solve_scurve_all_branches(b_ext=120.0, kappa_drag=4.5)
wi_ref = np.linspace(0.18, 0.65, 36)
hys_ref = entangled_tubes.fenep_planar_extension_hysteresis(wi_ref, b_ext=120.0, include_conformation_dependent_drag=True)

# Exact analytical lower fold Wi_min = 2 * kappa / (1 + kappa)^2:
wi_min_exact = 2.0 * 4.5 / ((1.0 + 4.5) ** 2)
print(f"Analytical lower stretch->coil fold Wi_min = {sc['wi_fold_min']:.5f} (exact 2k/(1+k)^2 = {wi_min_exact:.5f})")
print(f"Upper coil->stretch threshold Wi_crit      = {sc['wi_coil_crit']:.5f}")

# Verify upper stretched branch of fenep_planar_extension_hysteresis tracks stable upper manifold:
upper_mask = (sc["x"] > sc["x_fold"]) & (sc["wi_locus"] >= 0.32) & (sc["wi_locus"] <= 0.65)
tr_interp = np.interp(wi_ref[wi_ref >= 0.34], sc["wi_locus"][upper_mask], sc["trC_locus"][upper_mask])
assert np.isclose(sc["wi_fold_min"], wi_min_exact, rtol=1e-12)
assert np.allclose(hys_ref["trC_down"][wi_ref >= 0.34], tr_interp, rtol=0.04)

fig, ax = plt.subplots(figsize=(7.2, 4.2))
st = sc["is_stable"]
wi_coil = np.linspace(0.15, sc["wi_coil_crit"], 120)
ax.plot(wi_coil, np.zeros_like(wi_coil), "b-", lw=2.2, label="Analytical stable coil branch ($x = 0$)")
ax.plot(sc["wi_locus"][~st], sc["trC_locus"][~st], "k:", lw=2.2, label="Analytical unstable saddle branch")
ax.plot(sc["wi_locus"][st & (sc["x"] > sc["x_fold"])], sc["trC_locus"][st & (sc["x"] > sc["x_fold"])], "r-", lw=2.2, label="Analytical stable stretched branch")
ax.plot(hys_ref["wi"], hys_ref["trC_up"], "bo", ms=4, alpha=0.7, label="Continuation up-sweep")
ax.plot(hys_ref["wi"], hys_ref["trC_down"], "rs", ms=4, alpha=0.7, label="Continuation down-sweep")
ax.scatter([sc["wi_fold_min"]], [120.0 * (sc["x_fold"] ** 2)], color="gold", edgecolor="black", s=70, zorder=5, label=rf"Saddle-node fold $\mathrm{{Wi}}_{{\min}}={wi_min_exact:.3f}$")
ax.set_xlim(0.15, 0.70)
ax.set_xlabel(r"Extensional Weissenberg number $\mathrm{Wi}_{\mathrm{ext}}$")
ax.set_ylabel(r"Conformation trace $\operatorname{tr}\mathbf{C}$")
ax.set_title(r"Steady states in planar extension")
ax.legend(fontsize=8)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** With the fractional extension as the parameter, the steady states are given by one explicit function, $\mathrm{Wi} _ {\mathrm{ext}}(x) = \bigl[2(1 - x^2)(1 + \kappa x^2)\bigr]^{-1}$, and no root finding is needed. The coiled branch ends at $\mathrm{Wi} _ {\mathrm{ext}} = 1/2$, and the stretched branch ends at the minimum of this function, $\mathrm{Wi} _ {\min} = \frac{2\kappa}{(1 + \kappa)^2} = 0.2975$ for $\kappa = 4.5$. The states between the two turning points, where $\mathrm{Wi} _ {\mathrm{ext}}$ decreases with $x$, are unstable. Between 0.2975 and 0.5 a coiled state and a stretched state are both stable, and the one that is reached depends on the history of the flow.''',
    },
    {
        "num": r'''07''',
        "slug": r'''07_tube_models_rolie_poly_pom_pom''',
        "title": r'''7. Tube models: Rolie-Poly and Pom-Pom''',
        "hook": r'''Two polyethylene melts with similar zero-shear viscosities can behave very differently in processing. A linear polymer thins in extension, while a polymer with long-chain branches, such as low-density polyethylene, hardens in extension and still thins in shear. Dumbbell models cannot describe the difference, which comes from entanglements and from branch points.

In tube models each molecule is confined by its neighbours to a tube. The original theory of Doi and Edwards predicts a shear stress that decreases with shear rate between the inverse reptation time and the inverse Rouse time, a decrease that experiments on linear melts do not generally show. The Rolie-Poly model of Likhtman and Graham (2003) adds chain stretch and convective constraint release, which removes the decrease. The Pom-Pom model of McLeish and Larson (1998) describes a molecule with $q$ arms at each end of a backbone, whose stretch cannot exceed $q$. This lecture integrates both models in the log-conformation form. The parameter sets `PS_MELT_RP` and `LDPE_IUPAC_A` are assumed values and are not fitted to measurements.''',
        "objectives": [
            r'''Distinguish the Weissenberg number of reptation, $\mathrm{Wi} _ d = \dot{\gamma}\tau_d$, from that of chain stretch, $\mathrm{Wi} _ R = \dot{\gamma}\tau_R$ ($\tau_d / \tau_R \approx 3Z$), with `entangled_tubes.solve_rolie_poly`.''',
            r'''Show how convective constraint release ($\beta _ {\mathrm{CCR}} > 0$) removes the decrease of the steady shear stress between $\tau_d^{-1}$ and $\tau_R^{-1}$.''',
            r'''Compute strain hardening in uniaxial extension and thinning in shear with the Pom-Pom model (`entangled_tubes.solve_pom_pom_melt`), in which the stretch is limited by $\bar{\lambda} \leq q$.''',
            r'''Find the effect of the number of arms $q$ on the extensional and the shear viscosity.''',
        ],
        "sec1_md": r'''## 1. Reptation and chain stretch in the Rolie-Poly model

In an entangled melt each chain is confined to a tube of $Z$ segments formed by its neighbours (for the assumed parameter set `BENCHMARK_FLUIDS_DB["PS_MELT_RP"]`, $Z = 34$). The orientation of the tube relaxes slowly, by reptation of the chain along the tube, in the time $\tau_d \propto Z^3$ (pure Doi–Edwards reptation gives $\tau_d/\tau_R = 3Z$, lowered by contour-length fluctuations in real melts). The stretch of the chain, $\lambda = \sqrt{\operatorname{tr}\mathbf{C}/3}$, relaxes much faster, in the Rouse time $\tau_R \propto Z^2$; in the assumed preset here, $\tau_d / \tau_R \approx 34.3$. Likhtman and Graham (2003) reduced the full tube theory to one equation for the conformation tensor, the Rolie-Poly equation:

$$
\stackrel{\nabla}{\mathbf{C}} = -\frac{1}{\tau_d}(\mathbf{C} - \mathbf{I}) - \frac{2(1 - \lambda^{-1})}{\tau_R}\left[\mathbf{C} + \beta_{\mathrm{CCR}}\,\lambda^{2\delta}(\mathbf{C} - \mathbf{I})\right], \qquad \lambda = \sqrt{\frac{\operatorname{tr}\mathbf{C}}{3}}, \qquad \boldsymbol{\tau}_p = G_0(\mathbf{C} - \mathbf{I})
$$

The two times define three regimes of shear rate, in terms of $\mathrm{Wi} _ d = \dot{\gamma}\tau_d$ and $\mathrm{Wi} _ R = \dot{\gamma}\tau_R$:
1. $\mathrm{Wi} _ d < 1$: the orientation is weak, $\lambda \approx 1$, and the viscosity is $\eta_0 = G_0\tau_d$.
2. $\mathrm{Wi} _ d > 1$ and $\mathrm{Wi} _ R < 1$: the tubes orient in the flow while the chains remain almost unstretched.
3. $\mathrm{Wi} _ R > 1$: the flow stretches the chains faster than they retract, $\lambda > 1$, and the shear and normal stresses overshoot strongly in start-up.''',
        "demo1_code": r'''heading("Demonstration 1: start-up of shear of the Rolie-Poly model (PS_MELT_RP)")
ps_db = constants_benchmarks.BENCHMARK_FLUIDS_DB["PS_MELT_RP"]
G0_ps = ps_db["G0_Pa"]
tau_d_ps = ps_db["tau_d_s"]
tau_R_ps = ps_db["tau_R_s"]

# Three canonical shear rates spanning Wi_d < 1, Wi_d > 1 > Wi_R, and Wi_R > 1:
regimes = [
    ("Reptation (Wi_d=0.5, Wi_R=0.015)", r"Reptation ($\mathrm{Wi}_d=0.5$, $\mathrm{Wi}_R=0.015$)", 0.5 / tau_d_ps, "#4d66b3"),
    ("Orientation/CCR (Wi_d=12, Wi_R=0.35)", r"Orientation/CCR ($\mathrm{Wi}_d=12$, $\mathrm{Wi}_R=0.35$)", 12.0 / tau_d_ps, "#e48066"),
    ("Rouse stretch (Wi_d=72, Wi_R=2.10)", r"Rouse stretch ($\mathrm{Wi}_d=72$, $\mathrm{Wi}_R=2.10$)", 2.1 / tau_R_ps, "#b82531"),
]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
peak_stretches = []

for label_txt, label_plot, gdot_val, col in regimes:
    t_span = np.linspace(0.0, min(28.0, max(2.5, 10.0 / gdot_val)), 75)
    L_fn = lambda _t, g=gdot_val: np.array([[0.0, g, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rp = entangled_tubes.solve_rolie_poly(
        L_fn, t_span, G0=G0_ps, tau_d=tau_d_ps, tau_R=tau_R_ps, beta_ccr=ps_db["beta_ccr"], delta_ccr=ps_db["delta_ccr"]
    )
    eta_plus = rp["tau_xy"] / gdot_val
    lam_max = float(np.max(rp["stretch_lambda"]))
    peak_stretches.append(lam_max)
    strain_axis = gdot_val * t_span
    print(f"{label_txt:38s} | peak stretch = {lam_max:5.3f} | steady eta = {eta_plus[-1]:9.1f} Pa*s")

    axes[0].loglog(t_span[1:], eta_plus[1:], lw=2.0, color=col, label=label_plot)
    axes[1].plot(strain_axis, rp["stretch_lambda"], lw=2.0, color=col, label=label_plot)

# Linear viscoelastic Maxwell envelope G0 * tau_d * (1 - exp(-t / tau_d)):
t_env = np.geomspace(1e-2, 28.0, 120)
axes[0].loglog(t_env, G0_ps * tau_d_ps * (1.0 - np.exp(-t_env / tau_d_ps)), "k--", lw=1.4, label=r"Linear viscoelastic $G_0\tau_d(1-e^{-t/\tau_d})$")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Transient viscosity $\eta^+(t) = \tau_{xy}/\dot{\gamma}$ [Pa$\cdot$s]")
axes[0].set_title(r"Transient viscosity")
axes[0].legend(fontsize=7.5)

axes[1].set_xlim(0.0, 16.0)
axes[1].set_xlabel(r"Shear strain $\gamma = \dot{\gamma} t$")
axes[1].set_ylabel(r"Tube stretch ratio $\lambda = \sqrt{\operatorname{tr}\mathbf{C}/3}$")
axes[1].set_title(r"Chain stretch")
axes[1].legend(fontsize=7.5)
label_panels(fig)
plt.show()

assert peak_stretches[0] < 1.02
assert peak_stretches[2] > 1.35 * peak_stretches[1]''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** The three start-up curves follow the linear viscoelastic curve $\eta _ {\mathrm{LVE}}^+(t) = G_0\tau_d(1 - e^{-t/\tau_d})$ at short times and fall below it once the strain exceeds $\gamma \approx 2$. A chain stretch $\lambda > 1.1$ appears only when $\mathrm{Wi} _ R = \dot{\gamma}\tau_R \gtrsim 1$.

---

## 2. Convective constraint release and the steady flow curve

Without convective constraint release ($\beta _ {\mathrm{CCR}} = 0$) the tubes orient so strongly at rates between $\tau_d^{-1}$ and $\tau_R^{-1}$ that $C _ {xy}$ decreases with shear rate faster than $\dot{\gamma}^{-1}$, and the steady shear stress decreases, $d\tau _ {xy}/d\dot{\gamma} < 0$. Marrucci (1996) pointed out that when the neighbouring chains retract, at the rate $2(1 - \lambda^{-1})/\tau_R$, they remove some of the constraints that form the tube, which relaxes its orientation. In the Rolie-Poly equation this contribution is proportional to $\beta _ {\mathrm{CCR}}$, and it makes the flow curve monotonic.''',
        "demo2_code": r'''heading("Demonstration 2: steady flow curve with and without convective constraint release")
rates_rp = np.geomspace(0.03, 7.0, 6)
curves_rp = {}

for beta_val in [0.0, 0.5, 1.0]:
    txy_list = []
    for g in rates_rp:
        t_g = np.linspace(0.0, min(30.0, max(3.5, 10.5 / g)), 48)
        L_g = lambda _t, gv=g: np.array([[0.0, gv, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        out = entangled_tubes.solve_rolie_poly(
            L_g, t_g, G0=G0_ps, tau_d=tau_d_ps, tau_R=tau_R_ps, beta_ccr=beta_val, delta_ccr=-0.5
        )
        txy_list.append(float(out["tau_xy"][-1]))
    curves_rp[beta_val] = np.array(txy_list)
    min_increment = float(np.min(np.diff(curves_rp[beta_val])))
    print(f"beta_CCR = {beta_val:3.1f} | min(delta tau_xy) across rate sweep = {min_increment:+10.1f} Pa | monotonic? {min_increment > 0.0}")

assert np.min(np.diff(curves_rp[0.0])) < -5.0e3
assert np.min(np.diff(curves_rp[0.5])) > 0.0
assert np.min(np.diff(curves_rp[1.0])) > 0.0

fig, ax = plt.subplots(figsize=(7.4, 4.1))
ax.loglog(rates_rp * tau_d_ps, curves_rp[0.0] / 1e3, "s--", color="#b82531", lw=2.0, label=r"$\beta_{\mathrm{CCR}} = 0.0$ (stress decreases)")
ax.loglog(rates_rp * tau_d_ps, curves_rp[0.5] / 1e3, "o-", color="#4d66b3", lw=2.2, label=r"$\beta_{\mathrm{CCR}} = 0.5$ (monotonic)")
ax.loglog(rates_rp * tau_d_ps, curves_rp[1.0] / 1e3, "^-", color="#4d99bf", lw=2.0, label=r"$\beta_{\mathrm{CCR}} = 1.0$ (strong CCR)")
ax.axvspan(1.0, tau_d_ps / tau_R_ps, color="#fbe5d8", alpha=0.45, label=r"Window $1 < \mathrm{Wi}_d < \tau_d/\tau_R$")
ax.set_xlabel(r"Reptation Weissenberg number $\mathrm{Wi}_d = \dot{\gamma}\tau_d$")
ax.set_ylabel(r"Steady shear stress $\tau_{xy}$ [kPa]")
ax.set_title(r"Steady shear stress")
ax.legend(fontsize=8)
log_ticks(ax, "y", [60, 100, 200])
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** For $1 < \mathrm{Wi} _ d < \tau_d/\tau_R \approx 34.3$ and $\beta _ {\mathrm{CCR}} = 0$ the steady shear stress decreases with shear rate, by more than 10 kPa. With the value $\beta _ {\mathrm{CCR}} = 0.5$ of `PS_MELT_RP` the flow curve increases at all rates.

---

## 3. Branched molecules: the Pom-Pom model

A Pom-Pom molecule consists of a backbone between two branch points, each of which carries $q$ arms (assumed parameter set `LDPE_IUPAC_A`: $q = 5, \tau_b = 4.0\text{ s}, \tau_s = 0.60\text{ s}$). McLeish and Larson (1998) described it with two variables: the orientation tensor of the backbone tube, $\mathbf{S} = \mathbf{A}/\operatorname{tr}\mathbf{A}$, which relaxes in the time $\tau_b$, and the stretch of the backbone, $\bar{\lambda}(t)$, which relaxes in the time $\tau_s$. The stretch has an upper limit. When the tension in the backbone equals the combined tension of the $q$ arms, the arms are drawn into the tube of the backbone, and the stretch cannot exceed $q$:

$$
\stackrel{\nabla}{\mathbf{A}} = -\frac{1}{\tau_b}(\mathbf{A} - \mathbf{I}), \qquad \mathbf{S} = \frac{\mathbf{A}}{\operatorname{tr}\mathbf{A}}, \qquad \frac{d\bar{\lambda}}{dt} = \bar{\lambda}(\mathbf{L}:\mathbf{S}) - \frac{\bar{\lambda} - 1}{\tau_s} \;\;(\bar{\lambda} \leq q), \qquad \boldsymbol{\tau}_p = 3\,G_0\,\bar{\lambda}^2\!\left(\mathbf{S} - \frac{1}{3}\mathbf{I}\right)
$$''',
        "demo3_code": r'''heading("Demonstration 3: the Pom-Pom model in extension and in shear (LDPE_IUPAC_A)")
ldpe = constants_benchmarks.BENCHMARK_FLUIDS_DB["LDPE_IUPAC_A"]
G0_pp, tb_pp, ts_pp, q_pp = ldpe["G0_Pa"], ldpe["tau_b_s"], ldpe["tau_s_s"], ldpe["q_arms"]
eta0_pp = G0_pp * tb_pp

t_pp = np.linspace(0.0, 8.0, 120)
rate_test = 2.0  # Wi_b = 8.0, Wi_s = 1.2 > 1
L_uni_pp = lambda _t: np.diag([rate_test, -0.5 * rate_test, -0.5 * rate_test])
L_shr_pp = lambda _t: np.array([[0.0, rate_test, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

sol_uni = entangled_tubes.solve_pom_pom_melt(L_uni_pp, t_pp, G0=G0_pp, tau_b=tb_pp, tau_s=ts_pp, q_arms=q_pp)
sol_shr = entangled_tubes.solve_pom_pom_melt(L_shr_pp, t_pp, G0=G0_pp, tau_b=tb_pp, tau_s=ts_pp, q_arms=q_pp)

eta_E_t = (sol_uni["tau_p"][:, 0, 0] - sol_uni["tau_p"][:, 1, 1]) / rate_test
eta_S_t = sol_shr["tau_xy"] / rate_test
hardening_factor = float(eta_E_t[-1] / (3.0 * eta0_pp))
thinning_ratio = float(eta_S_t[-1] / eta0_pp)

print(f"Zero-shear viscosity eta_0 = G0*tau_b : {eta0_pp:8.1f} Pa*s (3*eta_0 Trouton = {3*eta0_pp:9.1f} Pa*s)")
print(f"Uniaxial extensional eta_E^+ plateau  : {eta_E_t[-1]:8.1f} Pa*s (hardening factor = {hardening_factor:.2f}x over 3*eta_0; lambda = {sol_uni['lambda_stretch'][-1]:.2f} <= q={q_pp})")
print(f"Simple-shear steady viscosity eta     : {eta_S_t[-1]:8.1f} Pa*s (thinning ratio   = {thinning_ratio:.3f}x of eta_0; lambda = {sol_shr['lambda_stretch'][-1]:.2f})")

assert np.isclose(sol_uni["lambda_stretch"][-1], float(q_pp), rtol=1e-3)
assert hardening_factor > 2.5
assert thinning_ratio < 0.40

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].loglog(t_pp[1:], eta_E_t[1:], color="#b82531", lw=2.2, label=r"Pom-Pom uniaxial $\eta_E^+(t)$")
axes[0].loglog(t_pp[1:], 3.0 * eta0_pp * (1.0 - np.exp(-t_pp[1:] / tb_pp)), "k--", lw=1.4, label=r"Linear $3\eta_0(1-e^{-t/\tau_b})$")
axes[0].loglog(t_pp[1:], eta_S_t[1:], color="#4d66b3", lw=2.2, label=r"Pom-Pom shear $\eta^+(t)$")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Transient viscosity [Pa$\cdot$s]")
axes[0].set_title(r"Transient viscosities")
axes[0].legend(fontsize=8)

axes[1].plot(t_pp, sol_uni["lambda_stretch"], color="#b82531", lw=2.2, label=r"Uniaxial backbone stretch $\bar{\lambda}(t)$")
axes[1].plot(t_pp, sol_shr["lambda_stretch"], color="#4d66b3", lw=2.2, label=r"Simple-shear backbone stretch $\bar{\lambda}(t)$")
axes[1].axhline(q_pp, color="black", ls=":", lw=1.4, label=f"Limit $q = {q_pp}$")
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Backbone stretch $\bar{\lambda}$")
axes[1].set_title(r"Backbone stretch")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** At the same rate $2.0\text{ s}^{-1}$ the Pom-Pom model hardens by a factor of more than 2.5 in extension and thins to about 0.042 of the zero-shear viscosity in shear. In uniaxial extension the orientation aligns with the direction of stretching, $\mathbf{L}:\mathbf{S} = \dot{\varepsilon}(S _ {xx} - S _ {yy}) \to \dot{\varepsilon}$, and the stretch reaches its limit $q = 5$, so that $\bar{\lambda}^2 = 25$. In simple shear the rotation of the flow turns $\mathbf{S}$ away from the axis of extension at $45^\circ$; the stretching term $\mathbf{L}:\mathbf{S} = \dot{\gamma} S _ {xy}$ stays small, and $S _ {xy}$ decreases as $\mathrm{Wi} _ b^{-1}$.

---

## 4. The effect of the number of arms $q$

The demonstration varies the number of arms, $q = 1$, 3, 5 and 8, and compares the hardening in extension, $\eta _ {E,\infty}/(3\eta_0)$, with the shear viscosity $\eta(\dot{\gamma})/\eta_0$ over a range of rates.''',
        "demo4_code": r'''heading("Demonstration 4: the effect of the number of arms q")
q_list = [1, 3, 5, 8]
edot_sweep = np.geomspace(0.20, 4.5, 4)
t_d4 = np.linspace(0.0, 8.0, 44)

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
max_trouton_by_q = []

for q_v in q_list:
    eta_e_curve, eta_s_curve = [], []
    for r_val in edot_sweep:
        su = entangled_tubes.solve_pom_pom_melt(
            lambda _t, rv=r_val: np.diag([rv, -0.5 * rv, -0.5 * rv]),
            t_d4, G0=G0_pp, tau_b=tb_pp, tau_s=ts_pp, q_arms=q_v
        )
        ss = entangled_tubes.solve_pom_pom_melt(
            lambda _t, rv=r_val: np.array([[0.0, rv, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            t_d4, G0=G0_pp, tau_b=tb_pp, tau_s=ts_pp, q_arms=q_v
        )
        eta_e_curve.append(float((su["tau_p"][-1, 0, 0] - su["tau_p"][-1, 1, 1]) / (r_val * 3.0 * eta0_pp)))
        eta_s_curve.append(float(ss["tau_xy"][-1] / (r_val * eta0_pp)))
    max_trouton_by_q.append(max(eta_e_curve))
    print(f"q = {q_v} arms | peak normalized extensional hardening eta_E/(3*eta_0) = {max(eta_e_curve):6.2f} | shear eta/eta_0 at 4.5 s^-1 = {eta_s_curve[-1]:.3f}")
    axes[0].semilogx(edot_sweep * ts_pp, eta_e_curve, "o-", lw=2.0, label=f"$q = {q_v}$ arms")
    axes[1].loglog(edot_sweep * tb_pp, eta_s_curve, "s-", lw=2.0, label=f"$q = {q_v}$ arms")

assert max_trouton_by_q[0] < max_trouton_by_q[1] < max_trouton_by_q[2] < max_trouton_by_q[3]
assert max_trouton_by_q[0] < 1.25 and max_trouton_by_q[-1] > 6.5  # q = 1 stays near 3*eta_0 while q = 8 hardens > 6.5x

axes[0].axvline(1.0, color="gray", ls=":", lw=1.2, label=r"Stretch threshold $\mathrm{Wi}_s = 1$")
axes[0].set_xlabel(r"Stretch Weissenberg number $\mathrm{Wi}_s = \dot{\varepsilon}\tau_s$")
axes[0].set_ylabel(r"Strain-hardening index $\eta_E / (3\eta_0)$")
axes[0].set_title(r"Extensional viscosity against the number of arms")
axes[0].legend(fontsize=8)

axes[1].set_xlabel(r"Backbone Weissenberg number $\mathrm{Wi}_b = \dot{\gamma}\tau_b$")
axes[1].set_ylabel(r"Normalized shear viscosity $\eta(\dot{\gamma}) / \eta_0$")
axes[1].set_title(r"Shear viscosity")
axes[1].legend(fontsize=8)
log_ticks(axes[0], "x", [0.15, 0.3, 0.6, 1, 3])
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The function `entangled_tubes.solve_pom_pom_melt` keeps the orientation tensor positive definite ($\mathbf{S} = \mathbf{A}/\operatorname{tr}\mathbf{A}$, $\operatorname{tr}\mathbf{S} = 1$) and the stretch within its limits ($1 \leq \bar{\lambda} \leq q$) as follows:
1. The auxiliary tensor $\mathbf{A}$ obeys an equation of the Oldroyd-B form, which is integrated for $\boldsymbol{\Psi} _ A = \log\mathbf{A}$. The trace of $\mathbf{A}$ and the eigenvalues of $\mathbf{S}$ are then positive at any $\mathrm{Wi} _ b$.
2. The stretch is advanced with a midpoint scheme, with $\mathbf{L}:\mathbf{S}$ evaluated at the midpoint, and is limited to the interval $[1, q]$ after the predictor and after the corrector.

### Check against the package

The cell below prints the source of `solve_pom_pom_melt` and compares it with an implementation written in NumPy; the two agree to rounding error ($< 10^{-12}$), with $\operatorname{tr}\mathbf{S}(t) = 1$ and $1 \leq \bar{\lambda}(t) \leq q$ at every step.''',
        "inside_code": r'''heading("Inside the algorithm: orientation and stretch in the Pom-Pom solver")
print(show_source(entangled_tubes.solve_pom_pom_melt))


def standalone_pom_pom(L_mat: np.ndarray, t_grid: np.ndarray, G0: float, tau_b: float, tau_s: float, q: int) -> dict:
    """NumPy re-implementation of McLeish-Larson differential Pom-Pom in log(A) + capped lambda."""
    I3 = np.eye(3)
    Psi_A = np.zeros((3, 3))
    lam_v = 1.0
    tau_out = np.zeros((t_grid.size, 3, 3))
    trS_err = 0.0

    def rhs_A(P: np.ndarray) -> np.ndarray:
        A_m = tensors_kinematics.exp_conformation(P)
        dec = tensors_kinematics.log_conformation_decompose(A_m, L_mat)
        rel = -(A_m - I3) / tau_b
        R, ev = dec["eigenvectors"], dec["eigenvalues"]
        r_psi = R @ ((1.0 / ev)[:, None] * (R.T @ rel @ R)) @ R.T
        res = dec["dPsi_dt_kinematic"] + 0.5 * (r_psi + r_psi.T)
        return 0.5 * (res + res.T)

    for k in range(t_grid.size - 1):
        dt = float(t_grid[k + 1] - t_grid[k])
        A_c = tensors_kinematics.exp_conformation(Psi_A)
        S_c = A_c / float(np.trace(A_c))
        k1 = rhs_A(Psi_A)
        k2 = rhs_A(Psi_A + 0.5 * dt * k1)
        Psi_A = Psi_A + dt * k2
        A_n = tensors_kinematics.exp_conformation(Psi_A)
        S_n = A_n / float(np.trace(A_n))
        trS_err = max(trS_err, abs(float(np.trace(S_n)) - 1.0))

        drive = float(np.sum(L_mat * (0.5 * (S_c + S_n))))
        l_mid = min(float(q), max(1.0, lam_v + 0.5 * dt * (lam_v * drive - (lam_v - 1.0) / tau_s)))
        lam_v = min(float(q), max(1.0, lam_v + dt * (l_mid * drive - (l_mid - 1.0) / tau_s)))
        tau_out[k + 1] = 3.0 * G0 * (lam_v**2) * (S_n - I3 / 3.0)

    return {"tau_p": tau_out, "trS_err": trS_err, "lam_final": lam_v}


L_bi = np.diag([1.8, 0.6, -2.4])
t_bi = np.linspace(0.0, 3.0, 121)
ref_pp = entangled_tubes.solve_pom_pom_melt(lambda _t: L_bi, t_bi, G0=1.5e4, tau_b=4.0, tau_s=0.6, q_arms=5)
chk_pp = standalone_pom_pom(L_bi, t_bi, G0=1.5e4, tau_b=4.0, tau_s=0.6, q=5)

print(f"Max |this solver - solve_pom_pom_melt| = {np.max(np.abs(chk_pp['tau_p'] - ref_pp['tau_p'])):.3e} Pa | max |tr(S)-1| = {chk_pp['trS_err']:.3e}")
assert np.allclose(chk_pp["tau_p"], ref_pp["tau_p"], rtol=1e-13, atol=1e-9)
assert chk_pp["trS_err"] < 1e-15
assert 1.0 <= chk_pp["lam_final"] <= 5.0''',
        "check_code": r'''heading("Self-check for the exercises")
assert peak_stretches[0] < 1.02 and peak_stretches[2] > 1.35 * peak_stretches[1]
assert np.min(np.diff(curves_rp[0.0])) < -5.0e3 and np.min(np.diff(curves_rp[0.5])) > 0.0
assert np.isclose(sol_uni["lambda_stretch"][-1], float(q_pp), rtol=1e-3)
assert hardening_factor > 2.5 and thinning_ratio < 0.40
assert np.allclose(chk_pp["tau_p"], ref_pp["tau_p"], rtol=1e-13, atol=1e-9)
print("All checks passed.")''',
        "ex1_problem": r'''Check that `solve_pom_pom_melt` at $\mathrm{Wi} _ b = 0.01$ follows the linear viscoelastic start-up $\eta^+(t) = G_0\tau_b(1 - e^{-t/\tau_b})$. Then check, in uniaxial extension with an orientation time much longer than the stretch time ($\tau_b = 40\text{ s}$, $\tau_s = 0.5\text{ s}$, $q = 5$), that the steady stretch is $(1 - \mathrm{Wi} _ s)^{-1}$ for $\mathrm{Wi} _ s < 1 - 1/q = 0.8$ and equals $q = 5$ above this value.''',
        "ex1_code": r'''heading("Exercise 1: linear viscoelastic limit and steady stretch of the Pom-Pom model")
# 1. LVE limit check at Wi_b = 0.01:
G0_e1, tb_e1, ts_e1, q_e1 = 1.0e4, 3.0, 0.5, 5
gdot_lve = 0.01 / tb_e1
t_lve = np.linspace(0.0, 10.0, 70)
pp_lve = entangled_tubes.solve_pom_pom_melt(
    lambda _t: np.array([[0.0, gdot_lve, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    t_lve, G0=G0_e1, tau_b=tb_e1, tau_s=ts_e1, q_arms=q_e1
)
eta_lve_num = pp_lve["tau_xy"] / gdot_lve
eta_lve_ex = G0_e1 * tb_e1 * (1.0 - np.exp(-t_lve / tb_e1))
assert np.allclose(eta_lve_num[1:], eta_lve_ex[1:], rtol=6e-3, atol=30.0)

# 2. High-Wi_b uniaxial stretch law: when S_xx -> 1, d(lam)/dt = lam*edot - (lam - 1)/tau_s == 0 -> lam = min(q, 1/(1 - Wi_s))
tb_long, ts_short = 40.0, 0.5
wis_grid = np.array([0.20, 0.45, 0.65, 0.85, 1.25])
lam_num = []
for wis in wis_grid:
    ed = wis / ts_short
    tg = np.linspace(0.0, max(8.0, 7.0 / ed), 75)
    sol = entangled_tubes.solve_pom_pom_melt(
        lambda _t, e=ed: np.diag([e, -0.5 * e, -0.5 * e]),
        tg, G0=G0_e1, tau_b=tb_long, tau_s=ts_short, q_arms=q_e1
    )
    lam_num.append(float(sol["lambda_stretch"][-1]))

lam_num = np.array(lam_num)
lam_theory = np.where(wis_grid < 1.0 - 1.0 / q_e1, 1.0 / (1.0 - wis_grid), float(q_e1))
print(f"{'Wi_s':>6s} | {'Numerical lambda':>17s} | {'Exact min(q, 1/(1-Wi_s))':>25s}")
print("-" * 56)
for w, ln, lt in zip(wis_grid, lam_num, lam_theory):
    print(f"{w:6.2f} | {ln:17.4f} | {lt:25.4f}")
assert np.allclose(lam_num, lam_theory, rtol=0.025)

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
axes[0].plot(t_lve, eta_lve_ex / 1e3, "k-", lw=2.2, label=r"Exact Maxwell $G_0\tau_b(1-e^{-t/\tau_b})$")
axes[0].plot(t_lve[::8], eta_lve_num[::8] / 1e3, "ro", ms=5, label=r"Pom-Pom ($\mathrm{Wi}_b = 0.01$)")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"$\eta^+(t)$ [kPa$\cdot$s]")
axes[0].set_title(r"Transient viscosity at a low rate")
axes[0].legend(fontsize=8)

w_fine = np.linspace(0.0, 1.8, 300)
l_fine = np.where(w_fine < 1.0 - 1.0 / q_e1, 1.0 / np.maximum(1.0 - w_fine, 1e-6), float(q_e1))
axes[1].plot(w_fine, l_fine, "k--", lw=1.8, label=r"Analytical $\min(q, (1-\mathrm{Wi}_s)^{-1})$")
axes[1].plot(wis_grid, lam_num, "bs", ms=6, label="Simulated steady stretch")
axes[1].axvline(1.0 - 1.0 / q_e1, color="#b82531", ls=":", lw=1.4, label=r"Arm withdrawal $\mathrm{Wi}_s = 1 - 1/q$")
axes[1].set_xlabel(r"$\mathrm{Wi}_s = \dot{\varepsilon}\tau_s$")
axes[1].set_ylabel(r"Steady stretch $\bar{\lambda}_\infty$")
axes[1].set_title(r"Steady stretch in extension")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** When the backbone is aligned with the direction of extension ($S _ {xx} \to 1$), the stretch equation becomes $\dot{\bar{\lambda}} = (\dot{\varepsilon} - \tau_s^{-1})\bar{\lambda} + \tau_s^{-1}$, with the steady state $\bar{\lambda} _ \infty = (1 - \mathrm{Wi} _ s)^{-1}$. This reaches the maximum stretch $q$ at $\mathrm{Wi} _ s = 1 - 1/q$. The computed stretches are 1.2500, 1.8178 and 2.8471, against 1.2500, 1.8182 and 2.8571 from the formula, below this value, and 5.0000 above it. Computed values slightly below the formula are expected when $S _ {xx}$ is slightly smaller than 1.''',
        "ex2_problem": r'''Show two ways in which a tube model fails when one of its terms is left out. (1) Run `solve_pom_pom_melt` with the parameters `LDPE_IUPAC_A` in uniaxial extension at $\dot{\varepsilon} = 2.2\text{ s}^{-1}$ for 6 s with `enforce_arm_cap=False` and with `True`, and compare the stretch and the tensile stress. (2) Run `solve_rolie_poly` with the parameters `PS_MELT_RP` with $\beta _ {\mathrm{CCR}} = 0$ and with 0.5, and find whether the steady shear stress decreases with shear rate.''',
        "ex2_code": r'''heading("Exercise 2: the Pom-Pom model without the stretch limit, and Rolie-Poly without constraint release")
ldpe_e2 = constants_benchmarks.BENCHMARK_FLUIDS_DB["LDPE_IUPAC_A"]
t_e2 = np.linspace(0.0, 6.0, 75)
edot_e2 = 2.2
L_u_e2 = lambda _t: np.diag([edot_e2, -0.5 * edot_e2, -0.5 * edot_e2])

pp_ok = entangled_tubes.solve_pom_pom_melt(
    L_u_e2, t_e2, G0=ldpe_e2["G0_Pa"], tau_b=ldpe_e2["tau_b_s"], tau_s=ldpe_e2["tau_s_s"], q_arms=ldpe_e2["q_arms"], enforce_arm_cap=True
)
pp_bad = entangled_tubes.solve_pom_pom_melt(
    L_u_e2, t_e2, G0=ldpe_e2["G0_Pa"], tau_b=ldpe_e2["tau_b_s"], tau_s=ldpe_e2["tau_s_s"], q_arms=ldpe_e2["q_arms"], enforce_arm_cap=False
)

sig_ok = float(pp_ok["tau_p"][-1, 0, 0] - pp_ok["tau_p"][-1, 1, 1])
sig_bad = float(pp_bad["tau_p"][-1, 0, 0] - pp_bad["tau_p"][-1, 1, 1])
print(f"Pom-Pom with stretch limit   : final stretch = {pp_ok['lambda_stretch'][-1]:6.2f}, tensile stress = {sig_ok/1e6:8.3f} MPa")
print(f"Pom-Pom without stretch limit: final stretch = {pp_bad['lambda_stretch'][-1]:6.2f}, tensile stress = {sig_bad/1e6:8.3f} MPa ({sig_bad/sig_ok:.0f} times larger)")
assert pp_ok["lambda_stretch"][-1] <= ldpe_e2["q_arms"] + 1e-12
assert pp_bad["lambda_stretch"][-1] > 10.0 * ldpe_e2["q_arms"]
assert sig_bad > 100.0 * sig_ok

# Zero-CCR Rolie-Poly audit across intermediate window:
ps_e2 = constants_benchmarks.BENCHMARK_FLUIDS_DB["PS_MELT_RP"]
g_win = np.geomspace(0.08, 2.5, 5)
txy_bad = [
    float(entangled_tubes.solve_rolie_poly(
        lambda _t, gv=g: np.array([[0.0, gv, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.linspace(0.0, min(28.0, max(4.0, 11.0 / g)), 65),
        G0=ps_e2["G0_Pa"], tau_d=ps_e2["tau_d_s"], tau_R=ps_e2["tau_R_s"], beta_ccr=0.0
    )["tau_xy"][-1])
    for g in g_win
]
txy_good = [
    float(entangled_tubes.solve_rolie_poly(
        lambda _t, gv=g: np.array([[0.0, gv, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.linspace(0.0, min(28.0, max(4.0, 11.0 / g)), 65),
        G0=ps_e2["G0_Pa"], tau_d=ps_e2["tau_d_s"], tau_R=ps_e2["tau_R_s"], beta_ccr=0.5
    )["tau_xy"][-1])
    for g in g_win
]
print(f"Rolie-Poly min d(tau_xy) : beta_CCR=0 -> {min(np.diff(txy_bad)):+.1f} Pa against beta_CCR=0.5 -> {min(np.diff(txy_good)):+.1f} Pa")
assert min(np.diff(txy_bad)) < 0.0 and min(np.diff(txy_good)) > 0.0

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
axes[0].semilogy(t_e2, pp_bad["lambda_stretch"], "r--", lw=2.0, label="Without the limit")
axes[0].semilogy(t_e2, pp_ok["lambda_stretch"], "b-", lw=2.2, label=r"With the limit $\bar{\lambda}\leq 5$")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Backbone stretch $\bar{\lambda}(t)$")
axes[0].set_title(r"Backbone stretch with and without the limit $q$")
axes[0].legend(fontsize=8)

axes[1].semilogx(g_win * ps_e2["tau_d_s"], np.array(txy_bad) / 1e3, "rs--", lw=2.0, label=r"$\beta_{\mathrm{CCR}} = 0$ (non-monotonic)")
axes[1].semilogx(g_win * ps_e2["tau_d_s"], np.array(txy_good) / 1e3, "bo-", lw=2.0, label=r"$\beta_{\mathrm{CCR}} = 0.5$ (monotonic)")
axes[1].set_xlabel(r"$\mathrm{Wi}_d = \dot{\gamma}\tau_d$")
axes[1].set_ylabel(r"Steady $\tau_{xy}$ [kPa]")
axes[1].set_title(r"Rolie-Poly steady shear stress")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** Without the limit $\bar{\lambda} \leq q$ the stretch grows exponentially whenever $\dot{\varepsilon}\tau_s > 1$, as in the Oldroyd-B model. After 6 s it is 83 instead of 5, and the tensile stress, which is proportional to $\bar{\lambda}^2$, is 312 MPa instead of 1.1 MPa, a factor of 277. In the Rolie-Poly model without convective constraint release the steady shear stress decreases with shear rate over a range of rates (the most negative increment between neighbouring rates is $-14.8$ kPa); with $\beta _ {\mathrm{CCR}} = 0.5$ it increases everywhere (the smallest increment is $+4.7$ kPa). A flow curve that decreases leads to shear banding, the subject of Lecture 8.''',
        "ex3_problem": r'''Write `solve_multimode_pom_pom(L_fn, t_grid, modes)` for three modes that stand for the levels of a branched molecule: outer arms ($q_1=2$), an intermediate level ($q_2=5$) and the innermost segments ($q_3=9$). Check that start-up of shear at a very low rate follows $\sum_m G_m\tau _ {b,m}(1 - e^{-t/\tau _ {b,m}})$, and find how the stretch of each mode depends on the extension rate $\dot{\varepsilon}$ relative to $\tau _ {s,m}^{-1}$.''',
        "ex3_code": r'''heading("Exercise 3: a Pom-Pom model with three modes")


def solve_multimode_pom_pom(L_fn, t_grid: np.ndarray, modes: list[dict]) -> dict:
    """Superpose N_m differential Pom-Pom modes representing hierarchical core-to-skin branching."""
    tau_total = np.zeros((t_grid.size, 3, 3), dtype=float)
    mode_stretches = []
    for m in modes:
        res_m = entangled_tubes.solve_pom_pom_melt(
            L_fn, t_grid, G0=m["G0"], tau_b=m["tau_b"], tau_s=m["tau_s"], q_arms=m["q"], enforce_arm_cap=True
        )
        tau_total += res_m["tau_p"]
        mode_stretches.append(res_m["lambda_stretch"])
    return {"t": t_grid, "tau_p": tau_total, "mode_stretches": np.array(mode_stretches)}


spectrum_ldpe = [
    {"name": "Outer arms (q=2)", "G0": 2.4e4, "tau_b": 0.4, "tau_s": 0.12, "q": 2},
    {"name": "Mid branch (q=5)", "G0": 1.2e4, "tau_b": 2.5, "tau_s": 0.55, "q": 5},
    {"name": "Innermost segments (q=9)", "G0": 0.4e4, "tau_b": 12.0, "tau_s": 2.20, "q": 9},
]
eta0_spec = sum(m["G0"] * m["tau_b"] for m in spectrum_ldpe)

# 1. Verify exact multi-mode LVE superposition at very low shear rate:
t_sp = np.linspace(0.0, 6.0, 81)
g_low = 1e-3
lve_sp = solve_multimode_pom_pom(lambda _t: np.array([[0.0, g_low, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), t_sp, spectrum_ldpe)
eta_lve_sp = lve_sp["tau_p"][:, 0, 1] / g_low
eta_lve_exact = sum(m["G0"] * m["tau_b"] * (1.0 - np.exp(-t_sp / m["tau_b"])) for m in spectrum_ldpe)
assert np.allclose(eta_lve_sp[1:], eta_lve_exact[1:], rtol=5e-3, atol=30.0)

# 2. Sequential uniaxial strain-hardening activation across edot = 0.8 and 3.0 s^-1:
t_ext = np.linspace(0.0, 6.0, 70)
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
axes[0].loglog(np.maximum(t_ext, 2e-2), 3.0 * sum(m["G0"] * m["tau_b"] * (1.0 - np.exp(-t_ext / m["tau_b"])) for m in spectrum_ldpe) + 1.0, "k--", lw=1.6, label=r"Multi-mode $3\eta_{\mathrm{LVE}}^+(t)$")

for ed_val, col in [(0.8, "#4d66b3"), (3.0, "#b82531")]:
    out_e = solve_multimode_pom_pom(lambda _t, e=ed_val: np.diag([e, -0.5 * e, -0.5 * e]), t_ext, spectrum_ldpe)
    eta_e = (out_e["tau_p"][:, 0, 0] - out_e["tau_p"][:, 1, 1]) / ed_val
    axes[0].loglog(np.maximum(t_ext, 2e-2), np.maximum(eta_e, 10.0), lw=2.1, color=col, label=rf"$\dot{{\varepsilon}} = {ed_val:.1f}\,\mathrm{{s}}^{{-1}}$")
    print(f"edot = {ed_val:.1f} s^-1 | final stretches [skin, mid, core] = {out_e['mode_stretches'][:, -1].round(2).tolist()} | peak eta_E = {np.max(eta_e)/1e3:.1f} kPa*s")
    if ed_val == 0.8:
        # At edot=0.8: edot*tau_s = [0.096, 0.44, 1.76] -> inner core stretches strongly while outer skin stays near 1
        assert out_e["mode_stretches"][2, -1] > 4.0 and out_e["mode_stretches"][0, -1] < 1.25
    else:
        for idx_m, m in enumerate(spectrum_ldpe):
            assert out_e["mode_stretches"][idx_m, -1] <= m["q"] + 1e-12
        for idx_m, m in enumerate(spectrum_ldpe):
            axes[1].plot(t_ext, out_e["mode_stretches"][idx_m], lw=2.0, label=rf"{m['name']} ($\bar{{\lambda}}\leq {m['q']}$)")

axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Extensional viscosity $\eta_E^+(t)$ [Pa$\cdot$s]")
axes[0].set_title(r"Extensional viscosity of three modes")
axes[0].legend(fontsize=8)

axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Mode stretch $\bar{\lambda}_m(t)$")
axes[1].set_title(r"Stretch of each mode")
axes[1].legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.17))
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** A mode stretches when the extension rate exceeds the inverse of its stretch time. The innermost mode has the longest stretch time and the largest maximum stretch: at $0.8\text{ s}^{-1}$ it has reached its maximum of 9 while the other two modes are at 1.05 and 1.78, and at $3.0\text{ s}^{-1}$ the intermediate mode has reached its maximum of 5 as well. The peak extensional viscosity is lower at the higher rate (683 against 1403 kPa·s): the stretch is limited, and the viscosity is the stress divided by the rate. A model with several modes of this kind was fitted to low-density polyethylene by Inkson, McLeish, Harlen and Groves (1999).''',
    },
    {
        "num": r'''08''',
        "slug": r'''08_shear_banding_wormlike_micelles''',
        "title": r'''8. Non-monotonic flow curves and shear banding in wormlike micelles''',
        "hook": r'''A solution of wormlike micelles sheared between two plates at a high enough rate does not shear uniformly. It separates into a band at a low shear rate and a band at a high shear rate, at the same shear stress. The cause is a flow curve that is not monotonic: over a range of shear rates the stress of homogeneous flow decreases with rate, and homogeneous flow is unstable.

A local constitutive equation does not determine the stress at which the two bands coexist; the computed stress depends on the initial condition and on the grid. A stress-diffusion term with a small length $\ell_d$ selects one stress. This lecture computes non-monotonic flow curves of the Johnson–Segalman model, solves the model with diffusion in one dimension, and treats a two-species model in which the micelles break in the flow. The parameter set `WLM_CPYCL` is assumed.''',
        "objectives": [
            r'''Derive the condition $\beta_s = \eta_s / (G_0\lambda) < 1/8$ for a non-monotonic flow curve of the Johnson–Segalman model (`shear_banding_instabilities.steady_johnson_segalman_curve`).''',
            r'''Compute shear bands in one dimension with the diffusive Johnson–Segalman model (`solve_1d_diffusive_johnson_segalman`) and check that the total stress is uniform.''',
            r'''Show that with $\ell_d > 0$ the selected stress does not depend on the initial condition, and that the fraction of the high-rate band grows linearly with the applied rate.''',
            r'''Compute the breaking of micelles, $A \rightleftharpoons 2B$, and the conservation of $n_A + \frac{1}{2}n_B$ in the two-species model of Vasquez, McKinley and Cook (`solve_1d_vcm_wormlike_micelles`).''',
        ],
        "sec1_md": r'''## 1. Flow curves of the Johnson–Segalman model and the condition $\beta_s < 1/8$

The Johnson–Segalman (1977) model is the Oldroyd-B model with the upper-convected derivative replaced by the Gordon–Schowalter derivative of Lecture 0, with a slip parameter $\xi$ between 0 and 2; the combination $\alpha_\xi = \xi(2 - \xi)$ is then positive. With slip the polymer is rotated by the flow as well as stretched, and the polymer shear stress in steady homogeneous shear has a maximum:

$$
\tau_{\mathrm{tot}}(\dot{\gamma}) = \eta_s\dot{\gamma} + \frac{G_0\lambda\dot{\gamma}}{1 + \alpha_\xi(\lambda\dot{\gamma})^2} = G_0\lambda\dot{\gamma}\left[\beta_s + \frac{1}{1 + w^2}\right], \qquad \beta_s \equiv \frac{\eta_s}{G_0\lambda}, \qquad w \equiv \sqrt{\alpha_\xi}\,\lambda\dot{\gamma}
$$

The derivative with respect to the shear rate is

$$
\frac{1}{G_0\lambda}\frac{d\tau_{\mathrm{tot}}}{d\dot{\gamma}} = \beta_s + \frac{1 - w^2}{(1 + w^2)^2}, \qquad \min_{w \geq 0}\frac{1 - w^2}{(1 + w^2)^2} = -\frac{1}{8} \;\;\text{at}\;\; w_* = \sqrt{3}
$$

The flow curve is therefore non-monotonic if and only if $0 < \xi < 2$ and $\beta_s < \frac{1}{8}$. Where its slope is negative, homogeneous flow is unstable. For the assumed parameter set `WLM_CPYCL`, $\beta_s = \frac{0.04}{32.0 \times 0.65} \approx 0.00192$, far below $1/8$.''',
        "demo1_code": r'''heading("Demonstration 1: flow curves of the Johnson-Segalman model and the condition beta_s < 1/8")
wlm_db = constants_benchmarks.BENCHMARK_FLUIDS_DB["WLM_CPYCL"]
beta_wlm = wlm_db["eta_s_Pas"] / (wlm_db["G0_Pa"] * wlm_db["lam_s"])
print(f"Parameter set WLM_CPYCL solvent viscosity ratio beta_s = {beta_wlm:.5f} << 1/8 = 0.125")
assert beta_wlm < 0.01

rates_js = np.linspace(0.0, 9.0, 450)
betas_test = [0.03, 0.06, 0.125, 0.20]
colors_js = ["#b82531", "#e48066", "#4d99bf", "#4d66b3"]

fig, ax = plt.subplots(figsize=(7.6, 4.2))
for b_val, col in zip(betas_test, colors_js):
    res = shear_banding_instabilities.steady_johnson_segalman_curve(rates_js, G0=1.0, lam=1.0, eta_s=b_val, xi_slip=0.2)
    dtau = np.diff(res["tau_total"])
    has_neg_slope = bool(np.any(dtau < -1e-9))
    print(f"beta_s = {b_val:5.3f} | is_non_monotonic = {str(res['is_non_monotonic']):5s} | spinodal_rates = {res['spinodal_rates']}")
    if b_val < 0.125 - 1e-9:
        assert res["is_non_monotonic"] is True and has_neg_slope is True
        r_lo, r_hi = res["spinodal_rates"]
        ax.scatter([r_lo, r_hi], np.interp([r_lo, r_hi], rates_js, res["tau_total"]), color=col, s=45, zorder=5)
    else:
        assert res["is_non_monotonic"] is False and has_neg_slope is False
    ax.plot(rates_js, res["tau_total"], lw=2.1, color=col, label=rf"$\beta_s = {b_val:.3f}$ ({'non-monotonic' if res['is_non_monotonic'] else 'monotonic'})")

ax.set_xlabel(r"Dimensionless shear rate $\mathrm{Wi} = \lambda\dot{\gamma}$")
ax.set_ylabel(r"Dimensionless total shear stress $\Sigma / G_0$")
ax.set_title(r"Flow curves of the Johnson–Segalman model ($\xi = 0.2$)")
ax.legend(fontsize=8)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** Homogeneous flow at a shear rate between $\dot{\gamma} _ {\mathrm{lo}}$ and $\dot{\gamma} _ {\mathrm{hi}}$, where $d\Sigma/d\dot{\gamma} < 0$, is linearly unstable (Yerushalmi, Katz and Shinnar, 1970).

---

## 2. Shear bands in the diffusive Johnson–Segalman model

In plane Couette flow without inertia across the gap $0 \le y \le H$, the momentum balance $\partial_y \Sigma = 0$ requires a total shear stress that is uniform in space, $\Sigma(t) = \beta_s\dot{\gamma}(y, t) + \tau _ {xy}(y, t)$, and the moving wall fixes the average shear rate, $\int_0^1 \dot{\gamma}(y, t)\,dy = \mathrm{Wi}$. Olmsted, Radulescu and Lu (2000) added a stress-diffusion term with a small length $\ell_d$:

$$
\stackrel{\square}{\boldsymbol{\tau}}_p + \frac{1}{\lambda}\boldsymbol{\tau}_p = 2\,G_0\,\mathbf{D} + \frac{\ell_d^2}{\lambda}\frac{\partial^2 \boldsymbol{\tau}_p}{\partial y^2}, \qquad \left.\frac{\partial\boldsymbol{\tau}_p}{\partial y}\right|_{y=0, H} = \mathbf{0}
$$

The term gives the interface between the bands a width of order $\ell_d$ and selects one stress $\Sigma _ {\mathrm{plat}}$ at which the bands coexist.''',
        "demo2_code": r'''heading("Demonstration 2: shear bands in Couette flow at Wi = 3.0")
djs_sol = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(
    wi_applied=3.0, beta_s=0.05, xi_slip=0.2, l_diff=0.025, ny=36, t_end=40.0, dt=0.04
)
y_g = djs_sol["y"]
gdot_prof = djs_sol["shear_rate_profile"]
u_prof = djs_sol["velocity_profile"]
sigma_local = 0.05 * gdot_prof + djs_sol["tau_xy_profile"]

g_low, g_high = float(np.min(gdot_prof)), float(np.max(gdot_prof))
mean_rate = float(np.mean(gdot_prof))
stress_uniformity = float(np.max(np.abs(sigma_local - djs_sol["total_stress_plateau"])))

print(f"Coexisting shear rates : low band = {g_low:.3f}, high band = {g_high:.3f} (gap average = {mean_rate:.4f} against Wi = 3.0000)")
print(f"Selected stress plateau: Sigma_plat = {djs_sol['total_stress_plateau']:.5f} | spatial uniformity err = {stress_uniformity:.2e}")
print(f"High-rate band fraction: f_high = {djs_sol['high_rate_band_fraction']:.3f}")

assert abs(mean_rate - 3.0) < 1e-12
assert stress_uniformity < 1e-14
assert g_high > 4.0 * g_low
assert 0.15 < djs_sol["high_rate_band_fraction"] < 0.85

fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6))
axes = axes.ravel()
axes[0].plot(u_prof, y_g, color="#4d66b3", lw=2.3, label="Banded $u(y)$")
axes[0].plot(3.0 * y_g, y_g, "k--", lw=1.3, label="Homogeneous Couette")
axes[0].set_xlabel(r"Velocity $u(y)$")
axes[0].set_ylabel(r"Gap coordinate $y / H$")
axes[0].set_title(r"Velocity")
axes[0].legend(fontsize=8)

axes[1].plot(gdot_prof, y_g, color="#b82531", lw=2.3)
axes[1].axvline(3.0, color="gray", ls=":", lw=1.3, label=r"Applied $\mathrm{Wi}=3.0$")
axes[1].set_xlabel(r"Local shear rate $\dot{\gamma}(y)$")
axes[1].set_title(r"Shear rate")
axes[1].legend(fontsize=8)

axes[2].plot(djs_sol["tau_xy_profile"], y_g, color="#4d99bf", lw=2.0, label=r"Polymer $\tau_{xy}(y)$")
axes[2].plot(0.05 * gdot_prof, y_g, color="#e48066", lw=2.0, label=r"Solvent $\beta_s\dot{\gamma}(y)$")
axes[2].plot(sigma_local, y_g, "k-", lw=2.2, label=r"Total $\Sigma = \mathrm{const}$")
axes[2].set_xlabel("Dimensionless shear stress")
axes[2].set_title(r"Shear stress across the gap")
axes[2].legend(fontsize=7.5)

# Fourth panel: the two bands on the homogeneous flow curve
rates_fc = np.geomspace(0.2, 30.0, 200)
curve_fc = shear_banding_instabilities.steady_johnson_segalman_curve(rates_fc, G0=1.0, lam=1.0, eta_s=0.05, xi_slip=0.2)
axes[3].loglog(rates_fc, curve_fc["tau_total"], color="#5b6570", lw=1.8, label="Homogeneous flow curve")
axes[3].axhline(djs_sol["total_stress_plateau"], color="k", ls="--", lw=1.2, label="Selected plateau stress")
axes[3].plot([g_low, g_high], [djs_sol["total_stress_plateau"]] * 2, "o", color="#b82531", ms=7, label="Low- and high-rate bands")
axes[3].set_xlabel(r"Shear rate $\lambda\dot{\gamma}$")
axes[3].set_ylabel(r"Total shear stress $\Sigma / G_0$")
axes[3].set_title(r"The two bands on the flow curve")
axes[3].legend(fontsize=7.5, loc="lower right")
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** Across the interface the polymer shear stress $\tau _ {xy}(y)$ falls and the solvent stress $\beta_s\dot{\gamma}(y)$ rises by the same amount, so that the total stress $\Sigma(y)$ is uniform to $10^{-14}$.

---

## 3. The selected stress and the lever rule

The two bands coexist in the way a liquid and its vapour do. When the applied average rate $\mathrm{Wi}$ is varied between the rates $\mathrm{Wi} _ {\mathrm{low}}$ and $\mathrm{Wi} _ {\mathrm{high}}$ of the two bands, the rates of the bands and the stress $\Sigma _ {\mathrm{plat}}$ stay the same, and only the fraction $f _ {\mathrm{high}}$ of the gap occupied by the high-rate band changes, linearly (the lever rule):

$$
\mathrm{Wi} = (1 - f_{\mathrm{high}})\,\mathrm{Wi}_{\mathrm{low}} + f_{\mathrm{high}}\,\mathrm{Wi}_{\mathrm{high}} \quad \Longrightarrow \quad f_{\mathrm{high}}(\mathrm{Wi}) = \frac{\mathrm{Wi} - \mathrm{Wi}_{\mathrm{low}}}{\mathrm{Wi}_{\mathrm{high}} - \mathrm{Wi}_{\mathrm{low}}}
$$''',
        "demo3_code": r'''heading("Demonstration 3: the selected stress and the lever rule")
wi_coex = np.array([2.1, 2.8, 3.5, 4.2])
sig_plat_list, f_high_list = [], []

for w_app in wi_coex:
    sol_w = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(
        wi_applied=float(w_app), beta_s=0.05, xi_slip=0.2, l_diff=0.025, ny=32, t_end=40.0, dt=0.045
    )
    sig_plat_list.append(sol_w["total_stress_plateau"])
    f_high_list.append(sol_w["high_rate_band_fraction"])
    print(f"Applied Wi = {w_app:4.2f} | Sigma_plateau = {sol_w['total_stress_plateau']:.5f} | f_high = {sol_w['high_rate_band_fraction']:.3f}")

sig_plat_arr = np.array(sig_plat_list)
f_high_arr = np.array(f_high_list)
plat_rel_std = float(np.std(sig_plat_arr) / np.mean(sig_plat_arr))
corr_lever = float(np.corrcoef(wi_coex, f_high_arr)[0, 1])

print(f"Plateau relative std across Wi in [2.1, 4.2]: {plat_rel_std:.4e} | lever-rule linearity r = {corr_lever:.4f}")
assert plat_rel_std < 0.015
assert corr_lever > 0.985
assert np.all(np.diff(f_high_arr) > 0.0)

hom_bg = shear_banding_instabilities.steady_johnson_segalman_curve(np.linspace(0.0, 7.5, 300), G0=1.0, lam=1.0, eta_s=0.05, xi_slip=0.2)

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(hom_bg["rates"], hom_bg["tau_total"], "k--", lw=1.6, label="Homogeneous unstable JS curve")
axes[0].plot(wi_coex, sig_plat_arr, "ro-", lw=2.2, ms=6, label=r"Selected stress $\Sigma_{\mathrm{plat}}$ (diffusive model)")
axes[0].set_xlabel(r"Applied gap Weissenberg number $\mathrm{Wi}$")
axes[0].set_ylabel(r"Macroscopic shear stress $\Sigma_{\mathrm{plat}}$")
axes[0].set_title(r"Selected stress against applied rate")
axes[0].legend(fontsize=8)

fit_line = np.poly1d(np.polyfit(wi_coex, f_high_arr, 1))(wi_coex)
axes[1].plot(wi_coex, f_high_arr, "bs", ms=7, label=r"Simulated $f_{\mathrm{high}}(\mathrm{Wi})$")
axes[1].plot(wi_coex, fit_line, "b--", lw=1.8, label=f"Linear lever-rule fit ($r = {corr_lever:.3f}$)")
axes[1].set_xlabel(r"Applied gap Weissenberg number $\mathrm{Wi}$")
axes[1].set_ylabel(r"High-shear band fraction $f_{\mathrm{high}}$")
axes[1].set_title(r"Fraction of the gap at the high rate")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** As in the coexistence of two phases, increasing the applied shear rate from $\mathrm{Wi} = 2.1$ to $4.2$ leaves $\Sigma _ {\mathrm{plat}} \approx 0.80$ unchanged to within 1 % on this grid of 32 cells, while the high-shear band widens in proportion to the applied rate.

---

## 4. A simplified two-species model of wormlike micelles

In a solution of wormlike micelles, shear banding is driven by the reversible scission and recombination of entangled micelles, $A \rightleftharpoons 2B$ (Vasquez, McKinley and Cook, 2007). We implement a simplified Fickian two-species reduction after Vasquez, McKinley and Cook (2007), in which flow-induced tension increases the breaking rate of long micelles (number density $n_A$), $c_A(y) = c _ {A,\mathrm{eq}} + \xi _ {\mathrm{sciss}}\max(0,\dot{\gamma} A _ {xy})/n_A$, producing short micelles ($n_B$) of much faster relaxation ($\epsilon = \lambda_B/\lambda_A \ll 1$). With dimensionless diffusivity $D_m = \ell_d^2$ (scaled by $\lambda_A$) and zero flux at the walls, surfactant monomer is conserved across the gap:

$$
\frac{\partial n_A}{\partial t} = \frac{1}{2}c_{B,\mathrm{eq}} n_B^2 - c_A(y) n_A + \ell_d^2\frac{\partial^2 n_A}{\partial y^2}, \qquad \frac{\partial n_B}{\partial t} = -c_{B,\mathrm{eq}} n_B^2 + 2\,c_A(y) n_A + \ell_d^2\frac{\partial^2 n_B}{\partial y^2} \implies \frac{d}{dt}\int_0^1 \left(n_A + \frac{1}{2}n_B\right)dy \equiv 0,
$$

while the coupled upper-convected conformation tensors $\mathbf{A}$ and $\mathbf{B}$ determine the uniform total shear stress $\Sigma(t) = \beta_s\dot{\gamma}(y) + A _ {xy}(y) + 2\,B _ {xy}(y)$.''',
        "demo4_code": r'''heading("Demonstration 4: the two-species model: breaking of micelles and conservation")
vcm_sol = shear_banding_instabilities.solve_1d_vcm_wormlike_micelles(
    wi_applied=3.5, cA_eq=0.05, cB_eq=0.8, xi_scission=2.5, eps_short=0.002, beta_s=0.008, l_diff=0.02, ny=28, t_end=20.0, dt=0.015
)
yv = vcm_sol["y"]
monomer_drift = abs(vcm_sol["monomer_total"] - vcm_sol["monomer_initial"])
nA_span = float(np.max(vcm_sol["nA"]) - np.min(vcm_sol["nA"]))
gdot_ratio_vcm = float(np.max(vcm_sol["shear_rate"]) / max(np.min(vcm_sol["shear_rate"]), 1e-6))

print(f"Initial total monomer <n_A + 0.5 n_B> : {vcm_sol['monomer_initial']:.10f}")
print(f"Final total monomer   <n_A + 0.5 n_B> : {vcm_sol['monomer_total']:.10f} (drift = {monomer_drift:.3e})")
print(f"Long-chain depletion delta(n_A)       : {nA_span:.4f} | shear-rate contrast max/min = {gdot_ratio_vcm:.2f}x")

assert monomer_drift < 1e-9
assert nA_span > 0.15
assert gdot_ratio_vcm > 2.5
# Anti-correlated scission: where shear rate is maximal, long chains n_A are depleted and short chains n_B are enriched
assert np.corrcoef(vcm_sol["shear_rate"], vcm_sol["nA"])[0, 1] < -0.90
assert np.corrcoef(vcm_sol["shear_rate"], vcm_sol["nB"])[0, 1] > 0.90

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(vcm_sol["nA"], yv, color="#4d66b3", lw=2.2, label="Long micelles $n_A(y)$")
axes[0].plot(vcm_sol["nB"], yv, color="#b82531", lw=2.2, label="Short micelles $n_B(y)$")
axes[0].plot(vcm_sol["nA"] + 0.5 * vcm_sol["nB"], yv, "k--", lw=1.6, label=r"Local monomer $n_A + \frac{1}{2}n_B$")
axes[0].set_xlabel("Dimensionless number density")
axes[0].set_ylabel(r"Gap coordinate $y / H$")
axes[0].set_title(r"Number densities")
axes[0].legend(fontsize=8)

axes[1].plot(vcm_sol["shear_rate"], yv, color="#802e80", lw=2.2, label=r"Local shear rate $\dot{\gamma}(y)$")
ax_top = axes[1].twiny()
ax_top.plot(vcm_sol["velocity"], yv, "k:", lw=2.0, label="Velocity $u(y)$")
ax_top.set_xlabel("Velocity $u(y)$")
axes[1].set_xlabel(r"Shear rate $\dot{\gamma}(y)$", color="#802e80")
axes[1].set_title(r"Shear rate and velocity")
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The functions `solve_1d_diffusive_johnson_segalman` and `solve_1d_vcm_wormlike_micelles` treat the diffusion terms implicitly, with `shear_banding_instabilities._solve_neumann_diffusion_1d`. On a cell-centred grid with zero flux at the walls ($\partial_y u = 0$ at $y = 0$ and $H$), the rows of the matrix for the two cells at the walls are $[1 + \alpha,\, -\alpha]$ and the rows for the interior cells are $[-\alpha,\, 1 + 2\alpha,\, -\alpha]$. Every column of this matrix sums to 1, so the implicit step leaves the sum $\sum_i u_i$ unchanged to rounding error, which the conservation of monomers in the two-species model requires.

### Check against the package

The cell below prints the source of `_solve_neumann_diffusion_1d`, constructs the dense matrix $\mathbf{M} = \mathbf{I} - \alpha\mathbf{D} _ {2,\mathrm{Neu}}$ in NumPy, and checks the tridiagonal solution and the conservation to $10^{-14}$.''',
        "inside_code": r'''heading("Inside the algorithm: the implicit diffusion step with zero-flux boundaries")
print(show_source(shear_banding_instabilities._solve_neumann_diffusion_1d))

n_in = 48
alpha_in = 3.75
M_dense = np.diag(np.full(n_in, 1.0 + 2.0 * alpha_in)) - np.diag(np.full(n_in - 1, alpha_in), 1) - np.diag(np.full(n_in - 1, alpha_in), -1)
M_dense[0, 0] = 1.0 + alpha_in
M_dense[-1, -1] = 1.0 + alpha_in

rng_in = np.random.default_rng(7)
rhs_in = 1.5 + rng_in.normal(0.0, 0.4, size=n_in)
u_thomas = shear_banding_instabilities._solve_neumann_diffusion_1d(rhs_in, alpha_in)
u_dense = np.linalg.solve(M_dense, rhs_in)

col_sum_err = float(np.max(np.abs(np.sum(M_dense, axis=0) - 1.0)))
solve_err = float(np.max(np.abs(u_thomas - u_dense)))
mass_err = abs(float(np.sum(u_thomas) - np.sum(rhs_in)))
print(f"Column-sum conservation error = {col_sum_err:.2e} | Thomas against dense error = {solve_err:.2e} | integral drift = {mass_err:.2e}")

assert col_sum_err < 1e-15
assert solve_err < 1e-14
assert mass_err < 1e-13''',
        "check_code": r'''heading("Self-check for the exercises")
assert beta_wlm < 0.01
assert abs(mean_rate - 3.0) < 1e-12 and stress_uniformity < 1e-14
assert plat_rel_std < 0.015 and corr_lever > 0.985
assert monomer_drift < 1e-9 and gdot_ratio_vcm > 2.5
assert solve_err < 1e-14 and mass_err < 1e-13
print("All checks passed.")''',
        "ex1_problem": r'''Show that the flow curve of the Johnson–Segalman model is non-monotonic below $\beta _ {\mathrm{crit}} = 1/8$ for every slip parameter $\xi$ between 0 and 2, and that at $\beta_s = 1/8$ the inflection is at the shear rate $\dot{\gamma} _ {\ast}(\xi) = \sqrt{3}/\bigl[\lambda\sqrt{\xi(2-\xi)}\bigr]$. Check both results with `steady_johnson_segalman_curve` for $\xi \in \lbrace 0.1, 0.3, 0.6, 1.0 \rbrace$.''',
        "ex1_code": r'''heading("Exercise 1: the limit beta_s = 1/8 and the inflection rate")
xi_vals = [0.1, 0.3, 0.6, 1.0]
g_grid = np.linspace(0.0, 10.0, 4001)
inflection_num, inflection_exact = [], []

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
for xi_v in xi_vals:
    # Just below 1/8 -> non-monotonic; at 1/8 -> monotonic with horizontal inflection at w = sqrt(3):
    below = shear_banding_instabilities.steady_johnson_segalman_curve(g_grid, G0=1.0, lam=1.0, eta_s=0.124, xi_slip=xi_v)
    crit = shear_banding_instabilities.steady_johnson_segalman_curve(g_grid, G0=1.0, lam=1.0, eta_s=0.125, xi_slip=xi_v)
    assert below["is_non_monotonic"] is True
    assert crit["is_non_monotonic"] is False

    slope = np.gradient(crit["tau_total"], g_grid)
    idx_min = int(np.argmin(slope))
    g_star_num = float(g_grid[idx_min])
    g_star_ex = math.sqrt(3.0 / (xi_v * (2.0 - xi_v)))
    inflection_num.append(g_star_num)
    inflection_exact.append(g_star_ex)
    print(f"xi = {xi_v:3.1f} | min(dSigma/dgdot) at beta=1/8 = {slope[idx_min]:.2e} | gdot* = {g_star_num:.4f} (exact = {g_star_ex:.4f})")
    assert abs(slope[idx_min]) < 2e-5
    assert abs(g_star_num - g_star_ex) < 0.01

    axes[0].plot(g_grid, crit["tau_total"], lw=2.0, label=rf"$\xi = {xi_v:.1f}$ ($\dot{{\gamma}}_* = {g_star_ex:.2f}$)")
    axes[0].scatter([g_star_ex], [np.interp(g_star_ex, g_grid, crit["tau_total"])], s=45, zorder=5)

axes[0].set_xlabel(r"Dimensionless rate $\lambda\dot{\gamma}$")
axes[0].set_ylabel(r"Critical flow curve $\Sigma(\dot{\gamma})$ at $\beta_s = 1/8$")
axes[0].set_title(r"Flow curves at $\beta_s = 1/8$")
axes[0].legend(fontsize=8)

xi_cont = np.linspace(0.06, 1.94, 200)
axes[1].plot(xi_cont, np.sqrt(3.0 / (xi_cont * (2.0 - xi_cont))), "k-", lw=2.0, label=r"Exact $\sqrt{3 / [\xi(2-\xi)]}$")
axes[1].plot(xi_vals, inflection_num, "ro", ms=6, label="Numerical minimum-slope point")
axes[1].set_xlabel(r"Gordon–Schowalter slip parameter $\xi$")
axes[1].set_ylabel(r"Inflection rate $\lambda\dot{\gamma}_*$")
axes[1].set_title(r"Rate at the inflection point")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** With $w^2 = \xi(2-\xi)(\lambda\dot{\gamma})^2$ the slope of the polymer contribution to the shear stress is proportional to $\frac{1 - w^2}{(1 + w^2)^2}$. With $u = 1 + w^2$ this is $\frac{2 - u}{u^2}$, whose derivative $\frac{u - 4}{u^3}$ vanishes at $u = 4$, that is $w^2 = 3$, where the value is $-\frac{1}{8}$. The slope of the total stress is therefore non-negative everywhere when $\beta_s \ge 1/8$, whatever the value of $\xi$; the slip parameter enters the position of the inflection through $w$ alone. The computed minimum slope at $\beta_s = 1/8$ is between $6\times10^{-8}$ and $2\times10^{-7}$, and the inflection rates agree with the formula to 0.03 %.''',
        "ex2_problem": r'''Run `solve_1d_diffusive_johnson_segalman` at $\mathrm{Wi} = 3.0$, $\beta_s = 0.05$ and $\xi = 0.2$ without stress diffusion ($\ell_d = 0$) and with $\ell_d = 0.025$, for amplitudes of the initial perturbation (`init_perturbation`) between 0.01 and 0.18. Compare the spread of the steady total stress in the two cases.''',
        "ex2_code": r'''heading("Exercise 2: the selected stress with and without stress diffusion")
perts = [0.01, 0.18]
plat_ld0, plat_ld_pos = [], []
prof_ld0, prof_ld_pos = [], []

for p_amp in perts:
    s0 = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(
        wi_applied=3.0, beta_s=0.05, xi_slip=0.2, l_diff=0.0, ny=32, t_end=68.0, dt=0.025, init_perturbation=p_amp
    )
    sp = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(
        wi_applied=3.0, beta_s=0.05, xi_slip=0.2, l_diff=0.025, ny=32, t_end=68.0, dt=0.025, init_perturbation=p_amp
    )
    plat_ld0.append(s0["total_stress_plateau"])
    plat_ld_pos.append(sp["total_stress_plateau"])
    prof_ld0.append(s0["shear_rate_profile"])
    prof_ld_pos.append(sp["shear_rate_profile"])
    print(f"init_pert = {p_amp:4.2f} | l_d = 0.000 plateau = {s0['total_stress_plateau']:.8f} | l_d = 0.025 plateau = {sp['total_stress_plateau']:.8f}")

spread_0 = float(max(plat_ld0) - min(plat_ld0))
spread_pos = float(max(plat_ld_pos) - min(plat_ld_pos))
print(f"Plateau spread across initial perturbations: l_d = 0 -> {spread_0:.4e} against l_d = 0.025 -> {spread_pos:.4e}")

assert spread_0 > 0.01
assert spread_pos < 1e-8

fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
yg = np.linspace(0.5 / 32, 1.0 - 0.5 / 32, 32)
for p_amp, g0, gp in zip(perts, prof_ld0, prof_ld_pos):
    axes[0].plot(yg, g0, lw=1.8, label=rf"Perturbation {p_amp:.2f} ($\Sigma={plat_ld0[perts.index(p_amp)]:.4f}$)")
    axes[1].plot(yg, gp, lw=1.8, label=rf"Perturbation {p_amp:.2f} ($\Sigma={plat_ld_pos[perts.index(p_amp)]:.4f}$)")

axes[0].set_xlabel(r"Gap coordinate $y / H$")
axes[0].set_ylabel(r"Local shear rate $\dot{\gamma}(y)$")
axes[0].set_title(r"Without stress diffusion")
axes[0].legend(fontsize=8)

axes[1].set_xlabel(r"Gap coordinate $y / H$")
axes[1].set_ylabel(r"Local shear rate $\dot{\gamma}(y)$")
axes[1].set_title(r"With stress diffusion ($\ell_d = 0.025$)")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** Without the term $\ell_d^2 \partial_y^2\boldsymbol{\tau} _ p$ the layers of fluid are coupled through the total stress $\Sigma(t)$ alone, and any stress within the range of coexistence gives a steady state. The stress then depends on the initial perturbation (0.808 for an amplitude of 0.01 and 0.776 for 0.18, a spread of 0.033) and also on the grid. With $\ell_d = 0.025$ both runs give 0.80872453, with a spread of $1.5\times10^{-13}$. A calculation of shear banding without stress diffusion does not predict the stress.''',
        "ex3_problem": r'''Write `measure_djs_interface_width(l_diff, ny=88)` in NumPy: a solver of the diffusive Johnson–Segalman model in one dimension that returns the width of the interface between the bands, $\delta _ {\mathrm{int}} = (\dot{\gamma} _ {\max} - \dot{\gamma} _ {\min}) / \max\lvert\partial_y\dot{\gamma}\rvert$. Evaluate it for $\ell_d \in \lbrace 0.025, 0.040, 0.065 \rbrace$, and check that the width is proportional to $\ell_d$ and that the total stress does not depend on it.''',
        "ex3_code": r'''heading("Exercise 3: width of the interface between shear bands")


def measure_djs_interface_width(l_diff: float, ny: int = 88, wi: float = 3.0, beta_s: float = 0.05, xi: float = 0.2) -> dict:
    """Standalone NumPy 1-D Couette dJS solver measuring intrinsic band interface width."""
    dy = 1.0 / ny
    y = (np.arange(ny) + 0.5) * dy
    a = 1.0 - xi
    w2 = xi * (2.0 - xi) * (wi**2)
    txy = np.full(ny, wi / (1.0 + w2)) + 0.04 * np.cos(math.pi * y)
    txx = np.full(ny, (1.0 + a) * (wi**2) / (1.0 + w2))
    tyy = np.full(ny, -(1.0 - a) * (wi**2) / (1.0 + w2))
    dt = 0.04
    alpha = dt * ((l_diff / dy) ** 2)
    M_neu = np.diag(np.full(ny, 1.0 + 2.0 * alpha)) - np.diag(np.full(ny - 1, alpha), 1) - np.diag(np.full(ny - 1, alpha), -1)
    M_neu[0, 0] = 1.0 + alpha
    M_neu[-1, -1] = 1.0 + alpha
    M_inv = np.linalg.inv(M_neu)

    for _ in range(1500):
        sig = beta_s * wi + float(np.mean(txy))
        gd = (sig - txy) / beta_s
        txx_m = txx + 0.5 * dt * (-txx + (1.0 + a) * gd * txy)
        tyy_m = tyy + 0.5 * dt * (-tyy - (1.0 - a) * gd * txy)
        txy_m = txy + 0.5 * dt * (-txy + gd + 0.5 * ((1.0 + a) * tyy - (1.0 - a) * txx) * gd)
        sig_m = beta_s * wi + float(np.mean(txy_m))
        gd_m = (sig_m - txy_m) / beta_s

        txx = M_inv @ (txx + dt * (-txx_m + (1.0 + a) * gd_m * txy_m))
        tyy = M_inv @ (tyy + dt * (-tyy_m - (1.0 - a) * gd_m * txy_m))
        txy = M_inv @ (txy + dt * (-txy_m + gd_m + 0.5 * ((1.0 + a) * tyy_m - (1.0 - a) * txx_m) * gd_m))

    sig_f = beta_s * wi + float(np.mean(txy))
    gd_f = (sig_f - txy) / beta_s
    max_grad = float(np.max(np.abs(np.gradient(gd_f, y))))
    width = float((np.max(gd_f) - np.min(gd_f)) / max_grad)
    return {"y": y, "gdot": gd_f, "width": width, "plateau": sig_f}


ld_list = np.array([0.025, 0.040, 0.065])
widths, plateaus = [], []
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))

for ld_v in ld_list:
    out_l = measure_djs_interface_width(float(ld_v), ny=88)
    widths.append(out_l["width"])
    plateaus.append(out_l["plateau"])
    print(f"l_d = {ld_v:.3f} | interface width delta_int = {out_l['width']:.4f} (ratio delta/l_d = {out_l['width']/ld_v:.2f}) | Sigma = {out_l['plateau']:.5f}")
    axes[0].plot(out_l["y"], out_l["gdot"], lw=2.0, label=rf"$\ell_d = {ld_v:.3f}$ ($\delta={out_l['width']:.3f}$)")

widths_arr = np.array(widths)
ratios = widths_arr / ld_list
assert np.max(np.abs(ratios - np.mean(ratios))) / np.mean(ratios) < 0.08
assert np.max(plateaus) - np.min(plateaus) < 0.008

axes[0].set_xlabel(r"Gap coordinate $y / H$")
axes[0].set_ylabel(r"Shear rate $\dot{\gamma}(y)$")
axes[0].set_title(r"Shear rate across the interface")
axes[0].legend(fontsize=8)

axes[1].plot(ld_list, widths_arr, "ro-", lw=2.1, ms=7, label=r"Measured $\delta_{\mathrm{int}}$")
axes[1].plot(ld_list, float(np.mean(ratios)) * ld_list, "k--", lw=1.5, label=rf"Proportional fit $\delta \approx {np.mean(ratios):.2f}\,\ell_d$")
axes[1].set_xlabel(r"Stress-diffusion length $\ell_d / H$")
axes[1].set_ylabel(r"Interface thickness $\delta_{\mathrm{int}} / H$")
axes[1].set_title(r"Interface width against $\ell_d$")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** The width of the interface is 0.054, 0.085 and 0.136, that is 2.17, 2.13 and 2.09 times $\ell_d$, while the total stress changes by 0.01 % (from 0.80492 to 0.80481). The stress selected by diffusion therefore has a limit as $\ell_d \to 0$, although a calculation with $\ell_d = 0$ selects no stress (Exercise 2). A grid has to resolve the interface: with a width of about $2\ell_d$, the spacing should be no larger than about $\ell_d/2$.''',
    },
    {
        "num": r'''09''',
        "slug": r'''09_yield_stress_regularization''',
        "title": r'''9. Yield-stress fluids: exact Bingham solutions and the error of regularization''',
        "hook": r'''Toothpaste, cement paste, waxy crude oil and polymer gels flow only when the shear stress exceeds a yield stress. In the Bingham and Herschel–Bulkley models the rate of strain is zero below the yield stress, so the apparent viscosity is infinite there and a general flow solver cannot use the models directly. A common remedy is the regularization of Papanastasiou (1987), $\tau(\dot{\gamma}) = \eta_p\dot{\gamma} + \tau_y(1 - e^{-m\dot{\gamma}})$, which is smooth at zero shear rate.

The regularized fluid has no yield stress: below $\tau_y$ it flows slowly, at a rate of order $1/m$, where the Bingham fluid is at rest. Increasing $m$ reduces this error and makes the equations stiffer. This lecture derives the exact solutions of Bingham flow in a channel and in a pipe, and measures the error of the regularization against them.''',
        "objectives": [
            r'''Derive the exact velocity profiles, plug widths and flow rates of a Bingham fluid in a plane channel and in a pipe (`viscoplastic_admm.buckingham_reiner_exact_1d`).''',
            r'''Compare the regularized profiles of `viscoplastic_admm.papanastasiou_1d_channel` with the exact ones for $m$ between 10 and 1000.''',
            r'''Show that below the yield stress the regularized model flows at the rate $\tau / (\eta_p + m\tau_y)$, which is of order $1/m$.''',
            r'''Relate the error of the flow rate to the stiffness of the regularized equations as $m$ increases.''',
        ],
        "sec1_md": r'''## 1. Exact Bingham flow in a channel and in a pipe

A Bingham material does not deform where the magnitude of the shear stress is at most the yield stress, $\lvert\tau\rvert \leq \tau_y$, and flows with the plastic viscosity $\eta_p$ where it is larger:

$$
\begin{cases}
\dot{\gamma} = 0, & \lvert\tau\rvert \leq \tau_y \\
\tau = \tau_y\operatorname{sign}(\dot{\gamma}) + \eta_p\dot{\gamma}, & \lvert\tau\rvert > \tau_y
\end{cases}
$$

Under a pressure gradient $G = -dp/dz > 0$ the momentum balance gives a shear stress that is linear in the transverse coordinate: $\lvert\tau(y)\rvert = G\lvert y\rvert$ in a plane channel $-H \le y \le H$, and $\tau(r) = \frac{1}{2}G r$ in a pipe of radius $R$. Let $\xi = \tau_y / \tau_w$ be the ratio of the yield stress to the wall stress. For $\xi \geq 1$ there is no flow. For $0 \leq \xi < 1$ the material near the centre, $\lvert y\rvert \leq y_p = \xi H$ or $r \leq r_p = \xi R$, moves as a rigid plug:

| Geometry | Wall stress $\tau_w$ | Half-width or radius of the plug | Flow rate $Q(\xi) / Q _ {\mathrm{Newtonian}}$ |
| :--- | :--- | :--- | :--- |
| Plane channel $[-H, H]$ | $G H$ | $y_p = \min(H, \tau_y/G)$ | $1 - \frac{3}{2}\xi + \frac{1}{2}\xi^3$ |
| Pipe $[0, R]$ | $\frac{1}{2} G R$ | $r_p = \min(R, 2\tau_y/G)$ | $1 - \frac{4}{3}\xi + \frac{1}{3}\xi^4$ (Buckingham–Reiner) |''',
        "demo1_code": r'''heading("Demonstration 1: exact Bingham profiles in a plane channel and in a pipe")
y_slit = np.linspace(-1.0, 1.0, 201)
r_pipe = np.linspace(0.0, 1.0, 121)

slit_yielded = viscoplastic_admm.buckingham_reiner_exact_1d(y_slit, dpdz_neg=2.0, H_or_R=1.0, tau_y=0.7, eta_p=1.0, geometry="planar")
slit_arrest = viscoplastic_admm.buckingham_reiner_exact_1d(y_slit, dpdz_neg=0.6, H_or_R=1.0, tau_y=0.7, eta_p=1.0, geometry="planar")
pipe_yielded = viscoplastic_admm.buckingham_reiner_exact_1d(r_pipe, dpdz_neg=4.0, H_or_R=1.0, tau_y=0.7, eta_p=1.0, geometry="pipe")

print(f"Planar slit (tau_w=2.0 > tau_y=0.7): plug y_p = {slit_yielded['plug_half_width']:.3f}, flux Q = {slit_yielded['flow_rate']:.5f}")
print(f"Planar slit (tau_w=0.6 < tau_y=0.7): plug y_p = {slit_arrest['plug_half_width']:.3f}, flux Q = {slit_arrest['flow_rate']:.5f} (no flow)")
print(f"Circular pipe (tau_w=2.0 > tau_y=0.7): plug r_p = {pipe_yielded['plug_half_width']:.3f}, flux Q = {pipe_yielded['flow_rate']:.5f}")

# Verify exact flat velocity inside [-y_p, +y_p] and exact zero velocity below yield:
plug_mask = np.abs(y_slit) <= slit_yielded["plug_half_width"] - 1e-12
assert np.max(np.abs(np.diff(slit_yielded["velocity"][plug_mask]))) < 1e-15
assert np.all(slit_arrest["velocity"] == 0.0) and slit_arrest["flow_rate"] == 0.0

xi_sweep = np.linspace(0.0, 1.25, 126)
q_norm_slit = [
    viscoplastic_admm.buckingham_reiner_exact_1d(np.array([0.0]), dpdz_neg=2.0, H_or_R=1.0, tau_y=2.0 * x, eta_p=1.0, geometry="planar")["flow_rate"] / (4.0 / 3.0)
    for x in xi_sweep
]
q_norm_pipe = [
    viscoplastic_admm.buckingham_reiner_exact_1d(np.array([0.0]), dpdz_neg=4.0, H_or_R=1.0, tau_y=2.0 * x, eta_p=1.0, geometry="pipe")["flow_rate"] / (math.pi / 2.0)
    for x in xi_sweep
]
assert np.all(np.array(q_norm_slit)[xi_sweep >= 1.0] == 0.0)
assert np.all(np.array(q_norm_pipe)[xi_sweep >= 1.0] == 0.0)

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(slit_yielded["velocity"], y_slit, color="#4d66b3", lw=2.3, label=r"Yielded ($\tau_w = 2.0, y_p = 0.35$)")
axes[0].plot(slit_arrest["velocity"], y_slit, "k--", lw=2.0, label=r"Sub-yield ($\tau_w = 0.6 < \tau_y$, $u \equiv 0$)")
axes[0].axhspan(-0.35, 0.35, color="#e0ecf3", alpha=0.55, label=r"Exact rigid plug ($\dot{\gamma} \equiv 0$)")
axes[0].set_xlabel("Axial velocity $u(y)$")
axes[0].set_ylabel("Channel coordinate $y / H$")
axes[0].set_title(r"Velocity in a plane channel")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

axes[1].plot(xi_sweep, q_norm_slit, color="#4d66b3", lw=2.2, label=r"Planar slit $1 - \frac{3}{2}\xi + \frac{1}{2}\xi^3$")
axes[1].plot(xi_sweep, q_norm_pipe, color="#b82531", lw=2.2, label=r"Circular pipe $1 - \frac{4}{3}\xi + \frac{1}{3}\xi^4$")
axes[1].axvline(1.0, color="black", ls=":", lw=1.3, label=r"No flow at $\xi = \tau_y/\tau_w = 1$")
axes[1].set_xlabel(r"Dimensionless yield ratio $\xi = \tau_y / \tau_w$")
axes[1].set_ylabel(r"Normalized flux $Q / Q_{\mathrm{Newtonian}}$")
axes[1].set_title(r"Flow rate against $\tau_y/\tau_w$")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** In the Bingham model the edge of the plug, $\lvert y\rvert = y_p$, is where $du/dy$ reaches zero with the finite curvature $-G/\eta_p$, and the flow rate $Q(\xi)$ is exactly zero for $\xi \geq 1$.

---

## 2. The Papanastasiou regularization

To obtain a stress that is a smooth function of the shear rate, which a general flow solver requires, Papanastasiou (1987) introduced a parameter $m > 0$ with the dimension of time:

$$
\tau_{\mathrm{Pap}}(\dot{\gamma}) = \eta_p\dot{\gamma} + \tau_y\bigl(1 - e^{-m\dot{\gamma}}\bigr) \quad (\dot{\gamma} \geq 0), \qquad \lim_{\dot{\gamma} \to 0^+} \frac{\tau_{\mathrm{Pap}}(\dot{\gamma})}{\dot{\gamma}} = \eta_p + m\tau_y < \infty
$$

The regularized stress $\tau _ {\mathrm{Pap}}(\dot{\gamma})$ increases monotonically from zero, with the finite initial slope $\eta_p + m\tau_y$. The shear rate in a channel is then zero at the centreline alone, and the rigid plug is replaced by a region in which the velocity profile is curved.''',
        "demo2_code": r'''heading("Demonstration 2: regularized profiles against the exact plug for several values of m")
y_d2 = np.linspace(-1.0, 1.0, 161)
exact_d2 = viscoplastic_admm.buckingham_reiner_exact_1d(y_d2, dpdz_neg=2.0, H_or_R=1.0, tau_y=0.8, eta_p=1.0, geometry="planar")
m_values = [8.0, 30.0, 150.0, 800.0]
cols_m = ["#b82531", "#e48066", "#4d99bf", "#4d66b3"]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(exact_d2["velocity"], y_d2, "k-", lw=2.5, label="Exact Bingham ($y_p = 0.40$)")
exact_gdot = np.maximum(0.0, 2.0 * np.abs(y_d2) - 0.8)
axes[1].plot(y_d2, exact_gdot, "k-", lw=2.5, label=r"Exact $\dot{\gamma}(y)$ ($0$ on $[-0.4, 0.4]$)")

plug_core_mask = (np.abs(y_d2) > 0.02) & (np.abs(y_d2) <= 0.38)
vel_errors = []

for mv, col in zip(m_values, cols_m):
    pap = viscoplastic_admm.papanastasiou_1d_channel(y_d2, dpdz_neg=2.0, H_half=1.0, tau_y=0.8, eta_p=1.0, m_reg=mv)
    v_err = float(np.max(np.abs(pap["velocity"] - exact_d2["velocity"])))
    core_leak_gdot = float(np.max(pap["apparent_shear_rate"][plug_core_mask]))
    vel_errors.append(v_err)
    print(f"m = {mv:6.1f} | max |u_Pap - u_exact| = {v_err:.5f} | max shear rate inside the core = {core_leak_gdot:.5f}")
    assert core_leak_gdot > 0.0  # Never truly zero inside (0, y_p]
    axes[0].plot(pap["velocity"], y_d2, "--", lw=1.8, color=col, label=f"Papanastasiou $m = {mv:.0f}$")
    axes[1].plot(y_d2, pap["apparent_shear_rate"], "--", lw=1.8, color=col, label=f"$m = {mv:.0f}$")

assert vel_errors[0] > vel_errors[1] > vel_errors[2] > vel_errors[3]

axes[0].set_xlabel("Velocity $u(y)$")
axes[0].set_ylabel("Channel coordinate $y / H$")
axes[0].set_title(r"Velocity")
axes[0].legend(fontsize=8)

axes[1].axvspan(-0.4, 0.4, color="#eef3f7", alpha=0.7)
axes[1].set_xlabel("Channel coordinate $y / H$")
axes[1].set_ylabel(r"Apparent shear rate $\dot{\gamma}(y)$")
axes[1].set_title(r"Shear rate")
axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** Even at $m = 150$ the regularized solution of `papanastasiou_1d_channel` has a non-zero strain rate everywhere in the core $[-y_p, +y_p]$. A yield surface defined by a threshold $\dot{\gamma} < \epsilon$ then depends on the threshold and on $m$ (Frigaard and Nouar, 2005).

---

## 3. Creep of the regularized model below the yield stress

The most serious error of the regularization appears when the wall stress is below the yield stress. Consider a channel loaded to $\tau_w = 0.8\,\tau_y$: the Bingham material does not move, $u(y) = 0$. In the regularized model the material creeps at a rate of order $m^{-1}$: near the centreline ($m\dot{\gamma} \ll 1$) the linear tangent $1 - e^{-m\dot{\gamma}} \approx m\dot{\gamma}$ gives a Newtonian viscosity $\eta_p + m\tau_y$, while at the wall ($G H = 0.8\tau_y$) the full balance $\eta_p\dot{\gamma} _ w + \tau_y(1 - e^{-m\dot{\gamma} _ w}) = 0.8\tau_y$ yields the large-$m$ root $\dot{\gamma} _ w \approx -\ln(1 - 0.8)/m = \ln(5)/m$, nearly twice the zero-rate linear tangent:

$$
\dot{\gamma}_{\mathrm{Pap}}(H) \approx \frac{\ln 5}{m} = \mathcal{O}(m^{-1}), \qquad \dot{\gamma}_{\mathrm{tan}}(y) = \frac{G\lvert y\rvert}{\eta_p + m\tau_y} \quad (\text{for } G H = 0.8\tau_y < \tau_y)
$$''',
        "demo3_code": r'''heading("Demonstration 3: creep below the yield stress at a wall stress of 0.8 tau_y")
tau_y_d3, eta_p_d3, H_d3 = 1.0, 1.0, 1.0
G_sub = 0.8 * tau_y_d3 / H_d3  # Wall stress = 0.8 * tau_y < tau_y

exact_sub = viscoplastic_admm.buckingham_reiner_exact_1d(np.linspace(-1.0, 1.0, 41), dpdz_neg=G_sub, H_or_R=H_d3, tau_y=tau_y_d3, eta_p=eta_p_d3)
assert np.all(exact_sub["velocity"] == 0.0)

m_grid = np.geomspace(10.0, 1.0e4, 13)
u_creep_center, gdot_creep_wall, gdot_asymp = [], [], []
y_probe = np.array([0.0, H_d3])

for mv in m_grid:
    p_sub = viscoplastic_admm.papanastasiou_1d_channel(y_probe, dpdz_neg=G_sub, H_half=H_d3, tau_y=tau_y_d3, eta_p=eta_p_d3, m_reg=mv)
    u_creep_center.append(float(p_sub["velocity"][0]))
    gdot_creep_wall.append(float(p_sub["apparent_shear_rate"][1]))
    gdot_asymp.append(p_sub["subyield_linear_tangent_at_0p8_tauy"])
    assert math.isclose(p_sub["subyield_creep_rate_at_0p8_tauy"], float(p_sub["apparent_shear_rate"][1]), rel_tol=1e-9)

u_creep_center = np.array(u_creep_center)
gdot_creep_wall = np.array(gdot_creep_wall)
gdot_linear_tangent = np.array(gdot_asymp)
# Exact transcendental large-m root of 1 - exp(-m * gdot_w) == 0.8 is gdot_w = -ln(1 - 0.8) / m = ln(5) / m:
gdot_exact_trans = math.log(5.0) / m_grid

slope_m = float(np.polyfit(np.log(m_grid[m_grid >= 200.0]), np.log(u_creep_center[m_grid >= 200.0]), 1)[0])
print(f"Exact Bingham velocity at tau_w = 0.8*tau_y : {np.max(exact_sub['velocity']):.1f} (identically zero)")
print(f"Papanastasiou creep u(0) at m = 20          : {u_creep_center[1]:.4e} | at m = 10^4: {u_creep_center[-1]:.4e}")
print(f"Asymptotic log-log slope d(ln u_creep)/d(ln m): {slope_m:+.4f} (exact theory = -1.0000)")

assert abs(slope_m - (-1.0)) < 0.015
assert np.allclose(gdot_creep_wall[m_grid >= 500.0], gdot_exact_trans[m_grid >= 500.0], rtol=0.02)
assert np.all(gdot_creep_wall[m_grid >= 500.0] > 1.9 * gdot_linear_tangent[m_grid >= 500.0])

fig, ax = plt.subplots(figsize=(7.4, 4.1))
ax.loglog(m_grid, gdot_creep_wall, "ro-", lw=2.0, ms=5, label=r"Root-solved wall creep rate $\dot{\gamma}_w$")
ax.loglog(m_grid, gdot_exact_trans, "k--", lw=1.6, label=r"Exact asymptote $-\ln(1-0.8)/m = \ln(5)/m$")
ax.loglog(m_grid, gdot_linear_tangent, "g:", lw=1.6, label=r"Zero-rate tangent $0.8\tau_y / (\eta_p + m\tau_y)$")
ax.loglog(m_grid, u_creep_center, "bs-", lw=2.0, ms=5, label=r"Centreline creep velocity $u_{\mathrm{Pap}}(0)$")
ax.set_xlabel(r"Papanastasiou regularization parameter $m$ [s]")
ax.set_ylabel("Motion below the yield stress")
ax.set_title(r"Motion below the yield stress ($\tau_w = 0.8\,\tau_y$)")
ax.legend(fontsize=8)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** The creep is of order $1/m$, so it could be made negligible with a very large $m$. Section 4 shows the cost: in a flow solver, the ratio of the largest to the smallest viscosity is $\eta _ {\max}/\eta _ {\min} = 1 + m\tau_y/\eta_p$.

---

## 4. Error of the flow rate against stiffness

Where the material should be unyielded ($\dot{\gamma} \approx 0$), the slope of the regularized stress, which enters the Jacobian of a Newton iteration, is $d\tau _ {\mathrm{Pap}}/d\dot{\gamma}\big| _ 0 = \eta_p + m\tau_y$. In the yielded layers near the walls the slope is about $\eta_p$. The ratio of the two grows linearly with $m$:

$$
\kappa_{\mathrm{constit}}(m) = \frac{(d\tau_{\mathrm{Pap}}/d\dot{\gamma})_{\dot{\gamma}=0}}{(d\tau_{\mathrm{Pap}}/d\dot{\gamma})_{\dot{\gamma}\to\infty}} = 1 + \frac{m\,\tau_y}{\eta_p}
$$''',
        "demo4_code": r'''heading("Demonstration 4: error of the flow rate against stiffness")
m_pareto = np.geomspace(5.0, 1000.0, 12)
y_q = np.linspace(-1.0, 1.0, 201)
ex_q = viscoplastic_admm.buckingham_reiner_exact_1d(y_q, dpdz_neg=2.0, H_or_R=1.0, tau_y=1.0, eta_p=1.0, geometry="planar")

rel_q_err, cond_ratio = [], []
for mv in m_pareto:
    p_q = viscoplastic_admm.papanastasiou_1d_channel(y_q, dpdz_neg=2.0, H_half=1.0, tau_y=1.0, eta_p=1.0, m_reg=mv)
    q_pap = float(trapezoid(p_q["velocity"], y_q))
    rel_q_err.append(abs(q_pap - ex_q["flow_rate"]) / ex_q["flow_rate"])
    cond_ratio.append(1.0 + mv * 1.0 / 1.0)

rel_q_err = np.array(rel_q_err)
cond_ratio = np.array(cond_ratio)
product_invariant = rel_q_err[-4:] * cond_ratio[-4:]
print(f"m = {m_pareto[0]:6.1f} -> relative flux err = {100*rel_q_err[0]:6.2f}%, stiffness ratio = {cond_ratio[0]:7.1f}")
print(f"m = {m_pareto[-1]:6.1f} -> relative flux err = {100*rel_q_err[-1]:6.3f}%, stiffness ratio = {cond_ratio[-1]:7.1f}")
print(f"Asymptotic (error * stiffness) product on large m: {product_invariant.round(3).tolist()}")

assert rel_q_err[-1] < 1.5e-3 and cond_ratio[-1] > 1000.0
assert np.max(product_invariant) / np.min(product_invariant) < 1.12

fig, ax = plt.subplots(figsize=(7.4, 4.1))
sc_plot = ax.scatter(cond_ratio, 100.0 * rel_q_err, c=np.log10(m_pareto), cmap="josey2024", s=65, zorder=4)
ax.plot(cond_ratio, 100.0 * rel_q_err, "k-", lw=1.3, alpha=0.6)
ax.set_xscale("log")
ax.set_yscale("log")
plt.colorbar(sc_plot, ax=ax, label=r"$\log_{10}(m)$")
ax.set_xlabel(r"Tangent viscosity condition ratio $\kappa_{\mathrm{constit}} = 1 + m\tau_y/\eta_p$")
ax.set_ylabel("Relative volumetric flux error [%]")
ax.set_title(r"Flow-rate error against viscosity ratio")
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The function `viscoplastic_admm.papanastasiou_1d_channel` solves, at each point, $f(\dot{\gamma}) = \eta_p\dot{\gamma} + \tau_y(1 - e^{-m\dot{\gamma}}) - \lvert\tau(y)\rvert = 0$ with Newton's method. The function $f$ is increasing and concave: $f(0) = -\lvert\tau\rvert \leq 0$, $f'(\dot{\gamma}) = \eta_p + m\tau_y e^{-m\dot{\gamma}} > 0$ and $f''(\dot{\gamma}) = -m^2\tau_y e^{-m\dot{\gamma}} < 0$. The iteration starts from $\max\bigl(\lvert\tau\rvert/(\eta_p + m\tau_y),\, (\lvert\tau\rvert - \tau_y)/\eta_p\bigr)$, which is a lower bound of the root, and converges to rounding error in fewer than 8 iterations for any value of $m$.

### Check against the package

The cell below prints the source of `papanastasiou_1d_channel`, repeats the calculation with a vectorized Newton iteration and Simpson's rule in NumPy, and checks that the residual of the equation is below $10^{-14}$ at every point and that the profile approaches that of `buckingham_reiner_exact_1d` as $m$ increases.''',
        "inside_code": r'''heading("Inside the algorithm: the root solver of the regularized model")
print(show_source(viscoplastic_admm.papanastasiou_1d_channel))


def standalone_papanastasiou_rates(tau_abs: np.ndarray, tau_y: float, eta_p: float, m_reg: float) -> np.ndarray:
    """Vectorized NumPy Newton solver for eta_p * g + tau_y * (1 - exp(-m * g)) == tau_abs."""
    g = np.maximum(tau_abs / (eta_p + m_reg * tau_y), np.maximum(0.0, (tau_abs - tau_y) / eta_p))
    for _ in range(25):
        em = np.exp(-np.minimum(700.0, m_reg * g))
        res = eta_p * g + tau_y * (1.0 - em) - tau_abs
        jac = eta_p + m_reg * tau_y * em
        g = np.maximum(0.0, g - res / jac)
    return np.where(tau_abs <= 1e-15, 0.0, g)


y_in = np.linspace(-1.0, 1.0, 101)
tau_in = 2.4 * np.abs(y_in)
g_vec = standalone_papanastasiou_rates(tau_in, tau_y=0.9, eta_p=1.2, m_reg=250.0)
lib_in = viscoplastic_admm.papanastasiou_1d_channel(y_in, dpdz_neg=2.4, H_half=1.0, tau_y=0.9, eta_p=1.2, m_reg=250.0)

# Integrate du/dy = -gdot(y) from the wall inward on the upper half [0, 1] by composite Simpson's rule:
y_half = np.linspace(0.0, 1.0, 201)
g_half = standalone_papanastasiou_rates(2.4 * y_half, tau_y=0.9, eta_p=1.2, m_reg=250.0)
h_s = float(y_half[1] - y_half[0])
w_s = np.ones_like(y_half)
w_s[1:-1:2] = 4.0
w_s[2:-2:2] = 2.0
u_center_simpson = float(np.sum(w_s * g_half) * h_s / 3.0)

# Check convergence toward exact Bingham profile as m increases:
br_ref_in = viscoplastic_admm.buckingham_reiner_exact_1d(y_in, dpdz_neg=2.4, H_or_R=1.0, tau_y=0.9, eta_p=1.2, geometry="planar")
m_conv_errs = [
    float(np.max(np.abs(viscoplastic_admm.papanastasiou_1d_channel(y_in, dpdz_neg=2.4, H_half=1.0, tau_y=0.9, eta_p=1.2, m_reg=mv)["velocity"] - br_ref_in["velocity"])))
    for mv in (20.0, 250.0, 1000.0)
]

eq_residual = float(np.max(np.abs(1.2 * g_vec + 0.9 * (1.0 - np.exp(-250.0 * g_vec)) - tau_in)))
diff_lib = float(np.max(np.abs(g_vec - lib_in["apparent_shear_rate"])))
print(f"Max constitutive residual = {eq_residual:.3e} | max |vectorized - package| = {diff_lib:.3e}")
print(f"Simpson u(0) = {u_center_simpson:.6f} against package = {lib_in['velocity'][50]:.6f}")
print(f"Max |u_Pap - u_Bingham| for m = 20, 250, 1000 : {[round(e, 5) for e in m_conv_errs]}")
assert eq_residual < 1e-14
assert diff_lib < 1e-13
assert abs(u_center_simpson - float(lib_in["velocity"][50])) < 5e-5
assert m_conv_errs[0] > m_conv_errs[1] > m_conv_errs[2]''',
        "check_code": r'''heading("Self-check for the exercises")
assert np.all(slit_arrest["velocity"] == 0.0) and slit_arrest["flow_rate"] == 0.0
assert vel_errors[0] > vel_errors[1] > vel_errors[2] > vel_errors[3]
assert abs(slope_m - (-1.0)) < 0.015
assert eq_residual < 1e-14 and diff_lib < 1e-13
print("All checks passed.")''',
        "ex1_problem": r'''Check the Buckingham–Reiner flow rate in a pipe, $Q _ {\mathrm{pipe}} = \frac{\pi G R^4}{8\eta_p}(1 - \frac{4}{3}\xi + \frac{1}{3}\xi^4)$ with $\xi$ the ratio of the yield stress to the wall stress, by numerical integration of $2\pi\int_0^R r\,u(r)\,dr$ for $\xi \in \lbrace 0.0, 0.25, 0.5, 0.8, 1.05 \rbrace$. Compare the fraction of the cross-section occupied by the plug in a pipe and in a plane channel at the same $\xi$.''',
        "ex1_code": r'''heading("Exercise 1: the Buckingham-Reiner flow rate by quadrature")
r_dense = np.linspace(0.0, 1.0, 4001)
G_p, R_p, eta_p_e1 = 4.0, 1.0, 1.0  # tau_w = 0.5 * G * R = 2.0
xi_tests = [0.0, 0.25, 0.50, 0.80, 1.05]

q_formula, q_quad = [], []
for xi_v in xi_tests:
    ty = xi_v * (0.5 * G_p * R_p)
    res_p = viscoplastic_admm.buckingham_reiner_exact_1d(r_dense, dpdz_neg=G_p, H_or_R=R_p, tau_y=ty, eta_p=eta_p_e1, geometry="pipe")
    q_num = float(2.0 * math.pi * trapezoid(r_dense * res_p["velocity"], r_dense))
    q_formula.append(res_p["flow_rate"])
    q_quad.append(q_num)
    print(f"xi = {xi_v:4.2f} | Buckingham-Reiner Q = {res_p['flow_rate']:8.5f} | 2*pi*int(r*u dr) = {q_num:8.5f} | plug area frac = {min(1.0, xi_v)**2:.3f}")

assert np.allclose(q_formula, q_quad, rtol=1e-6, atol=1e-8)
assert q_formula[-1] == 0.0

xi_c = np.linspace(0.0, 1.0, 200)
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
for xv in [0.0, 0.35, 0.70]:
    rp_prof = viscoplastic_admm.buckingham_reiner_exact_1d(r_dense, dpdz_neg=G_p, H_or_R=R_p, tau_y=2.0 * xv, eta_p=1.0, geometry="pipe")
    axes[0].plot(r_dense, rp_prof["velocity"], lw=2.0, label=rf"$\xi = {xv:.2f}$ ($r_p = {xv:.2f}$)")
axes[0].set_xlabel("Radial coordinate $r / R$")
axes[0].set_ylabel("Axial pipe velocity $u(r)$")
axes[0].set_title(r"Velocity in a pipe")
axes[0].legend(fontsize=8)

axes[1].plot(xi_c, xi_c, "b-", lw=2.0, label=r"Planar plug fraction $y_p / H = \xi$")
axes[1].plot(xi_c, xi_c**2, "r-", lw=2.0, label=r"Pipe plug area fraction $(r_p/R)^2 = \xi^2$")
axes[1].set_xlabel(r"Yield ratio $\xi = \tau_y / \tau_w$")
axes[1].set_ylabel("Unyielded cross-sectional area fraction")
axes[1].set_title(r"Unyielded fraction of the cross-section")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** Integration by parts gives $2\pi\int_0^R r\,u(r)\,dr = \pi\int _ {\xi R}^R r^2\bigl(-\frac{du}{dr}\bigr)dr = \frac{\pi}{\eta_p}\int _ {\xi R}^R r^2\bigl(\frac{1}{2}G r - \tau_y\bigr)dr$. Evaluating $\frac{1}{8}G r^4 - \frac{1}{3}\tau_y r^3$ at the two limits with $\tau_y = \frac{1}{2}G\xi R$ gives $\frac{G R^4}{8}(1 - \frac{4}{3}\xi + \frac{1}{3}\xi^4)$. The quadrature reproduces the formula to the five digits printed, and the flow rate is zero for $\xi \ge 1$. The plug occupies the fraction $\xi^2$ of the cross-section of a pipe (0.25 at $\xi = 0.5$) and the fraction $\xi$ of a plane channel.''',
        "ex2_problem": r'''A layer of gel between vertical walls ($H = 0.01\text{ m}$, $\tau_y = 45\text{ Pa}$, $\eta_p = 12\text{ Pa}\cdot\text{s}$) is loaded by its own weight, $\rho g = 3600\text{ N/m}^3$, so that the wall stress is $\tau_w = 36\text{ Pa} = 0.8\,\tau_y$. A Bingham fluid does not move under this load. Compute the displacement of the centreline after $2\text{ h} = 7200\text{ s}$ that the Papanastasiou regularization predicts for $m \in \lbrace 10, 50, 250 \rbrace\text{ s}$.''',
        "ex2_code": r'''heading("Exercise 2: creep of the regularized model below the yield stress")
H_col = 0.01       # [m]
tau_y_col = 45.0   # [Pa] (CARBOPOL_EVP)
eta_p_col = 12.0   # [Pa*s]
G_grav = 3600.0    # [N/m^3] -> tau_w = G_grav * H_col = 36.0 Pa == 0.8 * tau_y
t_hold = 7200.0    # 2 hours [s]
y_col = np.linspace(-H_col, H_col, 121)

ex_col = viscoplastic_admm.buckingham_reiner_exact_1d(y_col, dpdz_neg=G_grav, H_or_R=H_col, tau_y=tau_y_col, eta_p=eta_p_col, geometry="planar")
slump_exact_mm = float(np.max(ex_col["velocity"]) * t_hold * 1e3)
assert slump_exact_mm == 0.0

m_holds = [10.0, 50.0, 250.0]
slumps_mm = []
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
axes[0].plot(ex_col["velocity"] * t_hold * 1e3, y_col * 1e3, "k-", lw=2.5, label="Exact Bingham (no displacement)")

for mv in m_holds:
    pap_col = viscoplastic_admm.papanastasiou_1d_channel(y_col, dpdz_neg=G_grav, H_half=H_col, tau_y=tau_y_col, eta_p=eta_p_col, m_reg=mv)
    disp_mm = pap_col["velocity"] * t_hold * 1e3
    slumps_mm.append(float(np.max(disp_mm)))
    print(f"Papanastasiou m = {mv:5.1f} s | 2-hour centreline slump = {np.max(disp_mm):7.2f} mm (true Bingham = 0.00 mm)")
    axes[0].plot(disp_mm, y_col * 1e3, "--", lw=2.0, label=f"Papanastasiou $m = {mv:.0f}$ s")

assert slumps_mm[0] > 200.0  # Over 200 mm (20 cm) of false drainage at m = 10 s
assert slumps_mm[0] > slumps_mm[1] > slumps_mm[2] > 5.0

axes[0].set_xlabel("Displacement after 2 hours [mm]")
axes[0].set_ylabel("Slot transverse position $y$ [mm]")
axes[0].set_title(r"Displacement after 2 h")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

axes[1].bar([f"$m={m:.0f}$ s" for m in m_holds] + ["Exact\nBingham"], slumps_mm + [0.0], color=["#b82531", "#e48066", "#f5aa89", "#4d99bf"])
axes[1].set_ylabel("Centreline displacement after 2 hours [mm]")
axes[1].set_title(r"Centreline displacement")
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The regularized model has a finite viscosity of about $\eta_p + m\tau_y$ at small shear rates and flows under any stress. In 2 h the centreline moves 4.0 m, 0.85 m and 0.17 m for the three values of $m$: the displacement is roughly inversely proportional to $m$ and does not vanish. For a question in which the fluid has to stay at rest for a long time (storage, a pipeline that has been stopped, a printed layer before it sets), the regularized model gives a qualitatively wrong answer, and a method without regularization (Lecture 10) or an elastoviscoplastic model (Lecture 11) is needed.''',
        "ex3_problem": r'''Write `herschel_bulkley_planar_exact(y_grid, dpdz_neg, H_half, tau_y, K_hb, n_hb)` in NumPy from the exact velocity profile of a Herschel–Bulkley fluid, $\lvert\tau\rvert = \tau_y + K\dot{\gamma}^n$, in a plane channel. Check that (1) it agrees with `buckingham_reiner_exact_1d` for $n = 1$, (2) the velocity is zero when $G H \leq \tau_y$, and (3) for the assumed parameters `CARBOPOL_EVP` ($\tau_y = 45\text{ Pa}, K = 12\text{ Pa}\cdot\text{s}^n, n = 0.42$) the plug has the expected width.''',
        "ex3_code": r'''heading("Exercise 3: exact Herschel-Bulkley flow in a plane channel")


def herschel_bulkley_planar_exact(
    y_grid: np.ndarray, dpdz_neg: float, H_half: float, tau_y: float, K_hb: float, n_hb: float
) -> dict:
    """Exact unregularized planar Herschel-Bulkley velocity & flux on [-H_half, +H_half]."""
    y = np.asarray(y_grid, dtype=float).ravel()
    G = float(dpdz_neg)
    H = float(H_half)
    tau_w = G * H
    y_p = min(H, tau_y / G) if G > 0.0 else H
    if tau_w <= tau_y or G == 0.0:
        return {"y": y, "velocity": np.zeros_like(y), "plug_half_width": float(y_p), "flow_rate": 0.0}

    p_exp = (n_hb + 1.0) / n_hb
    pref = (n_hb / (n_hb + 1.0)) / (G * (K_hb ** (1.0 / n_hb)))
    excess_wall = (tau_w - tau_y) ** p_exp
    excess_y = (np.maximum(0.0, G * np.abs(y) - tau_y)) ** p_exp
    u = pref * (excess_wall - excess_y)

    # Exact integrated volumetric flow rate across [-H, +H]:
    xi = tau_y / tau_w
    q_flux = 2.0 * (n_hb / (n_hb + 1.0)) * (H**2) * (((tau_w - tau_y) / K_hb) ** (1.0 / n_hb)) * (
        1.0 - (1.0 - xi) / ((2.0 * n_hb + 1.0) / n_hb)
    ) * (1.0 - xi) + 2.0 * y_p * float(pref * excess_wall)
    # Verify/compute exact integral cleanly via analytical antiderivative of (excess_wall - excess_y):
    q_exact = 2.0 * pref * (H * excess_wall - (n_hb / (2.0 * n_hb + 1.0)) * ((tau_w - tau_y) ** (p_exp + 1.0)) / G)
    _ = q_flux
    return {"y": y, "velocity": u, "plug_half_width": float(y_p), "flow_rate": float(q_exact)}


y_hb = np.linspace(-1.0, 1.0, 401)
# 1. Exact reduction to Bingham at n_hb == 1.0:
hb_n1 = herschel_bulkley_planar_exact(y_hb, dpdz_neg=2.5, H_half=1.0, tau_y=0.75, K_hb=1.4, n_hb=1.0)
br_ref = viscoplastic_admm.buckingham_reiner_exact_1d(y_hb, dpdz_neg=2.5, H_or_R=1.0, tau_y=0.75, eta_p=1.4, geometry="planar")
assert np.allclose(hb_n1["velocity"], br_ref["velocity"], rtol=1e-13, atol=1e-13)
assert np.isclose(hb_n1["flow_rate"], br_ref["flow_rate"], rtol=1e-13)

# 2. Exact sub-yield arrest:
hb_sub = herschel_bulkley_planar_exact(y_hb, dpdz_neg=0.5, H_half=1.0, tau_y=0.75, K_hb=1.4, n_hb=0.42)
assert np.all(hb_sub["velocity"] == 0.0) and hb_sub["flow_rate"] == 0.0

# 3. CARBOPOL_EVP benchmark comparison across power-law indices n in {0.42, 0.70, 1.0, 1.3}:
carb_db = constants_benchmarks.BENCHMARK_FLUIDS_DB["CARBOPOL_EVP"]
y_slot = np.linspace(-0.01, 0.01, 401)
fig, ax = plt.subplots(figsize=(7.4, 4.1))
for n_val, col in [(carb_db["n_hb"], "#b82531"), (0.70, "#e48066"), (1.00, "#4d66b3"), (1.30, "#4d99bf")]:
    sol_n = herschel_bulkley_planar_exact(y_slot, dpdz_neg=9000.0, H_half=0.01, tau_y=carb_db["tau_y_Pa"], K_hb=carb_db["K_hb_Pasn"], n_hb=n_val)
    q_trap = float(trapezoid(sol_n["velocity"], y_slot))
    assert np.isclose(sol_n["flow_rate"], q_trap, rtol=1e-4)
    u_norm = sol_n["velocity"] / np.max(sol_n["velocity"])
    print(f"n_hb = {n_val:.2f} | plug half-width y_p = {sol_n['plug_half_width']*1e3:.2f} mm | exact flux Q = {sol_n['flow_rate']:.4e} m^2/s")
    ax.plot(u_norm, y_slot * 1e3, lw=2.1, color=col, label=rf"$n = {n_val:.2f}$ ($u_{{\max}}={1e3*np.max(sol_n['velocity']):.1f}$ mm/s)")

ax.axhspan(-5.0, 5.0, color="#eef3f7", alpha=0.6, label="Exact rigid plug ($y_p = 5.0$ mm)")
ax.set_xlabel(r"Normalized velocity $u(y) / u_{\max}$")
ax.set_ylabel("Slot coordinate $y$ [mm]")
ax.set_title(r"Herschel–Bulkley velocity profiles")
ax.legend(fontsize=8)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** The edge of the plug is where the shear stress $G\lvert y\rvert$ equals the yield stress, $y_p = \tau_y / G = 5.00$ mm here; it does not depend on $K$ or on $n$. The index $n$ changes the flow outside the plug: at the same pressure gradient the flow rate per unit width is $6.1\times10^{-4}\ \mathrm{m^2/s}$ for $n = 0.42$ and $1.3\times10^{-4}\ \mathrm{m^2/s}$ for $n = 1.3$.''',
    },
    {
        "num": r'''10''',
        "slug": r'''10_augmented_lagrangian_bingham_duct''',
        "title": r'''10. The augmented Lagrangian method for Bingham flow in a square duct''',
        "hook": r'''In a plane channel the momentum balance gives the position of the yield surface directly, $y_p = \tau_y / G$. In a duct of square cross-section it does not: the yielded and unyielded regions are part of the solution. A plug moves in the centre, and the fluid in the four corners is at rest. A plane channel flows at any Bingham number $\mathrm{Bn} = \tau_y/(G H)$ below 1, while a square duct stops at $\mathrm{Bn} _ {\mathrm{crit}} = \frac{2}{2 + \sqrt{\pi}} \approx 0.5302$, a result of Mosolov and Miasnikov (1965).

The flow minimizes a functional that is not differentiable where the rate of strain is zero. The augmented Lagrangian method (reviewed by Dean, Glowinski and Guidoboni, 2007; the same algorithm is known in optimization as the alternating direction method of multipliers, ADMM) splits the minimization into a linear Poisson problem and a local step with a solution in closed form, and needs no regularization. This lecture derives the method and applies it to the square duct.''',
        "objectives": [
            r'''Write Bingham flow in a duct as a minimization problem and derive the three steps of the augmented Lagrangian method: a Poisson problem solved with the discrete sine transform, a shrinkage step, and an update of the multiplier (`viscoplastic_admm.solve_2d_duct_bingham_admm`).''',
            r'''Check the Newtonian limit ($\mathrm{Bn} = 0$) against the series solution for a square duct, $Q \approx 0.562308$.''',
            r'''Compute the central plug and the stagnant corners at $\mathrm{Bn} = 0.32$.''',
            r'''Check that the flow stops at $\mathrm{Bn} _ {\mathrm{crit}} = 2/(2 + \sqrt{\pi})$ (`MOSOLOV_SQUARE_DUCT_BN_CRIT`).''',
        ],
        "sec1_md": r'''## 1. The augmented Lagrangian method and its three steps

The axial velocity $u(x, y)$ of steady Bingham flow in a square duct $\Omega = [-H, H]^2$, with $u = 0$ on the walls, is the unique minimizer of a convex functional that is not differentiable where the rate of strain vanishes:

$$
\min_{u \in H_0^1(\Omega)} \int_\Omega \left[\frac{\eta_p}{2}\lVert\nabla u\rVert_2^2 + \tau_y\lVert\nabla u\rVert_2 - G\,u\right]dx\,dy
$$

The augmented Lagrangian method introduces the rate of strain as a separate field, $\mathbf{d} = \nabla u$, with a multiplier $\boldsymbol{\lambda}$, which is the plastic stress ($\lVert\boldsymbol{\lambda}\rVert_2 \le \tau_y$), and a penalty parameter $r > 0$. The nonlinearity is then separated from the differential operator, and each iteration has three steps (with Boyd over-relaxation $\mathbf{g} _ {\mathrm{rel}}^{k+1} = \alpha _ {\mathrm{rel}}\nabla_h u^{k+1} + (1 - \alpha _ {\mathrm{rel}})\mathbf{d}^k$, $\alpha _ {\mathrm{rel}} = 1.5$):
1. Velocity. Solve the linear problem $-(\eta_p + r)\nabla_h^2 u^{k+1} = G - \nabla_h^\top(\boldsymbol{\lambda}^k - r\,\mathbf{d}^k)$, which has constant coefficients, with one two-dimensional discrete sine transform.
2. Rate of strain. At each point, without regularization:

$$
\mathbf{s} = \boldsymbol{\lambda}^k + r\,\mathbf{g}_{\mathrm{rel}}^{k+1}, \qquad \mathbf{d}^{k+1} = \frac{1}{r}\max\!\left(0,\; 1 - \frac{\tau_y}{\lVert\mathbf{s}\rVert_2}\right)\mathbf{s}
$$

3. Multiplier. $\boldsymbol{\lambda}^{k+1} = \boldsymbol{\lambda}^k + r(\mathbf{g} _ {\mathrm{rel}}^{k+1} - \mathbf{d}^{k+1})$.

Wherever $\lVert\mathbf{s}\rVert_2 \leq \tau_y$, the second step sets $\mathbf{d}^{k+1}$ to exactly zero: this is how the method represents unyielded material.

The first test is the Newtonian case, $\tau_y = 0$ ($\mathrm{Bn} = 0$), on $[-1, 1]^2$ with $G = 1$ and $\eta_p = 1$, for which the flow rate is known as a series:

$$
Q_{\mathrm{Boussinesq}} = \frac{16\,G\,H^4}{12\,\eta_p}\left[1 - \frac{192}{\pi^5}\sum_{m=0}^\infty \frac{\tanh\bigl((2m+1)\pi/2\bigr)}{(2m+1)^5}\right] \approx 0.5623081
$$''',
        "demo1_code": r'''heading("Demonstration 1: Newtonian flow in a square duct against the series solution")
m_idx = np.arange(0, 40, dtype=float)
odd = 2.0 * m_idx + 1.0
q_boussinesq = (16.0 / 12.0) * (1.0 - (192.0 / (math.pi**5)) * float(np.sum(np.tanh(0.5 * math.pi * odd) / (odd**5))))

grids = [16, 32, 64]
q_errs = []
for ng in grids:
    sol0 = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=ng, ny=ng, H_half=1.0, dpdz_neg=1.0, tau_y=0.0, eta_p=1.0, r_aug=0.05, max_iter=25, tol=1e-10)
    err = abs(sol0["flow_rate"] - q_boussinesq) / q_boussinesq
    q_errs.append(err)
    print(f"Grid {ng:2d}x{ng:2d} | ADMM Q = {sol0['flow_rate']:.7f} | series solution = {q_boussinesq:.7f} | rel err = {err:.3e}")

order_h = math.log(q_errs[0] / q_errs[2]) / math.log((64 + 1) / (16 + 1))
print(f"Observed spatial convergence order p = {order_h:.2f} (expected 2nd-order Q1 accuracy ~ 2.0)")
assert q_errs[-1] < 5e-4
assert 1.85 < order_h < 2.15

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
im0 = axes[0].contourf(sol0["x"], sol0["y"], sol0["u"].T, levels=18, cmap="josey2024")
plt.colorbar(im0, ax=axes[0], label="Velocity $u(x, y)$")
axes[0].set_aspect("equal")
axes[0].set_xlabel("$x / H$")
axes[0].set_ylabel("$y / H$")
axes[0].set_title(r"Newtonian velocity in a square duct")

h_vals = 2.0 / (np.array(grids) + 1.0)
axes[1].loglog(h_vals, q_errs, "ro-", lw=2.1, ms=7, label=f"Error of the flow rate (slope $= {order_h:.2f}$)")
axes[1].loglog(h_vals, q_errs[0] * ((h_vals / h_vals[0]) ** 2), "k--", lw=1.5, label=r"Reference $\mathcal{O}(h^2)$")
axes[1].set_xlabel("Grid spacing $h / H$")
axes[1].set_ylabel("Relative volumetric flux error")
axes[1].set_title(r"Error of the flow rate")
axes[1].legend(fontsize=8)
log_ticks(axes[1], "x", [0.03, 0.06, 0.12])
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** The discrete operator $\nabla_h^\top \nabla_h$, inverted with the sine transform, reproduces the flow rate of the series solution to 0.014 % on a grid of $64\times 64$ cells, with second-order convergence.

---

## 2. Yielded and unyielded regions in a square duct

The second test has a yield stress, at $\mathrm{Bn} = \frac{\tau_y}{G H} = 0.32$ (`nx=36, ny=36, r_aug=0.14`). In a square duct the shear stress vanishes at the centre $(0, 0)$ and also at the four corners $(\pm H, \pm H)$. The solution therefore has five unyielded regions, in which $\lVert\mathbf{d}\rVert_2 = 0$:
- a plug in the centre, which moves at the largest velocity, and
- four stagnant regions in the corners, which are attached to the walls and do not move.''',
        "demo2_code": r'''heading("Demonstration 2: Bingham flow in a square duct at Bn = 0.32")
duct32 = viscoplastic_admm.solve_2d_duct_bingham_admm(
    nx=36, ny=36, H_half=1.0, dpdz_neg=1.0, tau_y=0.32, eta_p=1.0, r_aug=0.14, max_iter=260, tol=1e-7
)
mask_u = duct32["unyielded_mask"]
mid_i = mask_u.shape[0] // 2

corners_arrested = [
    bool(mask_u[0, 0]),
    bool(mask_u[0, -1]),
    bool(mask_u[-1, 0]),
    bool(mask_u[-1, -1]),
]
center_plug = bool(mask_u[mid_i, mid_i])
wall_mid_yielded = not bool(mask_u[mid_i, 0])

print(f"Bingham number Bn = {duct32['bingham_number']:.2f} | flow rate Q = {duct32['flow_rate']:.5f} | unyielded area frac = {duct32['unyielded_area_fraction']:.3f}")
print(f"Central floating plug arrested? {center_plug} | wall midpoint yielded? {wall_mid_yielded} | 4 corners arrested? {corners_arrested}")

assert center_plug is True
assert all(corners_arrested) is True
assert wall_mid_yielded is True
assert 0.20 < duct32["unyielded_area_fraction"] < 0.45

xc = np.linspace(-1.0 + 1.0 / 37.0, 1.0 - 1.0 / 37.0, 37)
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
im_u = axes[0].contourf(duct32["x"], duct32["y"], duct32["u"].T, levels=18, cmap="josey2024")
plt.colorbar(im_u, ax=axes[0], label="Axial velocity $u(x, y)$")
axes[0].set_aspect("equal")
axes[0].set_xlabel("$x / H$")
axes[0].set_ylabel("$y / H$")
axes[0].set_title(r"Velocity ($\mathrm{Bn} = 0.32$)")

im_d = axes[1].contourf(xc, xc, np.log10(duct32["d_mag"].T + 1e-6), levels=18, cmap="josey2024")
plt.colorbar(im_d, ax=axes[1], label=r"$\log_{10}(\|\mathbf{d}\|_2 + 10^{-6})$")
axes[1].contour(xc, xc, mask_u.T.astype(float), levels=[0.5], colors="white", linewidths=2.0)
axes[1].set_aspect("equal")
axes[1].set_xlabel("$x / H$")
axes[1].set_ylabel("$y / H$")
axes[1].set_title(r"Rate of strain")
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** Without any threshold on the viscosity, the method gives the moving plug in the centre and the four stagnant regions in the corners.

---

## 3. The critical Bingham number of Mosolov and Miasnikov

As the Bingham number increases, the central plug and the four stagnant regions grow. When they meet at the middle of the walls, the flow stops everywhere. Mosolov and Miasnikov (1965) showed by a variational argument that the yield surface at this point consists of four quarter circles of radius $R _ {\ast} = \frac{2H}{2 + \sqrt{\pi}}$ joined by straight segments along the walls, which gives the critical Bingham number

$$
\mathrm{Bn}_{\mathrm{crit}}^{\mathrm{square}} = \frac{2}{2 + \sqrt{\pi}} \approx 0.53015890 \qquad \bigl(\text{plane channel: } \mathrm{Bn}_{\mathrm{crit}}^{\mathrm{planar}} = 1.0\bigr)
$$''',
        "demo3_code": r'''heading("Demonstration 3: flow rate against Bingham number and the critical value")
bn_crit = constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT
bn_sweep = np.array([0.0, 0.16, 0.32, 0.46, 0.58, 0.64])
q_sweep, uny_sweep = [], []

for bn_v in bn_sweep:
    r_pen = 0.18 if bn_v < 0.52 else 2.2
    res_b = viscoplastic_admm.solve_2d_duct_bingham_admm(
        nx=26, ny=26, H_half=1.0, dpdz_neg=1.0, tau_y=float(bn_v), eta_p=1.0, r_aug=r_pen, max_iter=210, tol=1e-8
    )
    q_sweep.append(res_b["flow_rate"])
    uny_sweep.append(res_b["unyielded_area_fraction"])
    print(f"Bn = {bn_v:5.3f} (Bn/Bn_crit = {bn_v/bn_crit:5.3f}) | flow rate Q = {res_b['flow_rate']:.6f} | unyielded frac = {res_b['unyielded_area_fraction']:.4f}")

q_sweep = np.array(q_sweep)
uny_sweep = np.array(uny_sweep)

assert np.all(q_sweep[bn_sweep < 0.48] > 1e-3)
assert np.all(q_sweep[bn_sweep > bn_crit + 0.015] == 0.0)
assert np.all(uny_sweep[bn_sweep > bn_crit + 0.015] == 1.0)

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(bn_sweep, q_sweep, "bo-", lw=2.2, ms=6, label=r"Flow rate $Q(\mathrm{Bn})$")
axes[0].axvline(bn_crit, color="#b82531", ls="--", lw=1.8, label=rf"Critical $\mathrm{{Bn}}_{{\mathrm{{crit}}}} = {bn_crit:.4f}$")
axes[0].set_xlabel(r"Bingham number $\mathrm{Bn} = \tau_y / (G H)$")
axes[0].set_ylabel(r"Volumetric flow rate $Q$")
axes[0].set_title(r"Flow rate against Bingham number")
axes[0].legend(fontsize=8)

axes[1].plot(bn_sweep, uny_sweep, "rs-", lw=2.2, ms=6, label="Unyielded area fraction")
axes[1].axvline(bn_crit, color="#b82531", ls="--", lw=1.8, label=r"$2 / (2 + \sqrt{\pi}) \approx 0.5302$")
axes[1].set_xlabel(r"Bingham number $\mathrm{Bn} = \tau_y / (G H)$")
axes[1].set_ylabel("Unyielded area fraction")
axes[1].set_title(r"Unyielded area fraction")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** Above $\mathrm{Bn} _ {\mathrm{crit}} \approx 0.5302$, `solve_2d_duct_bingham_admm` returns `flow_rate == 0.0` and `unyielded_area_fraction == 1.0`; there is no creep below the yield stress.

---

## 4. The penalty parameter and convergence

The parameter $m$ of the Papanastasiou model changes the equations that are solved. The penalty parameter $r _ {\mathrm{aug}}$ of the augmented Lagrangian method does not: the iteration converges to the same solution for every $r _ {\mathrm{aug}} > 0$, and the parameter affects only the number of iterations. Convergence is fastest when the primal residual, $\lVert\nabla_h u - \mathbf{d}\rVert_2$, and the dual residual, $r _ {\mathrm{aug}}\lVert\mathbf{d}^{k+1} - \mathbf{d}^k\rVert_2$, decrease at similar rates.''',
        "demo4_code": r'''heading("Demonstration 4: convergence for several values of the penalty parameter")
r_candidates = [0.08, 0.22, 0.70, 2.00]
q_by_r, iters_by_r = [], []

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
for rv in r_candidates:
    sol_r = viscoplastic_admm.solve_2d_duct_bingham_admm(
        nx=24, ny=24, H_half=1.0, dpdz_neg=1.0, tau_y=0.25, eta_p=1.0, r_aug=rv, max_iter=4000, tol=1e-9
    )
    q_by_r.append(sol_r["flow_rate"])
    max_res = np.maximum(sol_r["primal_res_hist"], sol_r["dual_res_hist"])
    below = np.nonzero(max_res < 1e-5)[0]
    iters_by_r.append(int(below[0]) + 1 if below.size else max_res.size)
    print(f"r_aug = {rv:4.2f} | converged Q = {sol_r['flow_rate']:.6f} | iterations to 1e-5 = {iters_by_r[-1]:4d} | residual after {max_res.size} = {max_res[-1]:.2e}")
    axes[0].semilogy(max_res, lw=2.0, label=rf"$r_{{\mathrm{{aug}}}} = {rv:.2f}$")

q_spread = float(max(q_by_r) - min(q_by_r))
print(f"Physical flow-rate spread across 25x variation in r_aug: {q_spread:.3e} (r_aug-invariant)")
assert q_spread < 1e-4

axes[0].axhline(1e-5, color="black", ls=":", lw=1.2, label="$10^{-5}$")
axes[0].set_xlabel("Iteration $k$")
axes[0].set_ylabel("Larger of the primal and dual residuals")
axes[0].set_title(r"Residual history ($\mathrm{Bn} = 0.25$)")
axes[0].legend(fontsize=8)

axes[1].semilogx(r_candidates, iters_by_r, "ko-", lw=2.1, ms=7)
axes[1].set_xlabel(r"Augmented penalty $r_{\mathrm{aug}}$")
axes[1].set_ylabel("Iterations to reach $10^{-5}$")
axes[1].set_yscale("log")
axes[1].set_title(r"Iterations to reach $10^{-5}$")
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The function `solve_2d_duct_bingham_admm` inverts its linear problem exactly with one sine transform because of the way its two discrete operators are defined in `viscoplastic_admm.py`:
1. `_grad_cell(u)` takes the velocities at the $n_x \times n_y$ interior nodes and returns the gradients at the $(n_x + 1) \times (n_y + 1)$ cell centres, from a bilinear interpolation in each cell.
2. `_neg_div_adj(px, py)` is the exact algebraic transpose $\nabla_h^\top = -\operatorname{div}_h$ of this operator, $\langle \nabla_h u, \mathbf{p}\rangle _ {\mathrm{cell}} = \langle u, \nabla_h^\top \mathbf{p}\rangle _ {\mathrm{node}}$. The product $\nabla_h^\top \nabla_h = -\nabla_h^2$ is a symmetric positive-definite nine-point stencil whose eigenvectors are those of the discrete sine transform.

### Check against the package

The cell below prints the source of `solve_2d_duct_bingham_admm` and checks (1) the adjoint identity to $10^{-15}$, (2) the inversion with the sine transform, with a residual below $10^{-14}$, and (3) the optimality condition of the shrinkage step.''',
        "inside_code": r'''heading("Inside the algorithm: the discrete gradient, its adjoint and the sine transform")
print(show_source(viscoplastic_admm.solve_2d_duct_bingham_admm))

nx_i, ny_i = 18, 22
hx_i, hy_i = 2.0 / (nx_i + 1.0), 2.0 / (ny_i + 1.0)
rng_a = np.random.default_rng(19)
u_rand = rng_a.normal(size=(nx_i, ny_i))
px_rand = rng_a.normal(size=(nx_i + 1, ny_i + 1))
py_rand = rng_a.normal(size=(nx_i + 1, ny_i + 1))

u_pad = np.pad(u_rand, 1, mode="constant", constant_values=0.0)
gx_r = 0.5 * ((u_pad[1:, :-1] + u_pad[1:, 1:]) - (u_pad[:-1, :-1] + u_pad[:-1, 1:])) / hx_i
gy_r = 0.5 * ((u_pad[:-1, 1:] + u_pad[1:, 1:]) - (u_pad[:-1, :-1] + u_pad[1:, :-1])) / hy_i
adj_u = (
    0.5 * ((px_rand[:-1, :-1] + px_rand[:-1, 1:]) - (px_rand[1:, :-1] + px_rand[1:, 1:])) / hx_i
    + 0.5 * ((py_rand[:-1, :-1] + py_rand[1:, :-1]) - (py_rand[:-1, 1:] + py_rand[1:, 1:])) / hy_i
)

ip_cell = float(np.sum(gx_r * px_rand + gy_r * py_rand))
ip_node = float(np.sum(u_rand * adj_u))
adj_err = abs(ip_cell - ip_node)

# Verify DST-I eigenvalues invert -div_adj(grad_cell(u)) == rhs to 1e-14:
thx = math.pi * np.arange(1, nx_i + 1) / (nx_i + 1.0)
thy = math.pi * np.arange(1, ny_i + 1) / (ny_i + 1.0)
eig_q1 = (4.0 / hx_i**2) * (np.sin(0.5 * thx)[:, None] ** 2) * (np.cos(0.5 * thy)[None, :] ** 2) + (4.0 / hy_i**2) * (np.cos(0.5 * thx)[:, None] ** 2) * (np.sin(0.5 * thy)[None, :] ** 2)
lap_u = (
    0.5 * ((gx_r[:-1, :-1] + gx_r[:-1, 1:]) - (gx_r[1:, :-1] + gx_r[1:, 1:])) / hx_i
    + 0.5 * ((gy_r[:-1, :-1] + gy_r[1:, :-1]) - (gy_r[:-1, 1:] + gy_r[1:, 1:])) / hy_i
)
u_rec = viscoplastic_admm._idst1_2d(viscoplastic_admm._dst1_2d(lap_u) / eig_q1)
spec_err = float(np.max(np.abs(u_rec - u_rand)))

# 3. Verify shrinkage KKT optimality: s - r*d == tau_y * d / ||d|| on yielded cells, and ||s|| <= tau_y on unyielded cells:
r_kkt, tau_y_kkt = 0.5, 0.32
sx_kkt = rng_a.normal(0.0, 0.5, size=(12, 12))
sy_kkt = rng_a.normal(0.0, 0.5, size=(12, 12))
s_norm_kkt = np.hypot(sx_kkt, sy_kkt)
sh_kkt = np.maximum(0.0, 1.0 - tau_y_kkt / np.maximum(s_norm_kkt, 1e-30)) / r_kkt
dx_kkt, dy_kkt = sh_kkt * sx_kkt, sh_kkt * sy_kkt
d_norm_kkt = np.hypot(dx_kkt, dy_kkt)
lam_kkt_x, lam_kkt_y = sx_kkt - r_kkt * dx_kkt, sy_kkt - r_kkt * dy_kkt
yield_kkt = d_norm_kkt > 0.0
kkt_err = float(
    max(
        np.max(np.hypot(lam_kkt_x[yield_kkt] - tau_y_kkt * dx_kkt[yield_kkt] / d_norm_kkt[yield_kkt], lam_kkt_y[yield_kkt] - tau_y_kkt * dy_kkt[yield_kkt] / d_norm_kkt[yield_kkt])),
        max(0.0, float(np.max(np.hypot(lam_kkt_x, lam_kkt_y)) - tau_y_kkt)),
    )
)

print(f"Discrete adjoint identity error |<grad u, p> - <u, grad^T p>| = {adj_err:.3e}")
print(f"Exact DST-I Q1 Poisson inversion error max |u_rec - u|        = {spec_err:.3e}")
print(f"Shrinkage KKT optimality residual                             = {kkt_err:.3e}")
assert adj_err < 1e-13
assert spec_err < 1e-13
assert kkt_err < 1e-14''',
        "check_code": r'''heading("Self-check for the exercises")
assert q_errs[-1] < 5e-4 and 1.85 < order_h < 2.15
assert center_plug is True and all(corners_arrested) is True and wall_mid_yielded is True
assert np.all(q_sweep[bn_sweep > bn_crit + 0.015] == 0.0)
assert q_spread < 1e-4
assert adj_err < 1e-13 and spec_err < 1e-13
print("All checks passed.")''',
        "ex1_problem": r'''A region with rounded corners of radius $R$ inside a square duct of half-width $H$ has the area $A = 4H^2 - (4 - \pi)R^2$ and the perimeter $P = 8H - 2(4 - \pi)R$. Maximize $\Phi(R) = \frac{A}{H P} = \frac{4H^2 - (4 - \pi)R^2}{H\,[8H - 2(4 - \pi)R]}$ over $0 \le R \le H$ to obtain $R _ {\ast} = \frac{2H}{2 + \sqrt{\pi}}$ and $\mathrm{Bn} _ {\mathrm{crit}} = \frac{2}{2 + \sqrt{\pi}} \approx 0.530159$, and explain why the square ($R=0$) and the inscribed circle ($R=H$) both give $\Phi = 0.50$.''',
        "ex1_code": r'''heading("Exercise 1: the critical Bingham number of a square duct")
H_v = 1.0
R_grid = np.linspace(0.0, H_v, 2001)
area_R = 4.0 * (H_v**2) - (4.0 - math.pi) * (R_grid**2)
perim_R = 8.0 * H_v - 2.0 * (4.0 - math.pi) * R_grid
phi_R = area_R / (H_v * perim_R)

idx_opt = int(np.argmax(phi_R))
R_num = float(R_grid[idx_opt])
bn_num = float(phi_R[idx_opt])
R_exact = 2.0 * H_v / (2.0 + math.sqrt(math.pi))
bn_exact = constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT

print(f"Square boundary (R = 0)  ratio A/(H*P) = {phi_R[0]:.6f}")
print(f"Inscribed circle (R = H) ratio A/(H*P) = {phi_R[-1]:.6f}")
print(f"Optimal Mosolov arc R*   = {R_num:.6f} (exact = {R_exact:.6f}) -> Bn_crit = {bn_num:.8f} (exact = {bn_exact:.8f})")

assert abs(R_num - R_exact) < 1e-3
assert abs(bn_num - bn_exact) < 1e-7
assert np.isclose(phi_R[0], 0.5) and np.isclose(phi_R[-1], 0.5)

# Draw the exact critical Mosolov yield surface inside [-1, 1]^2:
theta = np.linspace(0.0, 0.5 * math.pi, 80)
c_xy = H_v - R_exact
arc_q1_x = c_xy + R_exact * np.cos(theta)
arc_q1_y = c_xy + R_exact * np.sin(theta)

fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
axes[0].plot(R_grid, phi_R, "b-", lw=2.2, label=r"Trial ratio $\Phi(R) = A(R) / [H\,P(R)]$")
axes[0].scatter([R_exact], [bn_exact], color="#b82531", s=70, zorder=5, label=rf"Maximum $(R_*, \mathrm{{Bn}}_{{\mathrm{{crit}}}}) = ({R_exact:.3f}, {bn_exact:.4f})$")
axes[0].axhline(0.5, color="gray", ls=":", lw=1.3, label="Hydraulic diameter estimate $0.5000$")
axes[0].set_xlabel("Corner rounding radius $R / H$")
axes[0].set_ylabel(r"Yield balance ratio $\Phi(R)$")
axes[0].set_title(r"Ratio $A/(HP)$ against corner radius")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

for sx in [-1.0, 1.0]:
    for sy in [-1.0, 1.0]:
        axes[1].plot(sx * arc_q1_x, sy * arc_q1_y, "r-", lw=2.3)
axes[1].plot([-c_xy, c_xy], [1.0, 1.0], "r-", lw=2.3, label="Critical yield surface")
axes[1].plot([-c_xy, c_xy], [-1.0, -1.0], "r-", lw=2.3)
axes[1].plot([1.0, 1.0], [-c_xy, c_xy], "r-", lw=2.3)
axes[1].plot([-1.0, -1.0], [-c_xy, c_xy], "r-", lw=2.3)
axes[1].plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], "k--", lw=1.3, label="Square duct walls")
axes[1].set_aspect("equal")
axes[1].set_xlabel("$x / H$")
axes[1].set_ylabel("$y / H$")
axes[1].set_title(r"The critical plug")
axes[1].legend(fontsize=8, loc="center")
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** A region of area $A$ and perimeter $P$ can move only if the pressure force $G\,A$ exceeds the yield force $\tau_y P$, that is if $\mathrm{Bn} = \frac{\tau_y}{G H} < \frac{A}{H P}$. The flow stops when no region can move, so the critical Bingham number is the largest value of $A/(HP)$. For the square and for the inscribed circle the ratio is 0.5. A square with rounded corners has a larger ratio, with the maximum $\frac{2}{2 + \sqrt{\pi}} = 0.5302$ at $R _ {\ast} = 0.530H$, 6 % above 0.5. The search over a grid of radii gives 0.53015890, in agreement with the formula to eight digits.''',
        "ex2_problem": r'''For $H = 1.0$, $\tau_y = 0.58$, $\eta_p = 1.0$ and $G = 1.0$ ($\mathrm{Bn} = 0.58$), compare the flow rate estimated from the plane-channel formula, $2 H Q _ {\mathrm{1D}}$, with the result of the two-dimensional solver for the square duct (`r_aug=2.0`). Compute the smallest pressure gradient at which the duct flows, $G _ {\min} = \tau_y / (H\,\mathrm{Bn} _ {\mathrm{crit}})$, and check that there is flow at $G = 1.35$.''',
        "ex2_code": r'''heading("Exercise 2: the plane-channel estimate for a blocked square duct")
H_d, ty_d, etap_d = 1.0, 0.58, 1.0
G_design = 1.0  # Gives Bn = 0.58: below the plane-channel limit 1.0 but above the square-duct limit 0.5302

naive_1d = viscoplastic_admm.buckingham_reiner_exact_1d(
    np.linspace(-1.0, 1.0, 101), dpdz_neg=G_design, H_or_R=H_d, tau_y=ty_d, eta_p=etap_d, geometry="planar"
)
q_naive_2d = 2.0 * H_d * naive_1d["flow_rate"]

admm_plugged = viscoplastic_admm.solve_2d_duct_bingham_admm(
    nx=34, ny=34, H_half=H_d, dpdz_neg=G_design, tau_y=ty_d, eta_p=etap_d, r_aug=2.0, max_iter=300, tol=1e-9
)

G_min_exact = ty_d / (H_d * constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT)
G_fixed = 1.35  # Safely above G_min_exact ~ 1.094 -> Bn = 0.4296 < 0.5302
admm_restarted = viscoplastic_admm.solve_2d_duct_bingham_admm(
    nx=34, ny=34, H_half=H_d, dpdz_neg=G_fixed, tau_y=ty_d, eta_p=etap_d, r_aug=0.25, max_iter=320, tol=1e-7
)

print(f"Plane-channel formula at G=1.0 (Bn=0.58)      : Q = {q_naive_2d:.5f}")
print(f"Square duct, 2-D solver, at G=1.0 (Bn=0.58)   : Q = {admm_plugged['flow_rate']:.5f}, unyielded = {100*admm_plugged['unyielded_area_fraction']:.1f}%")
print(f"Smallest pressure gradient with flow, G_min   : {G_min_exact:.4f} | restarted Q at G={G_fixed:.2f} = {admm_restarted['flow_rate']:.5f}")

assert q_naive_2d > 0.25
assert admm_plugged["flow_rate"] == 0.0 and admm_plugged["unyielded_area_fraction"] == 1.0
assert G_fixed > G_min_exact and admm_restarted["flow_rate"] > 0.03

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
axes[0].bar(
    ["Plane channel\n($G=1.0$)", "Square duct\n($G=1.0$)", f"Square duct\n($G={G_fixed:.2f}$)"],
    [q_naive_2d, admm_plugged["flow_rate"], admm_restarted["flow_rate"]],
    color=["#b82531", "#1f2933", "#4d99bf"],
)
axes[0].set_ylabel("Volumetric discharge $Q$")
axes[0].set_title(r"Flow rate at $\tau_y = 0.58$")

im_ok = axes[1].contourf(admm_restarted["x"], admm_restarted["y"], admm_restarted["u"].T, levels=16, cmap="josey2024")
plt.colorbar(im_ok, ax=axes[1], label="Velocity $u(x, y)$")
axes[1].set_aspect("equal")
axes[1].set_xlabel(r"$x / H$")
axes[1].set_ylabel(r"$y / H$")
axes[1].set_title(r"Velocity after raising the pressure gradient")
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** A plane channel flows at any Bingham number below 1, and its formula predicts a flow rate of 0.303 here. In the square duct the side walls carry part of the load, the critical Bingham number is 0.530, and at $\mathrm{Bn} = 0.58$ the solver gives no flow: the whole cross-section is unyielded. Flow starts at $G _ {\min} = 1.094$, and at $G = 1.35$ the flow rate is 0.051. An estimate from the plane-channel formula predicts flow here in a duct that is blocked.''',
        "ex3_problem": r'''Write `solve_1d_channel_bingham_admm(nx, H_half, dpdz_neg, tau_y, eta_p, r_aug)`, the augmented Lagrangian method for a plane channel without regularization: a Poisson problem solved with the discrete sine transform, followed by the shrinkage step for the strain rate. Compare the velocity and the flow rate with `buckingham_reiner_exact_1d` for $\tau_w = 2.0$ and $\tau_y = 0.7$, and check that the velocity is zero for $\tau_w = 0.8\,\tau_y$.''',
        "ex3_code": r'''heading("Exercise 3: the augmented Lagrangian method in a plane channel")


def solve_1d_channel_bingham_admm(
    nx: int = 160, H_half: float = 1.0, dpdz_neg: float = 2.0, tau_y: float = 0.7, eta_p: float = 1.0, r_aug: float = 1.0
) -> dict:
    """NumPy 1-D ADMM Bingham solver on [-H_half, +H_half] using exact DST-I Poisson steps."""
    h = (2.0 * H_half) / (nx + 1.0)
    y_nodes = -H_half + np.arange(1, nx + 1, dtype=float) * h
    eig_1d = (4.0 / (h**2)) * (np.sin(0.5 * math.pi * np.arange(1, nx + 1) / (nx + 1.0)) ** 2)
    denom = (eta_p + r_aug) * eig_1d
    scale_idst = 2.0 / (nx + 1.0)

    u = np.zeros(nx)
    d = np.zeros(nx + 1)
    lam = np.zeros(nx + 1)
    f_rhs = np.full(nx, float(dpdz_neg))

    for _ in range(450):
        # Adjoint of forward cell gradient (u_pad[1:] - u_pad[:-1])/h is (p[:-1] - p[1:])/h:
        p = lam - r_aug * d
        rhs = f_rhs - (p[:-1] - p[1:]) / h
        u = scale_idst * viscoplastic_admm._dst1_1d(viscoplastic_admm._dst1_1d(rhs) / denom)
        u = np.maximum(u, 0.0)

        u_pad = np.pad(u, 1, mode="constant", constant_values=0.0)
        grad_u = (u_pad[1:] - u_pad[:-1]) / h
        s = lam + r_aug * grad_u
        d_new = (np.maximum(0.0, np.abs(s) - tau_y) * np.sign(s)) / r_aug
        lam = lam + r_aug * (1.5 * grad_u - 0.5 * d - d_new)
        if max(float(np.max(np.abs(grad_u - d_new))), float(r_aug * np.max(np.abs(d_new - d)))) < 1e-10:
            d = d_new
            break
        d = d_new

    q_admm = float(np.sum(u) * h)
    return {"y": y_nodes, "u": u, "d": d, "flow_rate": q_admm}


sol_1d_y = solve_1d_channel_bingham_admm(nx=199, H_half=1.0, dpdz_neg=2.0, tau_y=0.7, eta_p=1.0, r_aug=1.2)
ref_1d_y = viscoplastic_admm.buckingham_reiner_exact_1d(sol_1d_y["y"], dpdz_neg=2.0, H_or_R=1.0, tau_y=0.7, eta_p=1.0, geometry="planar")
sol_1d_sub = solve_1d_channel_bingham_admm(nx=99, H_half=1.0, dpdz_neg=0.56, tau_y=0.7, eta_p=1.0, r_aug=2.0)

u_err_1d = float(np.max(np.abs(sol_1d_y["u"] - ref_1d_y["velocity"])))
q_err_1d = abs(sol_1d_y["flow_rate"] - ref_1d_y["flow_rate"]) / ref_1d_y["flow_rate"]
print(f"Yielded test   : max |u_ADMM - u_exact| = {u_err_1d:.4e}, rel flux err = {q_err_1d:.4e}")
print(f"Sub-yield test : max |u_ADMM| at tau_w = 0.8*tau_y = {np.max(np.abs(sol_1d_sub['u'])):.3e}")

assert u_err_1d < 5e-4 and q_err_1d < 5e-4
assert np.max(np.abs(sol_1d_sub["u"])) < 1e-14

yc = np.linspace(-1.0 + 1.0 / 200.0, 1.0 - 1.0 / 200.0, 200)
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
axes[0].plot(ref_1d_y["velocity"], sol_1d_y["y"], "k-", lw=2.3, label="Exact Buckingham–Reiner")
axes[0].plot(sol_1d_y["u"][::8], sol_1d_y["y"][::8], "ro", ms=5, label="Augmented Lagrangian solver")
axes[0].plot(sol_1d_sub["u"], sol_1d_sub["y"], "b--", lw=2.0, label=r"Solver at $\tau_w = 0.8\tau_y$ ($u \equiv 0$)")
axes[0].set_xlabel("Velocity $u(y)$")
axes[0].set_ylabel("$y / H$")
axes[0].set_title(r"Velocity")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

axes[1].plot(yc, np.abs(sol_1d_y["d"]), color="#802e80", lw=2.1, label=r"Computed $|d(y)|$")
axes[1].axvspan(-0.35, 0.35, color="#e0ecf3", alpha=0.55, label=r"Exact plug $[-0.35, 0.35]$")
axes[1].set_xlabel("$y / H$")
axes[1].set_ylabel(r"Strain rate $|d(y)|$")
axes[1].set_title(r"Rate of strain")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** Each iteration solves a linear problem with the constant operator $-(\eta_p + r)\nabla^2$ and then applies the shrinkage step, which sets the strain rate to exactly zero wherever the stress is below the yield stress. The velocity agrees with the exact solution to $4\times10^{-11}$ at the grid points, and the flow rate to a relative error of $3\times10^{-5}$. Below the yield stress the largest velocity is $2\times10^{-17}$, in contrast with the creep of order $1/m$ of the regularized model of Lecture 9.''',
    },
    {
        "num": r'''11''',
        "slug": r'''11_saramito_elastoviscoplasticity''',
        "title": r'''11. Elastoviscoplasticity: the Saramito model, yielding and recoil''',
        "hook": r'''Below its yield stress a polymer gel such as a Carbopol dispersion is not rigid, as the Bingham model assumes: it deforms elastically and recovers when the load is removed. Above the yield stress it flows, and when the driving stress is removed the elastic strain is recovered, so that the material moves backwards for a short time. The Bingham model has no elasticity, and the Oldroyd-B model has no yield stress.

The model of Saramito (2007) combines the two: an elastic solid below the yield stress and a viscoelastic fluid above it, with a von Mises yield criterion. This lecture integrates the model in creep, in start-up of shear, in oscillatory shear and in recovery. The parameter set `CARBOPOL_EVP` used throughout ($G_0 = 380\text{ Pa}$, $\tau_y = 45\text{ Pa}$) is assumed and is not fitted to measurements.''',
        "objectives": [
            r'''Write the Saramito model and show the change from an elastic solid ($\lVert\boldsymbol{\tau} _ d\rVert \leq \tau_y$) to a viscoelastic fluid above the yield stress (`viscoplastic_admm.solve_saramito_evp_1d`).''',
            r'''Compute start-up of shear at a fixed rate: the elastic rise of the stress, yielding and the overshoot.''',
            r'''Compute the stress–strain loops of large-amplitude oscillatory shear below and above the yield strain $\gamma_y = \tau_y / G_0$.''',
            r'''Compute the recoil after the stress is removed, for several values of the modulus $G_0$.''',
        ],
        "sec1_md": r'''## 1. The Saramito model

Saramito (2007) multiplied the relaxation term of the Oldroyd-B model by a factor $Y(\boldsymbol{\tau})$ that is zero below the yield stress. The yield criterion is of the von Mises type, on the three-dimensional deviatoric stress norm $\lVert\boldsymbol{\tau} _ d\rVert = \sqrt{\frac{1}{2}\operatorname{tr}(\boldsymbol{\tau} _ d^2)} = \sqrt{\frac{1}{3}\tau _ {xx}^2 + \tau _ {xy}^2}$ (since $\boldsymbol{\tau} _ d = \boldsymbol{\tau} - \frac{1}{3}(\operatorname{tr}\boldsymbol{\tau})\mathbf{I}$ has diagonal entries $\frac{2}{3}\tau _ {xx}, -\frac{1}{3}\tau _ {xx}, -\frac{1}{3}\tau _ {xx}$ in simple shear). In shear, with the total shear stress $\sigma = \tau _ {xy} + \eta_s\dot{\gamma}$ and the relaxation time $\lambda = \eta_p / G_0$:

$$
\stackrel{\nabla}{\boldsymbol{\tau}} + \frac{Y(\boldsymbol{\tau})}{\lambda}\boldsymbol{\tau} = 2\,G_0\,\mathbf{D}, \qquad Y(\boldsymbol{\tau}) \equiv \max\!\left(0,\; \frac{\lVert\boldsymbol{\tau}_d\rVert - \tau_y}{\lVert\boldsymbol{\tau}_d\rVert}\right)
$$

The function $Y(\boldsymbol{\tau})$ switches between a solid and a fluid, without the creep of a regularized model:
- Below the yield stress, $\lVert\boldsymbol{\tau} _ d\rVert \leq \tau_y$, $Y = 0$ and there is no relaxation. In shear $\dot{\tau} _ {xy} = G_0\dot{\gamma}$, so that $\tau _ {xy} = G_0\gamma$: under a constant stress $\sigma_0$ the strain tends to $\gamma_\infty = \sigma_0 / G_0$ and the shear rate to zero.
- Above the yield stress, $\lVert\boldsymbol{\tau} _ d\rVert > \tau_y$, $Y > 0$ and the material relaxes as a viscoelastic fluid, with positive dissipation.''',
        "demo1_code": r'''heading("Demonstration 1: creep below and above the yield stress (CARBOPOL_EVP)")
carb = constants_benchmarks.BENCHMARK_FLUIDS_DB["CARBOPOL_EVP"]
G0_c, ty_c, etas_c = carb["G0_Pa"], carb["tau_y_Pa"], carb["eta_s_Pas"]
etap_c = 12.0
# Choose dt = 0.0005 s so explicit Kelvin-Voigt stiffness G0 * dt / eta_s = 0.38 < 1
t_evp1 = np.linspace(0.0, 0.60, 1201)

evp_sub = viscoplastic_admm.solve_saramito_evp_1d(
    t_evp1, lambda _t: 30.0, G0=G0_c, tau_y=ty_c, eta_p=etap_c, eta_s=etas_c, mode="stress_controlled"
)
evp_sup = viscoplastic_admm.solve_saramito_evp_1d(
    t_evp1, lambda _t: 75.0, G0=G0_c, tau_y=ty_c, eta_p=etap_c, eta_s=etas_c, mode="stress_controlled"
)

gamma_hooke_exact = 30.0 / G0_c
print(f"Sub-yield load (30 Pa < tau_y=45 Pa) : final strain = {evp_sub['strain'][-1]:.6f} (exact sigma/G0 = {gamma_hooke_exact:.6f}), final rate = {evp_sub['shear_rate'][-1]:.2e} s^-1, ever yielded? {bool(np.any(evp_sub['yielded_mask']))}")
print(f"Super-yield load (75 Pa > tau_y=45 Pa): final strain = {evp_sup['strain'][-1]:.4f}, steady flow rate = {evp_sup['shear_rate'][-1]:.3f} s^-1, yielded? {bool(evp_sup['yielded_mask'][-1])}")

assert np.isclose(evp_sub["strain"][-1], gamma_hooke_exact, rtol=1e-5)
assert abs(evp_sub["shear_rate"][-1]) < 1e-10
assert not bool(np.any(evp_sub["yielded_mask"]))
assert bool(evp_sup["yielded_mask"][-1]) and evp_sup["shear_rate"][-1] > 1.5

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(t_evp1, evp_sub["strain"], color="#4d66b3", lw=2.2, label=r"Sub-yield $\sigma_0 = 30$ Pa ($<\tau_y$)")
axes[0].axhline(gamma_hooke_exact, color="#4d66b3", ls=":", lw=1.4, label=r"Hookean plateau $\sigma_0 / G_0$")
axes[0].plot(t_evp1, evp_sup["strain"], color="#b82531", lw=2.2, label=r"Super-yield $\sigma_0 = 75$ Pa ($>\tau_y$)")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Shear strain $\gamma(t)$")
axes[0].set_title(r"Strain under constant stress")
axes[0].legend(fontsize=8)

axes[1].plot(t_evp1, evp_sub["shear_rate"], color="#4d66b3", lw=2.0, label=r"$\sigma_0 = 30$ Pa ($\dot{\gamma} \to 0$)")
axes[1].plot(t_evp1, evp_sup["shear_rate"], color="#b82531", lw=2.0, label=r"$\sigma_0 = 75$ Pa (steady viscoplastic)")
axes[1].set_ylim(-2.0, 22.0)
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Shear rate $\dot{\gamma}(t)$ [s$^{-1}$]")
axes[1].set_title(r"Shear rate")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''**What Demonstration 1 shows.** Below $\tau_y = 45\text{ Pa}$, the strain computed by `solve_saramito_evp_1d` rises to $\gamma_\infty = 30/380 = 0.078947$, correct to six digits, and then stays constant ($\dot{\gamma} = 0$). At $75\text{ Pa}$ the model yields and flows steadily.

---

## 2. Start-up of shear at a fixed rate

At an imposed shear rate $\dot{\gamma} _ 0$ (`mode="rate_controlled"`) the stress first grows elastically, $\tau _ {xy} = G_0\gamma$ and $\tau _ {xx} = G_0\gamma^2$, until the norm $\sqrt{\frac{1}{3}\tau _ {xx}^2 + \tau _ {xy}^2}$ reaches $\tau_y$, near the yield strain $\gamma_y = \tau_y / G_0$. Beyond the yield strain the normal stress continues to grow, $\dot{\tau} _ {xx} = 2\dot{\gamma} _ 0\tau _ {xy} - \dots$, which increases $Y(\boldsymbol{\tau})$ and the rate of relaxation. The shear stress therefore passes through a maximum before it settles on its steady value.''',
        "demo2_code": r'''heading("Demonstration 2: start-up of shear: elastic rise, yielding and overshoot")
G0_ov, ty_ov, etap_ov = 150.0, 90.0, 6.0  # Soft-gel paste mode (gamma_y = 0.60) highlighting normal-stress yield overshoot
rates_d2 = [0.5, 1.5, 4.0]
cols_d2 = ["#4d66b3", "#e48066", "#b82531"]
gamma_y_ov = ty_ov / G0_ov
gamma_y = ty_c / G0_c

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
overshoot_ratios, peak_stresses = [], []

for gd_v, col in zip(rates_d2, cols_d2):
    t_rc = np.linspace(0.0, 4.0 / gd_v, 500)
    res_rc = viscoplastic_admm.solve_saramito_evp_1d(
        t_rc, lambda _t, g=gd_v: g, G0=G0_ov, tau_y=ty_ov, eta_p=etap_ov, eta_s=etas_c, mode="rate_controlled"
    )
    ov_ratio = float(np.max(res_rc["tau_p"]) / res_rc["tau_p"][-1])
    overshoot_ratios.append(ov_ratio)
    peak_stresses.append(float(np.max(res_rc["stress"])))
    y_idx = int(np.argmax(res_rc["yielded_mask"]))
    print(f"gdot = {gd_v:4.1f} s^-1 | yield strain = {res_rc['strain'][y_idx]:.4f} (tau_y/G0 = {gamma_y_ov:.4f}) | peak/steady tau_xy = {ov_ratio:.3f}")

    axes[0].plot(res_rc["strain"], res_rc["stress"], lw=2.1, color=col, label=rf"$\dot{{\gamma}}_0 = {gd_v:.1f}\,\mathrm{{s}}^{{-1}}$")
    axes[1].plot(res_rc["strain"], res_rc["tau_p"], lw=2.1, color=col, label=rf"$\dot{{\gamma}}_0 = {gd_v:.1f}\,\mathrm{{s}}^{{-1}}$ (peak/steady $={ov_ratio:.2f}$)")

g_lin = np.linspace(0.0, 0.70, 50)
axes[0].plot(g_lin, G0_ov * g_lin, "k--", lw=1.5, label=r"Hookean tangent $G_0\gamma$")
axes[0].axhline(ty_ov, color="gray", ls=":", lw=1.3, label=rf"Yield stress $\tau_y = {ty_ov:.0f}$ Pa")
axes[0].set_xlim(0.0, 4.0)
axes[0].set_xlabel(r"Shear strain $\gamma = \dot{\gamma}_0 t$")
axes[0].set_ylabel(r"Total shear stress $\sigma$ [Pa]")
axes[0].set_title(r"Total stress against strain")
axes[0].legend(fontsize=8)

axes[1].axvline(gamma_y_ov, color="gray", ls=":", lw=1.3, label=r"Yield strain $\gamma_y = \tau_y/G_0$")
axes[1].set_xlim(0.0, 4.0)
axes[1].set_xlabel(r"Shear strain $\gamma = \dot{\gamma}_0 t$")
axes[1].set_ylabel(r"Elastoviscoplastic stress $\tau_{xy}$ [Pa]")
axes[1].set_title(r"Polymer shear stress against strain")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()

assert min(overshoot_ratios) > 1.06
assert peak_stresses[0] < peak_stresses[1] < peak_stresses[2]''',
        "post2_sec3_md": r'''**What Demonstration 2 shows.** At all three shear rates (0.5 to $4.0\text{ s}^{-1}$), the shear stress passes through a maximum above its steady value. The maximum comes from the normal stress $\tau _ {xx}$, which enters the von Mises norm.

---

## 3. Large-amplitude oscillatory shear

In oscillatory shear, $\gamma(t) = \gamma_0\sin(\omega t)$ and $\dot{\gamma}(t) = \gamma_0\omega\cos(\omega t)$, the change from solid to fluid is visible in a plot of the stress $\sigma(t)$ against the strain $\gamma(t)$:
- For a strain amplitude below the yield strain, $\gamma_0 < \gamma_y = \tau_y/G_0 \approx 0.118$, the material does not yield ($Y = 0$). The curve is close to a straight line of slope $G_0$, and the area of the loop is the dissipation of the solvent, $\oint \sigma\,d\gamma = \pi\eta_s\omega\gamma_0^2$.
- For $\gamma_0 \gg \gamma_y$ the material yields in each half-cycle, and the loop opens into a parallelogram. Its area is the energy dissipated in one cycle per unit volume, by plastic flow and by the solvent.''',
        "demo3_code": r'''heading("Demonstration 3: stress-strain loops below and above the yield strain")
omega_laos = 4.0  # [rad/s]
period = 2.0 * math.pi / omega_laos
t_laos = np.linspace(0.0, 3.0 * period, 1500)
amplitudes = [0.05, 0.20, 0.70]
cols_l = ["#4d66b3", "#e48066", "#b82531"]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
norm_dissip = []

for gam0, col in zip(amplitudes, cols_l):
    sol_l = viscoplastic_admm.solve_saramito_evp_1d(
        t_laos,
        lambda t, g0=gam0: g0 * omega_laos * math.cos(omega_laos * t),
        G0=G0_c, tau_y=ty_c, eta_p=etap_c, eta_s=etas_c, mode="rate_controlled",
    )
    # Extract final steady limit cycle (last 500 points = 1 full period):
    cyc_g = gam0 * np.sin(omega_laos * t_laos[-500:])
    cyc_s = sol_l["stress"][-500:]
    # Enclosed cycle energy W_d = integral(sigma * gdot dt) over 1 period:
    cyc_t = t_laos[-500:]
    cyc_rate = sol_l["shear_rate"][-500:]
    w_diss = float(trapezoid(cyc_s * cyc_rate, cyc_t))
    w_solvent_only = math.pi * etas_c * omega_laos * (gam0**2)
    plastic_ratio = w_diss / w_solvent_only
    norm_dissip.append(plastic_ratio)
    print(f"gamma_0 = {gam0:4.2f} (gamma_0/gamma_y = {gam0/gamma_y:4.2f}) | cycle dissipation W_d = {w_diss:7.2f} J/m^3 ({plastic_ratio:5.2f}x solvent baseline)")

    axes[0].plot(cyc_g / gam0, cyc_s, lw=2.1, color=col, label=rf"$\gamma_0 = {gam0:.2f}$ ($W_d={w_diss:.1f}$ J/m$^3$)")

assert np.isclose(norm_dissip[0], 1.0, rtol=0.03)  # Sub-yield: 0 plastic dissipation
assert norm_dissip[2] > 6.0 * norm_dissip[0]       # Deep LAOS: strong plastic loop opening

axes[0].axhline(ty_c, color="gray", ls=":", lw=1.2)
axes[0].axhline(-ty_c, color="gray", ls=":", lw=1.2, label=r"$\pm\tau_y$")
axes[0].set_xlabel(r"Normalized strain $\gamma(t) / \gamma_0$")
axes[0].set_ylabel(r"Total shear stress $\sigma(t)$ [Pa]")
axes[0].set_title(r"Stress against strain in oscillation")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)

axes[1].bar([rf"$\gamma_0={g:.2f}$" for g in amplitudes], norm_dissip, color=cols_l)
axes[1].axhline(1.0, color="black", ls="--", lw=1.3, label=r"Purely elastic solid ($W_{\mathrm{plastic}} = 0$)")
axes[1].set_ylabel(r"Dissipation ratio $W_d / (\pi\eta_s\omega\gamma_0^2)$")
axes[1].set_title(r"Dissipation per cycle")
axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''**What Demonstration 3 shows.** At $\gamma_0 = 0.05 < \gamma_y$, the dissipation in one cycle equals that of the solvent alone ($W _ {\mathrm{plastic}} = 0$), whereas at $\gamma_0 = 0.70 \approx 6\gamma_y$ the dissipation per cycle is about 54 times that of the solvent alone.

---

## 4. Creep and recovery

Consider a stress that drops from $\sigma _ {\mathrm{load}} = 80\text{ Pa} > \tau_y$ to $\sigma = 0$, as in a dispensing nozzle when the pressure is removed. While it flows, the gel carries an elastic stress $\tau _ {xy} > \tau_y$. After the stress is removed, the balance $0 = \tau _ {xy}(t) + \eta_s\dot{\gamma}(t)$ gives a negative shear rate, $\dot{\gamma}(t) = -\tau _ {xy}(t)/\eta_s$: the material recoils, and recovers a strain of order $\tau_y / G_0$.''',
        "demo4_code": r'''heading("Demonstration 4: recoil after unloading for several moduli")
t_off = 0.35
t_rec = np.linspace(0.0, 0.75, 1876)  # dt = 0.0004 s (stable even for G0 = 760 Pa)
idx_off = int(np.searchsorted(t_rec, t_off))
G0_sweep = [190.0, 380.0, 760.0]
cols_g = ["#b82531", "#4d66b3", "#4d99bf"]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
recoil_strains = []

for gv, col in zip(G0_sweep, cols_g):
    sol_r = viscoplastic_admm.solve_saramito_evp_1d(
        t_rec,
        lambda t: 80.0 if t < t_off else 0.0,
        G0=gv, tau_y=ty_c, eta_p=etap_c, eta_s=etas_c, mode="stress_controlled",
    )
    min_rate = float(np.min(sol_r["shear_rate"][idx_off:]))
    dgamma_rec = float(sol_r["strain"][-1] - sol_r["strain"][idx_off])
    recoil_strains.append(abs(dgamma_rec))
    print(f"G0 = {gv:5.1f} Pa | min post-shutoff rate = {min_rate:8.2f} s^-1 (< 0) | recovered strain |dgamma_rec| = {abs(dgamma_rec):.4f}")
    assert min_rate < -50.0
    assert dgamma_rec < -0.04

    axes[0].plot(t_rec, sol_r["strain"], lw=2.1, color=col, label=rf"$G_0 = {gv:.0f}$ Pa ($\Delta\gamma_{{\mathrm{{rec}}}} = {dgamma_rec:.3f}$)")
    axes[1].plot(t_rec, sol_r["shear_rate"], lw=1.9, color=col, label=f"$G_0 = {gv:.0f}$ Pa")

assert recoil_strains[0] > recoil_strains[1] > recoil_strains[2]

axes[0].axvline(t_off, color="black", ls=":", lw=1.3, label=r"Stress shutoff $\sigma: 80 \to 0$ Pa")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Cumulative strain $\gamma(t)$")
axes[0].set_title(r"Strain")
axes[0].legend(fontsize=8)

axes[1].axhline(0.0, color="black", lw=1.0)
axes[1].axvline(t_off, color="black", ls=":", lw=1.3)
axes[1].set_ylim(-165.0, 35.0)
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Shear rate $\dot{\gamma}(t)$ [s$^{-1}$]")
axes[1].set_title(r"Shear rate")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

Two details of `viscoplastic_admm.solve_saramito_evp_1d` deserve attention:
1. The normal stress. Even in simple shear the upper-convected derivative produces a normal stress, $\dot{\tau} _ {xx} = 2\dot{\gamma}\tau _ {xy} - \frac{Y}{\lambda}\tau _ {xx}$, which enters the yield criterion through the 3-D deviatoric norm $\lVert\boldsymbol{\tau} _ d\rVert = \sqrt{\frac{1}{3}\tau _ {xx}^2 + \tau _ {xy}^2}$.
2. The time step. With an imposed stress (`stress_controlled`), substituting $\dot{\gamma} = (\sigma - \tau _ {xy})/\eta_s$ gives an equation that relaxes at the rate $G_0/\eta_s$, as in a Kelvin–Voigt solid. A single explicit midpoint step is stable only for $\Delta t < 2\,\eta_s / G_0$; when a coarser time grid is supplied, the package sub-steps each interval automatically so that the stiff Kelvin–Voigt mode remains stable.

### Check against the package

The cell below prints the source of `solve_saramito_evp_1d` and repeats the calculation with a solver written in NumPy that also returns $\tau _ {xx}(t)$ and $\lVert\boldsymbol{\tau} _ d\rVert(t)$. The two agree to rounding error ($< 10^{-13}$), and after unloading the stress stays within the yield surface, $\lVert\boldsymbol{\tau} _ d\rVert \leq \tau_y$.''',
        "inside_code": r'''heading("Inside the algorithm: a second-order solver of the Saramito model")
print(show_source(viscoplastic_admm.solve_saramito_evp_1d))


def standalone_saramito_rk2(t_grid: np.ndarray, sig_fn, G0: float, tau_y: float, eta_p: float, eta_s: float) -> dict:
    """Standalone NumPy stress-controlled Saramito EVP integrator returning tau_xx, tau_xy, and ||tau_d||."""
    lam = eta_p / G0
    txx, txy, gam = 0.0, 0.0, 0.0
    txy_h = np.zeros_like(t_grid)
    vm_h = np.zeros_like(t_grid)
    gam_h = np.zeros_like(t_grid)

    for k in range(t_grid.size):
        tk = float(t_grid[k])
        txy_h[k] = txy
        vm_h[k] = math.sqrt((1.0 / 3.0) * txx * txx + txy * txy)
        gam_h[k] = gam
        if k == t_grid.size - 1:
            break
        dt = float(t_grid[k + 1] - t_grid[k])

        def rhs(xx: float, xy: float, te: float) -> tuple[float, float, float]:
            gd = (float(sig_fn(te)) - xy) / eta_s
            vm = math.sqrt((1.0 / 3.0) * xx * xx + xy * xy)
            yf = max(0.0, (vm - tau_y) / max(vm, 1e-15))
            return 2.0 * gd * xy - (yf / lam) * xx, G0 * gd - (yf / lam) * xy, gd

        k1x, k1y, _ = rhs(txx, txy, tk)
        k2x, k2y, g2 = rhs(txx + 0.5 * dt * k1x, txy + 0.5 * dt * k1y, tk + 0.5 * dt)
        txx += dt * k2x
        txy += dt * k2y
        gam += dt * g2

    return {"tau_xy": txy_h, "von_mises": vm_h, "strain": gam_h}


t_in = np.linspace(0.0, 0.60, 1201)
fn_in = lambda t: 75.0 if t < 0.30 else 0.0
hand_evp = standalone_saramito_rk2(t_in, fn_in, G0=380.0, tau_y=45.0, eta_p=12.0, eta_s=0.5)
lib_evp = viscoplastic_admm.solve_saramito_evp_1d(t_in, fn_in, G0=380.0, tau_y=45.0, eta_p=12.0, eta_s=0.5, mode="stress_controlled")

err_gam = float(np.max(np.abs(hand_evp["strain"] - lib_evp["strain"])))
err_txy = float(np.max(np.abs(hand_evp["tau_xy"] - lib_evp["tau_p"])))
# After unloading to sigma = 0, shear stress decays to 0 while residual locked normal stress satisfies ||tau_d|| <= tau_y
print(f"Max |this solver - package| strain error = {err_gam:.3e}, stress error = {err_txy:.3e}")
print(f"Final residual von Mises stress after unloading = {hand_evp['von_mises'][-1]:.3f} Pa <= tau_y = 45.0 Pa")
assert err_gam < 1e-14 and err_txy < 1e-13
assert hand_evp["von_mises"][-1] <= 45.0 + 1e-6''',
        "check_code": r'''heading("Self-check for the exercises")
assert np.isclose(evp_sub["strain"][-1], gamma_hooke_exact, rtol=1e-5)
assert min(overshoot_ratios) > 1.06 and peak_stresses[0] < peak_stresses[2]
assert np.isclose(norm_dissip[0], 1.0, rtol=0.03) and norm_dissip[2] > 6.0 * norm_dissip[0]
assert recoil_strains[0] > recoil_strains[1] > recoil_strains[2]
assert err_gam < 1e-14 and err_txy < 1e-13
print("All checks passed.")''',
        "ex1_problem": r'''Derive the strain $\gamma _ {\mathrm{KV}}(t)$ of the Saramito model for a stress of $32\text{ Pa}$, below the yield stress $\tau_y = 45\text{ Pa}$, applied for $0 \le t < 0.25\text{ s}$ and removed for $0.25 \le t \le 0.55\text{ s}$ (assumed parameters `CARBOPOL_EVP`). Below the yield stress the model is a Kelvin–Voigt solid. Compare with the numerical solution, and check that no strain remains after unloading.''',
        "ex1_code": r'''heading("Exercise 1: creep and recovery below the yield stress")
carb_e1 = constants_benchmarks.BENCHMARK_FLUIDS_DB["CARBOPOL_EVP"]
G0_e1, ty_e1, etas_e1 = carb_e1["G0_Pa"], carb_e1["tau_y_Pa"], carb_e1["eta_s_Pas"]
sig0_sub = 32.0
t_cut = 0.25
t_e1 = np.linspace(0.0, 0.55, 2201)

sol_kv = viscoplastic_admm.solve_saramito_evp_1d(
    t_e1, lambda t: sig0_sub if t < t_cut else 0.0, G0=G0_e1, tau_y=ty_e1, eta_p=12.0, eta_s=etas_e1, mode="stress_controlled"
)

rate_kv = G0_e1 / etas_e1
gam_at_cut = (sig0_sub / G0_e1) * (1.0 - math.exp(-rate_kv * t_cut))
gam_exact = np.where(
    t_e1 < t_cut,
    (sig0_sub / G0_e1) * (1.0 - np.exp(-rate_kv * t_e1)),
    gam_at_cut * np.exp(-rate_kv * (t_e1 - t_cut)),
)

max_kv_err = float(np.max(np.abs(sol_kv["strain"] - gam_exact)))
perm_set = abs(float(sol_kv["strain"][-1]))
print(f"Max |Saramito EVP - exact Kelvin-Voigt| strain error = {max_kv_err:.3e}")
print(f"Peak elastic strain = {np.max(sol_kv['strain']):.6f} -> final permanent set = {perm_set:.3e}")

assert not bool(np.any(sol_kv["yielded_mask"]))
assert max_kv_err < 5e-4
assert perm_set < 1e-12

fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.plot(t_e1, gam_exact, "k-", lw=2.3, label=r"Exact analytical Kelvin–Voigt $\gamma_{\mathrm{KV}}(t)$")
ax.plot(t_e1[::55], sol_kv["strain"][::55], "ro", ms=5, label=r"Saramito EVP ($\sigma_0 = 32 < \tau_y = 45$ Pa)")
ax.axvline(t_cut, color="gray", ls=":", lw=1.3, label="Unloading $t = 0.25$ s")
ax.set_xlabel("Time $t$ [s]")
ax.set_ylabel(r"Strain $\gamma(t)$")
ax.set_title(r"Loading and unloading below the yield stress")
ax.legend(fontsize=8)
plt.show()''',
        "ex1_explain": r'''**Explanation.** The stress stays below the yield stress throughout, so the plastic term is zero and the model is a spring of modulus $G_0$ in parallel with the solvent viscosity. The strain approaches $\sigma_0/G_0 = 32/380 = 0.0842$ under load and returns to zero after unloading (the strain that remains is $10^{-16}$). The numerical strain differs from the exact one by at most $2\times10^{-4}$, which is 0.3 % of the peak strain.''',
        "ex2_problem": r'''Compare the Saramito model (`CARBOPOL_EVP`: $G_0 = 380\text{ Pa}, \tau_y = 45\text{ Pa}, \eta_p = 12\text{ Pa}\cdot\text{s}, \eta_s = 0.5\text{ Pa}\cdot\text{s}$) with a Bingham model without elasticity for a pulse of stress of the kind applied in a dispensing nozzle: $\sigma = 85\text{ Pa}$ for $0 \leq t < 0.35\text{ s}$, then $\sigma = 0$ until $0.70\text{ s}$. Compute the strain that is recovered after the stress is removed and the most negative shear rate.''',
        "ex2_code": r'''heading("Exercise 2: recoil after a stress pulse, with and without elasticity")
t_diw = np.linspace(0.0, 0.70, 1401)
t_stop = 0.35
idx_s = int(np.searchsorted(t_diw, t_stop))
sig_pulse = lambda t: 85.0 if t < t_stop else 0.0

evp_diw = viscoplastic_admm.solve_saramito_evp_1d(
    t_diw, sig_pulse, G0=G0_c, tau_y=ty_c, eta_p=etap_c, eta_s=etas_c, mode="stress_controlled"
)

# Purely viscous Bingham model (G0 -> inf): gdot = max(0, sigma - tau_y) / (eta_p + eta_s)
gdot_bing = np.array([max(0.0, sig_pulse(float(tv)) - ty_c) / (etap_c + etas_c) for tv in t_diw])
dt_d = float(t_diw[1] - t_diw[0])
strain_bing = np.concatenate([[0.0], np.cumsum(0.5 * (gdot_bing[:-1] + gdot_bing[1:])) * dt_d])

rec_evp = float(evp_diw["strain"][-1] - evp_diw["strain"][idx_s])
rec_bing = float(strain_bing[-1] - strain_bing[idx_s])
print(f"Saramito EVP post-shutoff recoil : dgamma = {rec_evp:+.5f}, min rate = {np.min(evp_diw['shear_rate'][idx_s:]):+.2f} s^-1")
print(f"Purely viscous Bingham prediction: dgamma = {rec_bing:+.5f}, min rate = {np.min(gdot_bing[idx_s:]):+.2f} s^-1")

assert rec_bing == 0.0
assert rec_evp < -0.10
assert np.min(evp_diw["shear_rate"][idx_s:]) < -100.0

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
axes[0].plot(t_diw, strain_bing, "r--", lw=2.1, label="Bingham model, no elasticity")
axes[0].plot(t_diw, evp_diw["strain"], "b-", lw=2.2, label=rf"Saramito model ($\Delta\gamma={rec_evp:.3f}$)")
axes[0].axvline(t_stop, color="gray", ls=":", lw=1.3)
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Cumulative nozzle shear strain $\gamma(t)$")
axes[0].set_title(r"Strain")
axes[0].legend(fontsize=8)

axes[1].plot(t_diw, gdot_bing, "r--", lw=2.1, label=r"Viscous Bingham $\dot{\gamma} \geq 0$")
axes[1].plot(t_diw, evp_diw["shear_rate"], "b-", lw=2.0, label="Saramito EVP recoil spike")
axes[1].axvline(t_stop, color="gray", ls=":", lw=1.3)
axes[1].set_ylim(-165.0, 25.0)
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Shear rate $\dot{\gamma}(t)$ [s$^{-1}$]")
axes[1].set_title(r"Shear rate")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The Bingham model stores no elastic energy, and its strain stays constant after the stress is removed. The Saramito model recovers a strain of 0.218, with a shear rate that reaches $-167\ \mathrm{s}^{-1}$ just after the stress is removed. This rate is close to $\sigma/\eta_s = 85/0.5 = 170\ \mathrm{s}^{-1}$: the model has no inertia, and the recoil is resisted by the solvent viscosity alone. In dispensing, the recoil appears as material drawn back into the nozzle when the pressure is removed, which a model without elasticity cannot describe.''',
        "ex3_problem": r'''Write `solve_channel_saramito_evp_1d(ny, H_half, dpdz_fn, t_grid, G0, tau_y, eta_p, eta_s)` in NumPy for flow without inertia in a plane channel, $0 \le y \le H$, with the shear stress $\sigma(y, t) = G(t)\,y$ and the velocity $u(y, t) = \int_y^H \dot{\gamma}(\eta, t)\,d\eta$. Use the parameters `CARBOPOL_EVP` with $H = 0.01\text{ m}$ and $G = 9000\text{ Pa/m}$ (a wall stress of $90\text{ Pa} = 2\tau_y$) for $t < 0.35\text{ s}$ and $G = 0$ afterwards. Check that the yield surface is at $y_p = 0.5 H$ and that the centreline velocity $u(0, t)$ is negative after the pressure gradient is removed.''',
        "ex3_code": r'''heading("Exercise 3: start-up and stopping of channel flow of the Saramito model")


def solve_channel_saramito_evp_1d(
    ny: int, H_half: float, dpdz_fn, t_grid: np.ndarray, G0: float, tau_y: float, eta_p: float, eta_s: float
) -> dict:
    """Vectorized 1-D planar channel Saramito EVP solver reconstructing u(y, t) across [0, H_half]."""
    y = np.linspace(0.0, H_half, ny)
    dy = float(y[1] - y[0])
    lam = eta_p / G0
    txx = np.zeros(ny)
    txy = np.zeros(ny)
    u_center_hist = np.zeros(t_grid.size)
    u_profiles = {}

    def rhs_vec(xx: np.ndarray, xy: np.ndarray, te: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sig_y = float(dpdz_fn(te)) * y  # Exact creeping stress distribution sigma(y) = G(t) * y
        gd = (sig_y - xy) / eta_s       # gd = -du/dy >= 0 during forward pumping
        vm = np.sqrt((1.0 / 3.0) * (xx**2) + (xy**2))
        yf = np.maximum(0.0, (vm - tau_y) / np.maximum(vm, 1e-15))
        return 2.0 * gd * xy - (yf / lam) * xx, G0 * gd - (yf / lam) * xy, gd

    for k in range(t_grid.size):
        tk = float(t_grid[k])
        _, _, gd_cur = rhs_vec(txx, txy, tk)
        # Integrate -du/dy = gd_cur inward from wall y = H_half (u(H_half) == 0):
        u_prof = np.zeros(ny)
        u_prof[:-1] = np.cumsum(0.5 * (gd_cur[:-1] + gd_cur[1:])[::-1])[::-1] * dy
        u_center_hist[k] = float(u_prof[0])
        if k in (int(0.48 * t_grid.size), int(0.51 * t_grid.size)):
            u_profiles[k] = (tk, u_prof.copy(), np.sqrt((1.0 / 3.0) * txx**2 + txy**2) > tau_y)

        if k == t_grid.size - 1:
            break
        dt = float(t_grid[k + 1] - t_grid[k])
        k1x, k1y, _ = rhs_vec(txx, txy, tk)
        k2x, k2y, _ = rhs_vec(txx + 0.5 * dt * k1x, txy + 0.5 * dt * k1y, tk + 0.5 * dt)
        txx = txx + dt * k2x
        txy = txy + dt * k2y

    return {"y": y, "t": t_grid, "u_centerline": u_center_hist, "snapshots": u_profiles}


t_ch = np.linspace(0.0, 0.70, 1401)
ch_sol = solve_channel_saramito_evp_1d(
    ny=81,
    H_half=0.01,
    dpdz_fn=lambda t: 9000.0 if t < 0.35 else 0.0,
    t_grid=t_ch,
    G0=G0_c,
    tau_y=ty_c,
    eta_p=etap_c,
    eta_s=etas_c,
)

k_pump, k_recoil = sorted(ch_sol["snapshots"].keys())
t_p, u_p, y_mask_p = ch_sol["snapshots"][k_pump]
t_r, u_r, _ = ch_sol["snapshots"][k_recoil]
min_u0 = float(np.min(ch_sol["u_centerline"]))

# During pumping at G = 9000 Pa/m, tau_y / G = 45 / 9000 = 0.005 m == 0.5 * H_half:
y_yield_num = float(ch_sol["y"][int(np.argmax(y_mask_p))])
print(f"Forward pumping (t={t_p:.3f} s): u(0) = +{u_p[0]*1e3:.2f} mm/s | yield boundary y_p = {y_yield_num*1e3:.2f} mm (exact 5.00 mm)")
print(f"Post-shutoff recoil          : min centreline velocity u(0) = {min_u0*1e3:.2f} mm/s")

assert abs(y_yield_num - 0.005) <= 0.0003
assert u_p[0] > 0.008
assert min_u0 < -0.25 and u_r[0] < 0.0

y_sym = np.concatenate([-ch_sol["y"][::-1], ch_sol["y"][1:]]) * 1e3
u_p_sym = np.concatenate([u_p[::-1], u_p[1:]]) * 1e3
u_r_sym = np.concatenate([u_r[::-1], u_r[1:]]) * 1e3

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
axes[0].plot(u_p_sym, y_sym, "b-", lw=2.2, label=f"Flow ($t={t_p:.2f}$ s)")
axes[0].plot(u_r_sym, y_sym, "r-", lw=2.2, label=f"Shutoff ($t={t_r:.2f}$ s, reverse recoil)")
axes[0].axvline(0.0, color="black", lw=1.0)
axes[0].axhspan(-5.0, 5.0, color="#e0ecf3", alpha=0.45, label="Unyielded region $[-5, +5]$ mm")
axes[0].set_xlabel("Axial velocity $u(y, t)$ [mm/s]")
axes[0].set_ylabel("Channel coordinate $y$ [mm]")
axes[0].set_title(r"Velocity profiles")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

axes[1].plot(t_ch, ch_sol["u_centerline"] * 1e3, color="#802e80", lw=2.1)
axes[1].axhline(0.0, color="black", lw=1.0)
axes[1].axvline(0.35, color="gray", ls=":", lw=1.3, label=r"Pressure shutoff $G: 9000 \to 0$")
axes[1].set_ylim(-500.0, 60.0)
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel("Centreline velocity $u(0, t)$ [mm/s]")
axes[1].set_title(r"Centreline velocity")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** During the flow the fluid is yielded for $\lvert y\rvert > \tau_y/G = 5.00$ mm, and the centreline velocity is 9.35 mm/s. When the pressure gradient is removed, the elastic strain stored across the whole gap is released and the centreline moves backwards, with a velocity that reaches $-891$ mm/s. This magnitude is a property of a model without inertia, in which the recoil is resisted by the solvent viscosity alone (Exercise 2); in a real flow the inertia of the fluid limits the velocity. The result that does not depend on this simplification is the sign: the flow reverses.''',
    },
]
