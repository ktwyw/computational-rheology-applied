"""Text and code of lectures 00 to 05, as plain data for scripts/build_notebooks.py."""

LECTURES_00_05 = [
    {
        "num": r'''00''',
        "slug": r'''00_frame_indifference_convected_derivatives''',
        "title": r'''0. Frame indifference, convected derivatives and finite strain''',
        "hook": r'''A sample of a viscoelastic material with a stress left in it by an earlier deformation rests on a turntable. It rotates as a rigid body and does not deform, so the stress measured in axes fixed to the sample can only relax. A constitutive equation written with the partial time derivative of the stress predicts something else: a shear stress that oscillates with the rotation. Such an equation is not frame indifferent.

This lecture introduces time derivatives that are frame indifferent: the upper-convected, lower-convected and corotational derivatives, and the Gordon–Schowalter family that contains all three. It then treats finite strain (the deformation gradient and the Finger tensor) and shows that the Lodge integral over the history of strain and the upper-convected Maxwell equation are the same model.''',
        "objectives": [
            r'''Test whether a time derivative of a tensor is frame indifferent under a superimposed rotation $\mathbf{x}^{\ast}(t) = \mathbf{Q}(t)\mathbf{x} + \mathbf{c}(t)$, with `tensors_kinematics.audit_frame_indifference`.''',
            r'''Write the upper-convected ($\xi = 0$), corotational ($\xi = 1$) and lower-convected ($\xi = 2$) derivatives as members of the Gordon–Schowalter family, and check $N_2 / N_1 = -\xi / 2$ in steady shear.''',
            r'''Compute the deformation gradient $\mathbf{F}$, the Finger tensor $\mathbf{B} = \mathbf{F}\mathbf{F}^\top$, the right Cauchy–Green tensor $\mathbf{F}^\top\mathbf{F}$ and their invariants in simple shear and in uniaxial extension.''',
            r'''Show that the Lodge integral and the upper-convected Maxwell equation give the same stress.''',
        ],
        "sec1_md": r'''## 1. Frame indifference and superimposed rigid rotations

A constitutive equation relates the stress $\boldsymbol{\tau} _ p$ to the history of deformation, and the relation must not depend on the motion of the observer. Consider a change of frame that rotates and translates in time,

$$
\mathbf{x}^{\ast}(t) = \mathbf{Q}(t)\mathbf{x} + \mathbf{c}(t), \qquad \mathbf{Q}(t) \in SO(3), \qquad \dot{\mathbf{Q}}(t) = \boldsymbol{\Omega}_f(t)\mathbf{Q}(t),
$$

where $\boldsymbol{\Omega} _ f$ is the skew-symmetric spin tensor of the rotating observer, $\boldsymbol{\Omega} _ f^\top = -\boldsymbol{\Omega} _ f$. A symmetric second-order tensor $\mathbf{A}$ is called objective, or frame indifferent, if it transforms as $\mathbf{A}^{\ast} = \mathbf{Q}\mathbf{A}\mathbf{Q}^\top$. The stress is objective. Its partial time derivative is not: differentiating $\mathbf{A}^{\ast}$ in time, and transforming the velocity gradient $L _ {ij} = \partial u_i / \partial x_j$, gives

$$
\mathbf{L}^{\ast} = \mathbf{Q}\mathbf{L}\mathbf{Q}^\top + \boldsymbol{\Omega}_f, \qquad \frac{D\mathbf{A}^{\ast}}{Dt} = \mathbf{Q}\frac{D\mathbf{A}}{Dt}\mathbf{Q}^\top + \boldsymbol{\Omega}_f\mathbf{A}^{\ast} - \mathbf{A}^{\ast}\boldsymbol{\Omega}_f.
$$

The terms with $\boldsymbol{\Omega} _ f$ depend on the observer. They can be removed by combining the time derivative with the velocity gradient. The velocity gradient is split as $\mathbf{L} = \mathbf{D} + \mathbf{W}$ into the rate-of-deformation tensor $\mathbf{D} = \frac{1}{2}(\mathbf{L} + \mathbf{L}^\top)$, which is objective ($\mathbf{D}^{\ast} = \mathbf{Q}\mathbf{D}\mathbf{Q}^\top$), and the vorticity tensor $\mathbf{W} = \frac{1}{2}(\mathbf{L} - \mathbf{L}^\top)$, which contains the spin of the frame ($\mathbf{W}^{\ast} = \mathbf{Q}\mathbf{W}\mathbf{Q}^\top + \boldsymbol{\Omega} _ f$). Gordon and Schowalter (1972) introduced the effective velocity gradient $\mathbf{L} _ {\mathrm{eff}} = \mathbf{L} - \xi\mathbf{D}$, in which the slip parameter $\xi$ lies between 0 and 2, and the derivative

$$
\stackrel{\square}{\mathbf{A}} \equiv \frac{D\mathbf{A}}{Dt} - (\mathbf{L} - \xi\mathbf{D})\mathbf{A} - \mathbf{A}(\mathbf{L} - \xi\mathbf{D})^\top.
$$

Two dimensionless groups appear throughout the book. The Weissenberg number $\mathrm{Wi} = \lambda\dot{\gamma}$ is the ratio of the relaxation time $\lambda$ of the polymer to the time scale $\dot{\gamma}^{-1}$ of the flow. The Deborah number $\mathrm{De} = \lambda / t _ {\mathrm{proc}}$ is the ratio of $\lambda$ to the time of observation or of the process. The demonstration below tests the convected derivatives and the partial time derivative for increasing rates of rotation $\omega _ {\mathrm{spin}}$ of the observer.''',
        "demo1_code": r'''heading("Demonstration 1: frame indifference of time derivatives in a rotating frame")

A_sample = np.array([[2.4, 0.7, -0.2], [0.7, 1.1, 0.3], [-0.2, 0.3, 0.9]])
L_sample = np.array([[0.2, 1.8, -0.4], [-0.3, -0.1, 0.5], [0.1, -0.2, -0.1]])
dA_sample = np.array([[0.3, -0.2, 0.1], [-0.2, 0.4, -0.1], [0.1, -0.1, -0.2]])

operators = {
    "Upper-convected (xi=0)": lambda A, L, dA: tensors_kinematics.convected_derivatives(A, L, dA, xi_slip=0.0)["upper_convected"],
    "Gordon-Schowalter (xi=0.35)": lambda A, L, dA: tensors_kinematics.convected_derivatives(A, L, dA, xi_slip=0.35)["gordon_schowalter"],
    "Corotational (xi=1)": lambda A, L, dA: tensors_kinematics.convected_derivatives(A, L, dA, xi_slip=1.0)["corotational"],
    "Lower-convected (xi=2)": lambda A, L, dA: tensors_kinematics.convected_derivatives(A, L, dA, xi_slip=2.0)["lower_convected"],
    "Partial dA/dt": lambda A, L, dA: dA,
}

omega_vals = np.linspace(0.25, 5.0, 20)
err_curves = {name: [] for name in operators}
for name, fn in operators.items():
    for om in omega_vals:
        res = tensors_kinematics.audit_frame_indifference(fn, A_sample, L_sample, dA_sample, theta_rad=0.72, omega_spin=float(om))
        err_curves[name].append(max(res["discrepancy_frobenius"], 1e-16))

for name in operators:
    res_ref = tensors_kinematics.audit_frame_indifference(operators[name], A_sample, L_sample, dA_sample, theta_rad=0.65, omega_spin=2.3)
    print(f"{name:30s} | passed={str(res_ref['objective_passed']):5s} | ||D* - Q D Q^T||_F = {res_ref['discrepancy_frobenius']:.3e}")

assert max(err_curves["Upper-convected (xi=0)"]) < 1e-12
assert max(err_curves["Gordon-Schowalter (xi=0.35)"]) < 1e-12
assert max(err_curves["Corotational (xi=1)"]) < 1e-12
assert max(err_curves["Lower-convected (xi=2)"]) < 1e-12
assert err_curves["Partial dA/dt"][-1] > 5.0

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
plot_labels = {
    "Upper-convected (xi=0)": r"Upper-convected ($\xi = 0$)",
    "Gordon-Schowalter (xi=0.35)": r"Gordon–Schowalter ($\xi = 0.35$)",
    "Corotational (xi=1)": r"Corotational ($\xi = 1$)",
    "Lower-convected (xi=2)": r"Lower-convected ($\xi = 2$)",
    "Partial dA/dt": r"Partial $\partial_t\mathbf{A}$",
}
for name, vals in err_curves.items():
    ls = "--" if "Partial" in name else "-"
    lw = 2.2 if "Partial" in name else 1.8
    axes[0].semilogy(omega_vals, vals, linestyle=ls, linewidth=lw, label=plot_labels[name])
axes[0].set_xlabel(r"Rate of rotation of the frame $\omega_{\mathrm{spin}}$ [rad/s]")
axes[0].set_ylabel(r"Departure from frame indifference $\|\mathcal{D}_t^{\ast} - \mathbf{Q}\mathcal{D}_t\mathbf{Q}^\top\|_F$")
axes[0].set_title(r"Objectivity error against observer spin")
axes[0].legend(fontsize=8)

cd_xi0 = tensors_kinematics.convected_derivatives(A_sample, L_sample, dA_sample, xi_slip=0.0)
cd_xi1 = tensors_kinematics.convected_derivatives(A_sample, L_sample, dA_sample, xi_slip=1.0)
cd_xi2 = tensors_kinematics.convected_derivatives(A_sample, L_sample, dA_sample, xi_slip=2.0)
interp_errs = [
    np.linalg.norm(cd_xi0["gordon_schowalter"] - cd_xi0["upper_convected"]),
    np.linalg.norm(cd_xi1["gordon_schowalter"] - cd_xi1["corotational"]),
    np.linalg.norm(cd_xi2["gordon_schowalter"] - cd_xi2["lower_convected"]),
]
assert max(interp_errs) < 1e-14

xi_grid = np.linspace(0.0, 2.0, 41)
gs_fro = [
    np.linalg.norm(tensors_kinematics.convected_derivatives(A_sample, L_sample, dA_sample, xi_slip=float(x))["gordon_schowalter"], ord="fro")
    for x in xi_grid
]
axes[1].plot(xi_grid, gs_fro, color="#4d66b3", lw=2.0, label=r"$\|\mathcal{D}_{\xi}\mathbf{A}\|_F$")
axes[1].scatter([0.0, 1.0, 2.0], [gs_fro[0], gs_fro[20], gs_fro[-1]], color="#b82531", zorder=5, label=r"$\xi = 0$, 1 and 2")
axes[1].set_xlabel(r"Gordon–Schowalter slip parameter $\xi$")
axes[1].set_ylabel(r"Norm of the derivative $\|\mathcal{D}_{\xi}\mathbf{A}\|_F$ [1/s]")
axes[1].set_title(r"Norm of the Gordon–Schowalter derivative against $\xi$")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. The slip parameter and the normal stress ratio $N_2/N_1 = -\xi/2$

The derivative is frame indifferent for every $\xi$ between 0 and 2, to rounding error ($< 10^{-14}$) in the demonstration. Frame indifference therefore does not select the derivative; the physics of the material does.

| Derivative | $\xi$ | Picture | $N_2 / N_1$ in steady shear |
| :--- | :---: | :--- | :---: |
| Upper-convected | $0$ | the polymer strands deform with the fluid | $0$ |
| Gordon–Schowalter | $0.1$ to $0.4$ | the strands slip partially relative to the fluid | $-0.05$ to $-0.20$ |
| Corotational | $1$ | the strands rotate with the fluid and are not stretched by it | $-1/2$ |
| Lower-convected | $2$ | | $-1$ |

Consider steady simple shear, $\mathbf{u} = (\dot{\gamma}y, 0, 0)$, of the Johnson–Segalman model with one mode, $\boldsymbol{\tau} _ p + \lambda \stackrel{\square}{\boldsymbol{\tau}} _ p = 2\eta_p\mathbf{D}$. In steady flow the equation is algebraic, and its solution gives the viscometric functions in terms of $\mathrm{Wi} = \lambda\dot{\gamma}$:

$$
\tau_{xy} = \frac{\eta_p\dot{\gamma}}{1 + \xi(2 - \xi)\mathrm{Wi}^2}, \qquad N_1 = \tau_{xx} - \tau_{yy} = 2\mathrm{Wi}\,\tau_{xy}, \qquad N_2 = \tau_{yy} - \tau_{zz} = -\xi\mathrm{Wi}\,\tau_{xy} \implies \frac{N_2}{N_1} = -\frac{\xi}{2}.
$$

Measured second normal stress differences of polymer melts and solutions are negative and small compared with $N_1$. This corresponds to small values of $\xi$, close to the upper-convected derivative, and excludes the lower-convected derivative, for which $N_2 = -N_1$.''',
        "demo2_code": r'''heading("Demonstration 2: viscometric functions in steady shear and N2/N1 = -xi/2")

def solve_steady_js_from_operator(wi: float, xi: float, eta_p: float = 1.0, lam: float = 1.0) -> tuple[float, float, float]:
    """Assemble the linear 3x3 steady system [tau_xx, tau_yy, tau_xy] directly from convected_derivatives."""
    gdot = wi / lam
    L = np.array([[0.0, gdot, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    basis = [
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ]
    M = np.zeros((3, 3), dtype=float)
    for col, B_k in enumerate(basis):
        op = B_k + lam * tensors_kinematics.convected_derivatives(B_k, L, xi_slip=xi)["gordon_schowalter"]
        M[:, col] = [op[0, 0], op[1, 1], op[0, 1]]
    rhs = np.array([0.0, 0.0, eta_p * gdot], dtype=float)
    txx, tyy, txy = np.linalg.solve(M, rhs)
    return float(txy), float(txx - tyy), float(tyy)

xi_sweep = np.linspace(0.0, 2.0, 25)
ratios_w1 = []
ratios_w3 = []
for xi_val in xi_sweep:
    _, n1_1, n2_1 = solve_steady_js_from_operator(wi=1.0, xi=float(xi_val))
    _, n1_3, n2_3 = solve_steady_js_from_operator(wi=3.0, xi=float(xi_val))
    ratios_w1.append(n2_1 / n1_1)
    ratios_w3.append(n2_3 / n1_3)

assert np.allclose(ratios_w1, -0.5 * xi_sweep, atol=1e-13)
assert np.allclose(ratios_w3, -0.5 * xi_sweep, atol=1e-13)
print(f"Max |N2/N1 - (-xi/2)| at Wi=1.0: {np.max(np.abs(np.array(ratios_w1) + 0.5 * xi_sweep)):.2e}")
print(f"Max |N2/N1 - (-xi/2)| at Wi=3.0: {np.max(np.abs(np.array(ratios_w3) + 0.5 * xi_sweep)):.2e}")

wi_grid = np.linspace(0.05, 5.0, 100)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(xi_sweep, -0.5 * xi_sweep, "k-", lw=2.0, label=r"Exact $-\xi / 2$")
axes[0].plot(xi_sweep, ratios_w1, "o", ms=5, color="#4d66b3", label=r"Computed ($\mathrm{Wi}=1$)")
axes[0].plot(xi_sweep[::2], ratios_w3[::2], "s", ms=5, color="#e48066", label=r"Computed ($\mathrm{Wi}=3$)")
axes[0].set_xlabel(r"Slip parameter $\xi$")
axes[0].set_ylabel(r"Normal stress ratio $N_2 / N_1$")
axes[0].set_title(r"Normal-stress ratio $N_2 / N_1 = -\xi / 2$")
axes[0].legend(fontsize=8)

for xi_case, col in [(0.0, "#4d66b3"), (0.2, "#4d99bf"), (1.0, "#b82531")]:
    txy_vals = [solve_steady_js_from_operator(float(w), xi_case)[0] for w in wi_grid]
    axes[1].plot(wi_grid, txy_vals, lw=2.0, color=col, label=rf"$\xi = {xi_case:.1f}$")
axes[1].set_xlabel(r"Weissenberg number $\mathrm{Wi} = \lambda\dot{\gamma}$")
axes[1].set_ylabel(r"Dimensionless polymeric shear stress $\tau_{xy}\lambda / \eta_p$")
axes[1].set_title(r"Shear stress of the Johnson–Segalman model")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. Finite strain: the deformation gradient, the Finger tensor and the Cauchy–Green tensor

A differential constitutive equation uses the instantaneous rate of deformation. An integral constitutive equation uses the finite deformation between a reference position $\mathbf{X}$ and the current position $\mathbf{x}$, described by the deformation gradient $F _ {ij} = \partial x_i / \partial X_j$. The deformation gradient is not objective ($\mathbf{F}^{\ast} = \mathbf{Q}\mathbf{F}$), so a stress is built from the Finger tensor $\mathbf{B}$ or its inverse:

$$
\mathbf{B} = \mathbf{F}\mathbf{F}^\top, \qquad \mathbf{C}_{\mathrm{CG}} = \mathbf{F}^\top\mathbf{F}, \qquad I_1 = \operatorname{tr}\mathbf{B}, \qquad I_2 = \frac{1}{2}\left[(\operatorname{tr}\mathbf{B})^2 - \operatorname{tr}(\mathbf{B}^2)\right], \qquad I_3 = \det\mathbf{B} = (\det\mathbf{F})^2.
$$

In incompressible flow ($\det\mathbf{F} = 1$) the invariants of $\mathbf{B}$ behave differently in simple shear with strain $\gamma$ and in uniaxial extension with Hencky strain $\varepsilon$:
- Simple shear, $\mathbf{F} _ {\mathrm{sh}}(\gamma) = \mathbf{I} + \gamma\,\mathbf{e} _ x\mathbf{e} _ y^\top$. The two invariants are equal, $I_1 = I_2 = 3 + \gamma^2$, and grow as the square of the strain. The principal axis of stretch rotates from $45^\circ$ towards the flow direction, at the angle $\theta_p = \frac{1}{2}\arctan(2/\gamma)$.
- Uniaxial extension, $\mathbf{F} _ {\mathrm{uni}}(\varepsilon) = \operatorname{diag}(e^\varepsilon, e^{-\varepsilon/2}, e^{-\varepsilon/2})$. The first invariant, $I_1 = e^{2\varepsilon} + 2e^{-\varepsilon}$, grows exponentially and faster than the second, $I_2 = 2e^\varepsilon + e^{-2\varepsilon}$. A material line along the axis of extension stays aligned with it.''',
        "demo3_code": r'''heading("Demonstration 3: strain invariants in shear and in extension")

gam_grid = np.linspace(0.0, 3.5, 71)
eps_grid = np.linspace(0.0, 1.6, 71)

i1_sh, i2_sh, theta_deg_sh = [], [], []
for g in gam_grid:
    F_sh = np.array([[1.0, float(g), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    fcg = tensors_kinematics.finger_cauchy_green_tensors(F_sh)
    assert fcg["incompressible"]
    i1_sh.append(fcg["I1"])
    i2_sh.append(fcg["I2"])
    evals, evecs = np.linalg.eigh(fcg["B_finger"][:2, :2])
    v_max = evecs[:, int(np.argmax(evals))]
    if v_max[0] < 0:
        v_max = -v_max
    theta_deg_sh.append(math.degrees(math.atan2(abs(v_max[1]), abs(v_max[0]))))

i1_uni, i2_uni = [], []
for ep in eps_grid:
    F_uni = np.diag([math.exp(ep), math.exp(-0.5 * ep), math.exp(-0.5 * ep)])
    fcg_u = tensors_kinematics.finger_cauchy_green_tensors(F_uni)
    assert fcg_u["incompressible"]
    i1_uni.append(fcg_u["I1"])
    i2_uni.append(fcg_u["I2"])

assert np.allclose(i1_sh, 3.0 + gam_grid**2, atol=1e-12)
assert np.allclose(i1_sh, i2_sh, atol=1e-12)
assert i1_uni[-1] > 1.8 * i2_uni[-1]
print(f"Simple shear gamma=2.0 -> I1={3.0 + 4.0:.3f}, principal angle={theta_deg_sh[40]:.2f} deg")
print(f"Uniaxial Hencky eps=1.6 -> I1={i1_uni[-1]:.3f}, I2={i2_uni[-1]:.3f} (I1/I2 = {i1_uni[-1]/i2_uni[-1]:.2f})")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(gam_grid, i1_sh, color="#4d66b3", lw=2.2, label=r"Simple shear $I_1 = I_2 = 3 + \gamma^2$")
axes[0].plot(eps_grid * 2.0, i1_uni, color="#b82531", lw=2.2, label=r"Uniaxial $I_1(2\varepsilon)$")
axes[0].plot(eps_grid * 2.0, i2_uni, "--", color="#e48066", lw=2.0, label=r"Uniaxial $I_2(2\varepsilon)$")
axes[0].set_xlabel(r"Strain measure ($\gamma$ or $2\varepsilon$)")
axes[0].set_ylabel(r"Principal invariants $I_1, I_2$")
axes[0].set_title(r"Invariants of the Finger tensor")
axes[0].legend(fontsize=8)

exact_theta = np.where(gam_grid < 1e-12, 45.0, np.degrees(0.5 * np.arctan(2.0 / np.maximum(gam_grid, 1e-12))))
axes[1].plot(gam_grid[1:], exact_theta[1:], "k-", lw=2.0, label=r"Exact $\frac{1}{2}\arctan(2/\gamma)$")
axes[1].plot(gam_grid[1::4], theta_deg_sh[1::4], "o", color="#4d99bf", ms=5, label="Principal axis of the Finger tensor")
axes[1].axhline(0.0, color="gray", ls=":", lw=1.0)
axes[1].set_xlabel(r"Shear strain $\gamma$")
axes[1].set_ylabel("Angle of the principal stretch to the flow [degrees]")
axes[1].set_title(r"Principal stretch direction in simple shear")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. The Lodge integral and the upper-convected Maxwell equation

Finite strain and the upper-convected derivative are connected. The relative Finger tensor $\mathbf{B}(t, t') = \mathbf{F} _ {t'\to t}\mathbf{F} _ {t'\to t}^\top$ measures the deformation between a past time $t'$ and the current time $t$, and at fixed $t'$ its upper-convected derivative vanishes, $\stackrel{\nabla}{\mathbf{B}}(t, t') = \mathbf{0}$. For this reason the Lodge integral

$$
\boldsymbol{\tau}_p(t) = \int_{-\infty}^{t} \frac{G_0}{\lambda} e^{-(t - t')/\lambda} \left[\mathbf{B}(t, t') - \mathbf{I}\right] dt'
$$

is the solution of the upper-convected Maxwell equation $\boldsymbol{\tau} _ p + \lambda\stackrel{\nabla}{\boldsymbol{\tau}} _ p = 2\eta_p\mathbf{D}$ with $\eta_p = G_0\lambda$. One point needs care when the flow starts from rest at $t = 0$. Material that was at rest for all $t' < 0$ has experienced the whole deformation $\mathbf{B}(t, 0)$ since the start. The integral over $t' < 0$ therefore contributes the term $G_0 e^{-t/\lambda}[\mathbf{B}(t, 0) - \mathbf{I}]$, which is added to the integral over $0 \le t' \le t$. The demonstration compares the two forms for the parameter set `BOGER_PIB` of `constants_benchmarks.BENCHMARK_FLUIDS_DB` (assumed values).''',
        "demo4_code": r'''heading("Demonstration 4: the Lodge integral against the upper-convected Maxwell equation")

boger = constants_benchmarks.BENCHMARK_FLUIDS_DB["BOGER_PIB"]
eta_p = boger["eta_p_Pas"]
lam = boger["lam_s"]
G0 = eta_p / lam
gdot = 4.0  # Wi = lam * gdot = 1.8

t_eval = np.linspace(0.0, 2.0, 201)
L_sh = np.array([[0.0, gdot, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
ucm_diff = tensors_kinematics.integrate_homogeneous_constitutive(
    lambda _t: L_sh, t_eval, lam=lam, eta_p=eta_p, eta_s=0.0, model="oldroyd_b", formulation="log_psi"
)

tau_xy_lodge = np.zeros_like(t_eval)
n1_lodge = np.zeros_like(t_eval)
n1_missing_tail = np.zeros_like(t_eval)

for idx, tv in enumerate(t_eval):
    if tv == 0.0:
        continue
    s_quad = np.linspace(0.0, tv, 241)  # elapsed age s = t - t' in [0, t]
    B_12 = gdot * s_quad
    B_11_m1 = (gdot * s_quad) ** 2
    weights = (G0 / lam) * np.exp(-s_quad / lam)
    int_xy = float(trapezoid(weights * B_12, s_quad))
    int_n1 = float(trapezoid(weights * B_11_m1, s_quad))
    F_0t = np.array([[1.0, gdot * tv, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    B_0t = tensors_kinematics.finger_cauchy_green_tensors(F_0t)["B_finger"]
    tail_factor = G0 * math.exp(-tv / lam)
    tau_xy_lodge[idx] = int_xy + tail_factor * B_0t[0, 1]
    n1_lodge[idx] = int_n1 + tail_factor * (B_0t[0, 0] - B_0t[1, 1])
    n1_missing_tail[idx] = int_n1

txy_ucm = ucm_diff["tau_p_hist"][:, 0, 1]
n1_ucm = ucm_diff["tau_p_hist"][:, 0, 0] - ucm_diff["tau_p_hist"][:, 1, 1]
err_txy = float(np.max(np.abs(tau_xy_lodge - txy_ucm)))
err_n1 = float(np.max(np.abs(n1_lodge - n1_ucm)))
print(f"BOGER_PIB (lam={lam} s, eta_p={eta_p} Pa*s, Wi={lam*gdot:.2f}):")
print(f"  Max |tau_xy(Lodge) - tau_xy(UCM)| = {err_txy:.3e} Pa")
print(f"  Max |N1(Lodge) - N1(UCM)|         = {err_n1:.3e} Pa")
assert err_txy < 5e-3 and err_n1 < 2e-2
assert np.max(np.abs(n1_missing_tail - n1_ucm)) > 1.5  # Omitting (-inf, 0) history tail causes large error

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(t_eval, txy_ucm, "k-", lw=2.2, label="Upper-convected Maxwell equation")
axes[0].plot(t_eval[::10], tau_xy_lodge[::10], "o", color="#4d66b3", ms=5, label="Lodge integral")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Shear stress $\tau_{xy}(t)$ [Pa]")
axes[0].set_title(r"Shear stress in start-up ($\mathrm{Wi} = 1.8$)")
axes[0].legend(fontsize=8.5)

axes[1].plot(t_eval, n1_ucm, "k-", lw=2.2, label="Upper-convected Maxwell $N_1(t)$")
axes[1].plot(t_eval[::10], n1_lodge[::10], "s", color="#4d99bf", ms=5, label="Complete Lodge integral")
axes[1].plot(t_eval, n1_missing_tail, "--", color="#b82531", lw=1.8, label=r"Truncated integral ($t' \in [0, t]$ only)")
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"First normal stress difference $N_1(t)$ [Pa]")
axes[1].set_title(r"First normal stress difference")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The cell below prints the source of `tensors_kinematics.convected_derivatives` and `tensors_kinematics.audit_frame_indifference`. The function `audit_frame_indifference` constructs a rotation $\mathbf{Q}(\theta)$ and a spin $\boldsymbol{\Omega} _ f(\omega _ {\mathrm{spin}})$, transforms $\mathbf{A}$, $\mathbf{L}$ and $\dot{\mathbf{A}}$ to the rotating frame, and returns the norm $\lVert\mathcal{D} _ t^{\ast} - \mathbf{Q}\mathcal{D} _ t\mathbf{Q}^\top\rVert_F$, which is zero for a frame-indifferent derivative $\mathcal{D} _ t$.

### Check against the package

The demonstrations used rotations in the $xy$ plane. The check below repeats the test for a rotation about an arbitrary axis, $\mathbf{Q} = \exp(\hat{\mathbf{n}} _ \times \theta)$, built with Rodrigues' formula, and an independent spin vector $\boldsymbol{\omega} _ f$, both written in NumPy; the result agrees with the package to rounding error ($< 10^{-13}$).''',
        "inside_code": r'''heading("Inside the algorithm: the Gordon-Schowalter derivative by hand, and a rotation in three dimensions")
print(show_source(tensors_kinematics.convected_derivatives))
print(show_source(tensors_kinematics.audit_frame_indifference))

def skew3(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)

axis = np.array([0.3, -0.7, 0.65], dtype=float)
axis /= np.linalg.norm(axis)
K = skew3(axis)
theta_3d = 1.15
Q_3d = np.eye(3) + math.sin(theta_3d) * K + (1.0 - math.cos(theta_3d)) * (K @ K)
Omega_3d = skew3(np.array([1.7, -2.4, 0.9]))

xi_test = 0.28
L_eff = L_sample - xi_test * 0.5 * (L_sample + L_sample.T)
gs_scratch = dA_sample - L_eff @ A_sample - A_sample @ L_eff.T
gs_pkg = tensors_kinematics.convected_derivatives(A_sample, L_sample, dA_sample, xi_slip=xi_test)["gordon_schowalter"]

A_st = Q_3d @ A_sample @ Q_3d.T
L_st = Q_3d @ L_sample @ Q_3d.T + Omega_3d
dA_st = Q_3d @ dA_sample @ Q_3d.T + Omega_3d @ A_st - A_st @ Omega_3d
gs_st = tensors_kinematics.convected_derivatives(A_st, L_st, dA_st, xi_slip=xi_test)["gordon_schowalter"]
err_3d_obj = float(np.linalg.norm(gs_st - Q_3d @ gs_pkg @ Q_3d.T, ord="fro"))

print(f"NumPy against package Gordon-Schowalter residual: {np.linalg.norm(gs_scratch - gs_pkg):.3e}")
print(f"Full 3-D Rodrigues SO(3) objectivity discrepancy : {err_3d_obj:.3e}")
assert np.allclose(gs_scratch, gs_pkg, atol=1e-14)
assert np.allclose(Q_3d @ Q_3d.T, np.eye(3), atol=1e-14)
assert err_3d_obj < 1e-13''',
        "check_code": r'''heading("Self-check for the exercises")
atlas_00 = [entry for entry in constants_benchmarks.RHEO_ATLAS_DB if entry["lecture"] == "00"]
assert len(atlas_00) == 2
assert err_txy < 5e-3 and err_n1 < 2e-2
assert err_3d_obj < 1e-13
print("All checks passed.")''',
        "ex1_problem": r'''Check numerically, for $\xi$ between 0 and 2 and $\mathrm{Wi}$ between 0.1 and 6, that (1) the Gordon–Schowalter derivative is the weighted mean $\stackrel{\square}{\mathbf{A}}(\xi) = (1 - \frac{\xi}{2})\stackrel{\nabla}{\mathbf{A}} + \frac{\xi}{2}\stackrel{\triangle}{\mathbf{A}}$ of the upper- and lower-convected derivatives, and (2) the steady shear solution of the Johnson–Segalman model satisfies $\eta(\mathrm{Wi})/\eta_p = [1 + \xi(2 - \xi)\mathrm{Wi}^2]^{-1}$ and $N_2 / N_1 = -\xi / 2$.''',
        "ex1_code": r'''heading("Exercise 1: the Gordon-Schowalter derivative and the viscometric functions")

rng_ex1 = np.random.default_rng(100)
A_r = rng_ex1.normal(size=(3, 3)); A_r = A_r @ A_r.T + np.eye(3)
L_r = rng_ex1.normal(size=(3, 3))
dA_r = rng_ex1.normal(size=(3, 3)); dA_r = 0.5 * (dA_r + dA_r.T)

cd_base = tensors_kinematics.convected_derivatives(A_r, L_r, dA_r, xi_slip=0.0)
uc_ref, lc_ref = cd_base["upper_convected"], cd_base["lower_convected"]

xi_list = np.linspace(0.0, 2.0, 21)
combo_errs = []
for xv in xi_list:
    gs_v = tensors_kinematics.convected_derivatives(A_r, L_r, dA_r, xi_slip=float(xv))["gordon_schowalter"]
    lin_combo = (1.0 - 0.5 * xv) * uc_ref + (0.5 * xv) * lc_ref
    combo_errs.append(float(np.linalg.norm(gs_v - lin_combo, ord="fro")))

wi_vals = np.linspace(0.1, 6.0, 60)
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
for xv, col in [(0.0, "#4d66b3"), (0.25, "#4d99bf"), (0.6, "#e48066"), (1.0, "#b82531")]:
    eta_num, ratio_num = [], []
    for w in wi_vals:
        L_w = np.array([[0.0, float(w), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        # Analytical steady stress plugged back into convected_derivatives residual check:
        denom = 1.0 + xv * (2.0 - xv) * (w**2)
        txy = w / denom
        txx = (2.0 - xv) * w * txy
        tyy = -xv * w * txy
        tau_mat = np.array([[txx, txy, 0.0], [txy, tyy, 0.0], [0.0, 0.0, 0.0]])
        res_mat = tau_mat + tensors_kinematics.convected_derivatives(tau_mat, L_w, xi_slip=xv)["gordon_schowalter"] - (L_w + L_w.T)
        assert np.linalg.norm(res_mat) < 1e-13
        eta_num.append(txy / w)
        ratio_num.append(tyy / (txx - tyy))
    axes[0].plot(wi_vals, eta_num, lw=2.0, color=col, label=rf"$\xi = {xv:.2f}$")
    axes[1].plot(wi_vals, ratio_num, lw=2.0, color=col, label=rf"$\xi = {xv:.2f} \to N_2/N_1 = {-0.5*xv + 0.0:.3f}$")

assert max(combo_errs) < 1e-14
print(f"Max convex-combination error across xi in [0, 2]: {max(combo_errs):.3e}")
axes[0].set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
axes[0].set_ylabel(r"Normalized polymer viscosity $\eta_p(\mathrm{Wi}) / \eta_{p,0}$")
axes[0].set_title(r"Viscosity $[1 + \xi(2-\xi)\mathrm{Wi}^2]^{-1}$")
axes[0].legend(fontsize=8)
axes[1].set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
axes[1].set_ylabel(r"Normal stress ratio $N_2 / N_1$")
axes[1].set_title(r"Ratio $N_2 / N_1$")
axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** Writing $\mathbf{L} - \xi\mathbf{D} = (1 - \frac{\xi}{2})\mathbf{L} - \frac{\xi}{2}\mathbf{L}^\top$ shows that the Gordon–Schowalter derivative interpolates linearly between the upper-convected derivative ($\xi = 0$) and the lower-convected derivative ($\xi = 2$); the computed difference between the two sides is $3\times10^{-15}$. The viscosity depends on $\xi$ through the product $\xi(2 - \xi)$ alone: it is constant for $\xi = 0$ and for $\xi = 2$, and decreases with shear rate for every value in between. When the solvent viscosity is small, the total shear stress then has a maximum, which is the subject of Lecture 8.''',
        "ex2_problem": r'''A sample with the initial stress $\boldsymbol{\tau} _ p(0) = \operatorname{diag}(20, -10, -10)\ \mathrm{Pa}$ and the relaxation time $\lambda = 1.0\ \mathrm{s}$ rests without deformation ($\mathbf{D} = \mathbf{0}$) on a turntable that rotates at $\Omega = 4.0\ \mathrm{rad/s}$. Integrate in the laboratory frame (a) the equation with a partial time derivative, $\lambda\partial_t\boldsymbol{\tau} _ p + \boldsymbol{\tau} _ p = \mathbf{0}$, and (b) the upper-convected Maxwell equation $\lambda\stackrel{\nabla}{\boldsymbol{\tau}} _ p + \boldsymbol{\tau} _ p = \mathbf{0}$. For each, compute the shear stress $\tau _ {xy}^{\mathrm{body}}(t)$ in axes that rotate with the sample.''',
        "ex2_code": r'''heading("Exercise 2: a sample at rest on a turntable")

lam_tt = 1.0
omega_tt = 4.0
L_tt = np.array([[0.0, -omega_tt, 0.0], [omega_tt, 0.0, 0.0], [0.0, 0.0, 0.0]])  # Pure rigid rotation (D == 0)
tau0 = np.diag([20.0, -10.0, -10.0])

t_tt = np.linspace(0.0, 2.0, 401)
dt_tt = float(t_tt[1] - t_tt[0])

tau_naive_lab = np.zeros((t_tt.size, 3, 3))
tau_ucm_lab = np.zeros((t_tt.size, 3, 3))
tau_naive_lab[0] = tau0
tau_ucm_lab[0] = tau0

def rhs_ucm_tt(T_m: np.ndarray) -> np.ndarray:
    return L_tt @ T_m + T_m @ L_tt.T - T_m / lam_tt

for k in range(t_tt.size - 1):
    # Naive partial derivative: since D == 0, d(tau)/dt = -tau / lam in lab coordinates
    tau_naive_lab[k + 1] = tau0 * math.exp(-t_tt[k + 1] / lam_tt)
    # Objective UCM RK4 step in lab coordinates:
    T_c = tau_ucm_lab[k]
    k1 = rhs_ucm_tt(T_c)
    k2 = rhs_ucm_tt(T_c + 0.5 * dt_tt * k1)
    k3 = rhs_ucm_tt(T_c + 0.5 * dt_tt * k2)
    k4 = rhs_ucm_tt(T_c + dt_tt * k3)
    tau_ucm_lab[k + 1] = T_c + (dt_tt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

body_xy_naive = np.zeros_like(t_tt)
body_xy_ucm = np.zeros_like(t_tt)
body_xx_naive = np.zeros_like(t_tt)
body_xx_ucm = np.zeros_like(t_tt)

for k, tv in enumerate(t_tt):
    th = omega_tt * tv
    Q_t = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    T_body_bad = Q_t.T @ tau_naive_lab[k] @ Q_t
    T_body_ok = Q_t.T @ tau_ucm_lab[k] @ Q_t
    body_xy_naive[k] = T_body_bad[0, 1]
    body_xy_ucm[k] = T_body_ok[0, 1]
    body_xx_naive[k] = T_body_bad[0, 0]
    body_xx_ucm[k] = T_body_ok[0, 0]

peak_spurious_xy = float(np.max(np.abs(body_xy_naive)))
max_ucm_xy = float(np.max(np.abs(body_xy_ucm)))
exact_xx_decay = 20.0 * np.exp(-t_tt / lam_tt)

print(f"Largest body-frame |tau_xy|      (partial d/dt)       : {peak_spurious_xy:.3f} Pa")
print(f"Max body-frame |tau_xy| (UCM)               : {max_ucm_xy:.3e} Pa")
print(f"Max |tau_xx_body(UCM) - 20*exp(-t/lam)|               : {np.max(np.abs(body_xx_ucm - exact_xx_decay)):.3e} Pa")
assert peak_spurious_xy > 8.0
assert max_ucm_xy < 1e-5
assert np.allclose(body_xx_ucm, exact_xx_decay, atol=1e-5)

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(t_tt, body_xy_ucm, "k-", lw=2.2, label="Upper-convected Maxwell (0 Pa)")
axes[0].plot(t_tt, body_xy_naive, "--", color="#b82531", lw=2.0, label=r"Partial derivative $\partial_t\tau_p$")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Shear stress in the rotating sample $\tau_{xy}^{\mathrm{body}}$ [Pa]")
axes[0].set_title(r"Shear stress seen in the rotating sample")
axes[0].legend(fontsize=8)

axes[1].plot(t_tt, body_xx_ucm, "k-", lw=2.2, label=r"Upper-convected Maxwell, $20\,e^{-t/\lambda}$")
axes[1].plot(t_tt, body_xx_naive, "--", color="#e48066", lw=2.0, label=r"Partial derivative $\partial_t\tau_p$")
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Normal stress in the rotating sample $\tau_{xx}^{\mathrm{body}}$ [Pa]")
axes[1].set_title(r"Normal stress seen in the rotating sample")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The sample does not deform, so a gauge fixed to it must record $\boldsymbol{\tau} _ p(0)e^{-t/\lambda}$, with no shear stress. The upper-convected Maxwell equation gives this result to $8\times10^{-7}$ Pa. The equation with the partial time derivative keeps the principal axes of the stress fixed in the laboratory while the sample rotates under them, and the gauge records a shear stress of up to 12.4 Pa. The terms $-\mathbf{W}\boldsymbol{\tau} _ p + \boldsymbol{\tau} _ p\mathbf{W}$, which every convected derivative contains, rotate the principal axes of the stress with the material.''',
        "ex3_problem": r'''Write a NumPy solver of the Lodge integral for a shear rate that is piecewise constant: $+3.0\ \mathrm{s}^{-1}$ for $0 \le t \le 1.0\ \mathrm{s}$ and $-2.0\ \mathrm{s}^{-1}$ for $1.0 < t \le 2.5\ \mathrm{s}$, with $G_0 = 5.0\ \mathrm{Pa}$ and $\lambda = 0.8\ \mathrm{s}$. Use the accumulated strain $\gamma(t, t') = \int _ {t'}^t \dot{\gamma}(s)\,ds$ in the relative deformation gradient $\mathbf{F} _ {t'\to t}$, and compare the stresses with `tensors_kinematics.integrate_homogeneous_constitutive`.''',
        "ex3_code": r'''heading("Exercise 3: the Lodge integral for a shear rate that reverses")

G0_ex3 = 5.0
lam_ex3 = 0.8
eta_p_ex3 = G0_ex3 * lam_ex3
t_switch = 1.0

def rate_protocol(tv: float) -> float:
    return 3.0 if tv <= t_switch else -2.0

def integrated_strain(t_val: float) -> np.ndarray:
    tv = np.asarray(t_val, dtype=float)
    return np.where(tv <= t_switch, 3.0 * tv, 3.0 * t_switch - 2.0 * (tv - t_switch))

t_grid_ex3 = np.linspace(0.0, 2.5, 251)
L_rev_fn = lambda tv: np.array([[0.0, rate_protocol(tv), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
ucm_rev = tensors_kinematics.integrate_homogeneous_constitutive(
    L_rev_fn, t_grid_ex3, lam=lam_ex3, eta_p=eta_p_ex3, model="oldroyd_b", formulation="log_psi"
)

txy_lodge_rev = np.zeros_like(t_grid_ex3)
n1_lodge_rev = np.zeros_like(t_grid_ex3)

for i, tv in enumerate(t_grid_ex3):
    if tv == 0.0:
        continue
    # Split quadrature cleanly at t_switch if tv > t_switch to avoid slope kink error:
    if tv <= t_switch:
        tp_nodes = np.linspace(0.0, tv, 121)
        gam_rel = integrated_strain(tv) - integrated_strain(tp_nodes)
        w = (G0_ex3 / lam_ex3) * np.exp(-(tv - tp_nodes) / lam_ex3)
        int_xy = float(trapezoid(w * gam_rel, tp_nodes))
        int_n1 = float(trapezoid(w * (gam_rel**2), tp_nodes))
    else:
        tp1 = np.linspace(0.0, t_switch, 101)
        tp2 = np.linspace(t_switch, tv, 101)
        g1 = integrated_strain(tv) - integrated_strain(tp1)
        g2 = integrated_strain(tv) - integrated_strain(tp2)
        w1 = (G0_ex3 / lam_ex3) * np.exp(-(tv - tp1) / lam_ex3)
        w2 = (G0_ex3 / lam_ex3) * np.exp(-(tv - tp2) / lam_ex3)
        int_xy = float(trapezoid(w1 * g1, tp1) + trapezoid(w2 * g2, tp2))
        int_n1 = float(trapezoid(w1 * (g1**2), tp1) + trapezoid(w2 * (g2**2), tp2))

    gam_total = float(integrated_strain(tv))
    tail = G0_ex3 * math.exp(-tv / lam_ex3)
    txy_lodge_rev[i] = int_xy + tail * gam_total
    n1_lodge_rev[i] = int_n1 + tail * (gam_total**2)

txy_ref = ucm_rev["tau_p_hist"][:, 0, 1]
n1_ref = ucm_rev["tau_p_hist"][:, 0, 0] - ucm_rev["tau_p_hist"][:, 1, 1]
err_rev_xy = float(np.max(np.abs(txy_lodge_rev - txy_ref)))
err_rev_n1 = float(np.max(np.abs(n1_lodge_rev - n1_ref)))
print(f"Step-reversal max |tau_xy(Lodge) - tau_xy(UCM)|: {err_rev_xy:.3e} Pa")
print(f"Step-reversal max |N1(Lodge) - N1(UCM)|        : {err_rev_n1:.3e} Pa")
assert err_rev_xy < 2e-2 and err_rev_n1 < 5e-2
assert float(np.min(txy_lodge_rev)) < -2.0  # Stress reverses sign under negative shear

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(t_grid_ex3, txy_ref, "k-", lw=2.2, label="Upper-convected Maxwell")
axes[0].plot(t_grid_ex3[::5], txy_lodge_rev[::5], "o", color="#4d66b3", ms=4.5, label="Piecewise Lodge integral")
axes[0].axvline(t_switch, color="gray", ls=":", label="Shear reversal $t=1.0$ s")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Shear stress $\tau_{xy}(t)$ [Pa]")
axes[0].set_title(r"Shear stress")
axes[0].legend(fontsize=8)

axes[1].plot(t_grid_ex3, n1_ref, "k-", lw=2.2, label="Upper-convected Maxwell $N_1$")
axes[1].plot(t_grid_ex3[::5], n1_lodge_rev[::5], "s", color="#4d99bf", ms=4.5, label="Piecewise Lodge $N_1$")
axes[1].axvline(t_switch, color="gray", ls=":")
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"First normal stress difference $N_1(t)$ [Pa]")
axes[1].set_title(r"First normal stress difference")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** The integral and the differential equation agree to $8\times10^{-4}$ Pa in the shear stress and to $3\times10^{-3}$ Pa in $N_1$. After the reversal at $t = 1\ \mathrm{s}$ the strain accumulated since an earlier time decreases, and $N_1$, which depends on the square of that strain, falls before it grows again. The comparison shows that the upper-convected Maxwell equation contains the whole history of the deformation, weighted by $e^{-(t-t')/\lambda}$, without storing it.''',
    },
    {
        "num": r'''01''',
        "slug": r'''01_conformation_tensor_free_energy''',
        "title": r'''1. The conformation tensor: positive definiteness, free energy and dissipation''',
        "hook": r'''A viscoelastic flow solver stores a symmetric tensor in each cell: the conformation tensor $\mathbf{C}$, the second moment of the end-to-end vector of the polymer molecules, scaled so that $\mathbf{C} = \mathbf{I}$ at equilibrium. As a second moment it must be positive definite. The free energy of the polymer and the rate at which it dissipates energy are functions of $\mathbf{C}$, and both lose their meaning when an eigenvalue of $\mathbf{C}$ becomes negative.

This lecture builds $\mathbf{C}$ from an ensemble of dumbbells, derives its free energy and the balance between the work done by the flow, the stored energy and the dissipation, and examines two limits: the divergence of the Oldroyd-B stress in extension at $\mathrm{Wi} = 1/2$, which the FENE-P and Giesekus models remove, and the loss of positive definiteness through numerical error.''',
        "objectives": [
            r'''Form the conformation tensor $\mathbf{C} = \langle\mathbf{Q}\mathbf{Q}^\top\rangle / Q _ {\mathrm{eq},1\mathrm{D}}^2$ from an ensemble of dumbbells and test its positive definiteness with `tensors_kinematics.check_spd_conformation`.''',
            r'''Derive the free energy $\psi(\mathbf{C}) = \frac{G_0}{2}(\operatorname{tr}\mathbf{C} - \ln\det\mathbf{C} - d) \geq 0$ and check the balance $\boldsymbol{\tau} _ p : \mathbf{D} = \dot{\psi} + \Phi _ {\mathrm{diss}}$, with $\Phi _ {\mathrm{diss}} \geq 0$, in a transient flow.''',
            r'''Compute the Trouton ratio of the Oldroyd-B model, which diverges at $\mathrm{Wi} = \lambda\dot{\varepsilon} = 1/2$, and compare it with the FENE-P and Giesekus models.''',
            r'''Find what happens to the eigenvalues and to the dissipation when $\mathbf{C}$ is not positive definite.''',
        ],
        "sec1_md": r'''## 1. The conformation tensor as a second moment, and positive definiteness

Consider a dilute solution with $n_p$ polymer molecules per unit volume. Each molecule is described by its end-to-end vector $\mathbf{Q}$ in $d$ dimensions ($d = 2$ or 3), whose components have the variance $\langle Q_x^2\rangle _ {\mathrm{eq}} = k_B T / H$ at equilibrium. The dimensionless conformation tensor is the second moment of $\mathbf{Q}$ divided by this variance,

$$
\mathbf{C} \equiv \frac{H}{k_B T}\langle \mathbf{Q}\mathbf{Q}^\top \rangle, \qquad \mathbf{C}_{\mathrm{eq}} = \mathbf{I}, \qquad \boldsymbol{\tau}_p = G_0(\mathbf{C} - \mathbf{I}), \quad G_0 = n_p k_B T.
$$

For any non-zero vector $\mathbf{v}$, $\mathbf{v}^\top\mathbf{C}\mathbf{v} = \frac{H}{k_B T}\langle (\mathbf{v}\cdot\mathbf{Q})^2 \rangle > 0$, provided the thermal fluctuations of $\mathbf{Q}$ have components in all directions. The tensor $\mathbf{C}$ is therefore symmetric and positive definite. Two equivalent statements are:
1. All eigenvalues $\lambda_1, \dots, \lambda_d$ are positive. Their square roots are the stretch ratios of the molecules along the principal axes.
2. All leading principal minors are positive (Sylvester's criterion): $\Delta_1 = C _ {11} > 0$, $\Delta_2 = C _ {11}C _ {22} - C _ {12}^2 > 0$, $\Delta_3 = \det\mathbf{C} > 0$.

The free-energy density of Hookean dumbbells is

$$
\psi(\mathbf{C}) = \frac{G_0}{2}\left(\operatorname{tr}\mathbf{C} - \ln\det\mathbf{C} - d\right) = \frac{G_0}{2}\sum_{i=1}^{d}\left(\lambda_i - \ln\lambda_i - 1\right) \geq 0
$$

It is zero at equilibrium and tends to $+\infty$ as $\det\mathbf{C} \to 0$, that is when the smallest eigenvalue tends to zero: a state in which the molecules have no extension in one direction has an infinite entropic cost.''',
        "demo1_code": r'''heading("Demonstration 1: the conformation tensor of an ensemble and its free energy")

rng_c = np.random.default_rng(101)
n_ens = 25000
Q_eq = rng_c.normal(0.0, 1.0, size=(n_ens, 3))
F_def_ens = np.array([[1.65, 0.75, 0.0], [0.0, 0.80, 0.0], [0.0, 0.0, 1.0 / (1.65 * 0.80)]])
Q_def = Q_eq @ F_def_ens.T
C_emp = (Q_def.T @ Q_def) / n_ens

spd_eq = tensors_kinematics.check_spd_conformation(np.eye(3), G0=1.0)
spd_emp = tensors_kinematics.check_spd_conformation(C_emp, G0=1.0)
minor1 = C_emp[0, 0]
minor2 = float(np.linalg.det(C_emp[:2, :2]))
minor3 = float(np.linalg.det(C_emp))

print(f"Equilibrium C = I : is_spd={spd_eq['is_spd']}, psi/G0={spd_eq['free_energy_hookean']:.3e}")
print(f"Deformed ensemble : is_spd={spd_emp['is_spd']}, min_eig={spd_emp['min_eigenvalue']:.4f}, psi/G0={spd_emp['free_energy_hookean']:.4f}")
print(f"Sylvester minors  : Delta_1={minor1:.4f} > 0, Delta_2={minor2:.4f} > 0, Delta_3={minor3:.4f} > 0")
assert spd_eq["free_energy_hookean"] == 0.0
assert spd_emp["is_spd"] and spd_emp["free_energy_hookean"] > 0.4
assert minor1 > 0.0 and minor2 > 0.0 and minor3 > 0.0

c12_grid = np.linspace(-1.95, 1.95, 160)
c11_fixed = 2.0
c22_grid = np.linspace(0.05, 3.0, 160)
C12, C22 = np.meshgrid(c12_grid, c22_grid)
DET2 = c11_fixed * C22 - C12**2
PSI2 = np.where(DET2 > 1e-4, 0.5 * (c11_fixed + C22 - np.log(np.maximum(DET2, 1e-4)) - 2.0), np.nan)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
cf = axes[0].contourf(C12, C22, PSI2, levels=np.linspace(0.0, 3.5, 15), cmap="josey2024")
plt.colorbar(cf, ax=axes[0], label=r"Free energy $\psi / G_0$")
axes[0].plot(c12_grid, (c12_grid**2) / c11_fixed, "r-", lw=2.2, label=r"Boundary $\det\mathbf{C} = 0$")
axes[0].fill_between(c12_grid, 0.0, np.minimum(3.0, (c12_grid**2) / c11_fixed), color="#b82531", alpha=0.18, label="Not positive definite")
axes[0].set_xlim(-1.95, 1.95)
axes[0].set_ylim(0.05, 3.0)
axes[0].set_xlabel(r"Shear conformation $C_{12}$")
axes[0].set_ylabel(r"Transverse conformation $C_{22}$ (at $C_{11}=2$)")
axes[0].set_title(r"Free energy on a slice of the cone")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

lam_vals = np.logspace(-1.2, 1.0, 200)
axes[1].plot(lam_vals, 0.5 * (lam_vals - np.log(lam_vals) - 1.0), color="#4d66b3", lw=2.2, label=r"1-D mode $\frac{1}{2}(\lambda_i - \ln\lambda_i - 1)$")
axes[1].axvline(1.0, color="gray", ls=":", label=r"Equilibrium $\lambda_i = 1$ ($\psi=0$)")
axes[1].set_xlabel(r"Principal conformation eigenvalue $\lambda_i > 0$")
axes[1].set_ylabel(r"Modal free energy $\psi_i / G_0$")
axes[1].set_title(r"Free energy of one principal direction")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. Work, free energy and dissipation

In an isothermal flow the power of the polymer stress, $P _ {\mathrm{stress}} = \boldsymbol{\tau} _ p : \mathbf{D}$, must equal the rate of change of the stored free energy, $\dot{\psi}$, plus a dissipation $\Phi _ {\mathrm{diss}}$ that is never negative. For the Oldroyd-B model the conformation tensor obeys $\dot{\mathbf{C}} = \mathbf{L}\mathbf{C} + \mathbf{C}\mathbf{L}^\top - \frac{1}{\lambda}(\mathbf{C} - \mathbf{I})$. Differentiating $\psi(\mathbf{C})$ along this evolution gives the stress as a derivative of the free energy, $\boldsymbol{\tau} _ p = 2\mathbf{C}\frac{\partial\psi}{\partial\mathbf{C}} = G_0(\mathbf{C} - \mathbf{I})$, and the balance

$$
\underbrace{\boldsymbol{\tau}_p : \mathbf{D}}_{\text{Stress power } P_{\mathrm{stress}}} = \frac{d\psi}{dt} + \underbrace{\frac{G_0}{2\lambda}\operatorname{tr}\!\left(\mathbf{C} + \mathbf{C}^{-1} - 2\mathbf{I}\right)}_{\Phi_{\mathrm{diss}} = \frac{G_0}{2\lambda}\sum_{i=1}^d \frac{(\lambda_i - 1)^2}{\lambda_i} \geq 0}.
$$

In start-up of shear the work of the flow increases the free energy ($\dot{\psi} > 0$) until the steady state, in which $\dot{\psi} = 0$ and all the power is dissipated, $P _ {\mathrm{stress}} = \Phi _ {\mathrm{diss}} > 0$. When the flow stops ($\mathbf{D} = \mathbf{0}$), the power is zero and the stored energy decreases monotonically, $\dot{\psi} = -\Phi _ {\mathrm{diss}} \leq 0$.''',
        "demo2_code": r'''heading("Demonstration 2: work, free energy and dissipation in start-up and cessation of shear")

G0_cd = 4.0
lam_cd = 0.8
eta_p_cd = G0_cd * lam_cd
t_cd = np.linspace(0.0, 3.2, 321)
t_stop = 1.6

L_cess_fn = lambda tv: np.array([[0.0, 3.0 if tv < t_stop else 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
sol_cd = tensors_kinematics.integrate_homogeneous_constitutive(
    L_cess_fn, t_cd, lam=lam_cd, eta_p=eta_p_cd, model="oldroyd_b", formulation="log_psi"
)

psi_t = np.zeros_like(t_cd)
p_stress = np.zeros_like(t_cd)
phi_diss = np.zeros_like(t_cd)

for k, tv in enumerate(t_cd):
    Ck = sol_cd["C_hist"][k]
    chk = tensors_kinematics.check_spd_conformation(Ck, G0=G0_cd)
    assert chk["is_spd"]
    psi_t[k] = chk["free_energy_hookean"]
    Lk = L_cess_fn(float(tv))
    Dk = 0.5 * (Lk + Lk.T)
    p_stress[k] = float(np.sum(sol_cd["tau_p_hist"][k] * Dk))
    C_inv = np.linalg.inv(Ck)
    phi_diss[k] = (0.5 * G0_cd / lam_cd) * float(np.trace(Ck + C_inv - 2.0 * np.eye(3)))

dpsi_dt = np.gradient(psi_t, t_cd)
# Exclude the discontinuous shear-rate jump neighborhood around t_stop for smooth FD budget check:
smooth_mask = (np.abs(t_cd - t_stop) > 0.04) & (t_cd > 0.02) & (t_cd < 3.18)
budget_err = float(np.max(np.abs(p_stress[smooth_mask] - (dpsi_dt[smooth_mask] + phi_diss[smooth_mask]))))
work_in = float(trapezoid(p_stress, t_cd))
diss_tot = float(trapezoid(phi_diss, t_cd)) + float(psi_t[-1] - psi_t[0])

print(f"Pointwise Clausius-Duhem residual max |P - (dpsi/dt + Phi_diss)|: {budget_err:.3e} W/m^3")
print(f"Integrated mechanical work = {work_in:.4f} J/m^3 against (diss + Delta_psi) = {diss_tot:.4f} J/m^3")
assert budget_err < 2e-2
assert abs(work_in - diss_tot) / work_in < 5e-3
assert np.all(phi_diss >= -1e-14)
assert np.all(dpsi_dt[t_cd > t_stop + 0.05] <= 1e-12)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(t_cd, p_stress, color="#4d66b3", lw=2.0, label=r"Stress power $\tau_p : \mathbf{D}$")
axes[0].plot(t_cd, dpsi_dt, color="#4d99bf", lw=2.0, label=r"Storage rate $d\psi / dt$")
axes[0].plot(t_cd, phi_diss, color="#b82531", lw=2.0, label=r"Dissipation $\Phi_{\mathrm{diss}} \geq 0$")
axes[0].axvline(t_stop, color="gray", ls=":", label="Cessation $t=1.6$ s")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Power density [$\mathrm{W/m^3}$]")
axes[0].set_title(r"Power balance")
axes[0].legend(fontsize=8)

axes[1].plot(t_cd, psi_t, color="#802e80", lw=2.2, label=r"Stored free energy $\psi(t)$")
axes[1].axvline(t_stop, color="gray", ls=":")
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Free-energy density $\psi(\mathbf{C})$ [$\mathrm{J/m^3}$]")
axes[1].set_title(r"Stored free energy")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. Uniaxial extension: the divergence at $\mathrm{Wi} = 1/2$

The Oldroyd-B model, with its linear spring, fails in extension whatever the accuracy of the solver. In steady uniaxial extension, $\mathbf{L} = \operatorname{diag}(\dot{\varepsilon}, -\dot{\varepsilon}/2, -\dot{\varepsilon}/2)$, with the Weissenberg number $\mathrm{Wi} = \lambda\dot{\varepsilon}$, the equation for the axial component is

$$
\frac{dC_{xx}}{dt} = \left(2\dot{\varepsilon} - \frac{1}{\lambda}\right)C_{xx} + \frac{1}{\lambda} \implies C_{xx}^{\mathrm{steady}} = \frac{1}{1 - 2\mathrm{Wi}} \quad (\mathrm{Wi} < \tfrac{1}{2}), \qquad \mathrm{Tr}_{\mathrm{Oldroyd\text{-}B}}(\mathrm{Wi}) \equiv \frac{\tau_{xx} - \tau_{yy}}{\eta_p\dot{\varepsilon}} = \frac{3}{(1 - 2\mathrm{Wi})(1 + \mathrm{Wi})}.
$$

For $\mathrm{Wi} \to 0$ the Trouton ratio tends to the Newtonian value 3. At $\mathrm{Wi} = 1/2$ the rate of stretching by the flow, $2\dot{\varepsilon}$, equals the rate of relaxation, $1/\lambda$, and $C _ {xx}$ and the extensional viscosity diverge. Two modifications available in `integrate_homogeneous_constitutive` remove this divergence:
1. The FENE-P model (finite extensibility with the approximation of Peterlin) replaces the relaxation term by $-\big(\frac{b - d}{b - \operatorname{tr}\mathbf{C}}\mathbf{C} - \mathbf{I}\big)/\lambda$. The trace then stays below $b$, and the Trouton ratio approaches a plateau of $2b$ at high $\mathrm{Wi}$.
2. The Giesekus (1982) model adds the quadratic term $-\frac{\alpha}{\lambda}(\mathbf{C} - \mathbf{I})^2$, with $0 < \alpha < 1$, which stands for a drag that depends on the orientation. The Trouton ratio then tends to $2/\alpha$.''',
        "demo3_code": r'''heading("Demonstration 3: Trouton ratios of the Oldroyd-B, FENE-P and Giesekus models")

wi_ext_ob = np.linspace(0.02, 0.40, 8)
wi_ext_nl = np.linspace(0.02, 1.60, 12)
t_ext_ob = np.linspace(0.0, 65.0, 326)
t_ext = np.linspace(0.0, 10.0, 121)

tr_ob_num = []
for w in wi_ext_ob:
    L_u = np.diag([float(w), -0.5 * float(w), -0.5 * float(w)])
    res = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t, L=L_u: L, t_ext_ob, lam=1.0, eta_p=1.0, model="oldroyd_b")
    tr_ob_num.append(float(res["tau_p_hist"][-1, 0, 0] - res["tau_p_hist"][-1, 1, 1]) / float(w))

tr_fenep_50, tr_fenep_120, tr_gies_02 = [], [], []
for w in wi_ext_nl:
    L_u = np.diag([float(w), -0.5 * float(w), -0.5 * float(w)])
    rf50 = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t, L=L_u: L, t_ext, lam=1.0, eta_p=1.0, model="fenep", b_fenep=50.0)
    rf120 = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t, L=L_u: L, t_ext, lam=1.0, eta_p=1.0, model="fenep", b_fenep=120.0)
    rg02 = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t, L=L_u: L, t_ext, lam=1.0, eta_p=1.0, model="giesekus", alpha_giesekus=0.2)
    tr_fenep_50.append(float(rf50["tau_p_hist"][-1, 0, 0] - rf50["tau_p_hist"][-1, 1, 1]) / float(w))
    tr_fenep_120.append(float(rf120["tau_p_hist"][-1, 0, 0] - rf120["tau_p_hist"][-1, 1, 1]) / float(w))
    tr_gies_02.append(float(rg02["tau_p_hist"][-1, 0, 0] - rg02["tau_p_hist"][-1, 1, 1]) / float(w))

tr_ob_exact = 3.0 / ((1.0 - 2.0 * wi_ext_ob) * (1.0 + wi_ext_ob))
rel_err_ob = float(np.max(np.abs(np.array(tr_ob_num) - tr_ob_exact) / tr_ob_exact))
print(f"Oldroyd-B Trouton ratio (Wi <= 0.40) max rel err: {rel_err_ob:.3e}")
print(f"Wi -> 0 Trouton limit (FENE-P b=120): {tr_fenep_120[0]:.3f} (exact Newtonian = 3.0)")
print(f"Wi = 1.6 Trouton ratios -> FENE-P(b=50): {tr_fenep_50[-1]:.1f}, FENE-P(b=120): {tr_fenep_120[-1]:.1f}, Giesekus(a=0.2): {tr_gies_02[-1]:.2f}")
assert rel_err_ob < 1e-2
assert 2.95 < tr_fenep_120[0] < 3.25
assert tr_fenep_120[-1] > 2.0 * tr_fenep_50[-1]
assert 7.5 < tr_gies_02[-1] < 10.0  # Approaches 2 / alpha = 10 from below

wi_fine = np.linspace(0.0, 0.485, 200)
fig, ax = plt.subplots(figsize=(7.6, 4.0))
ax.semilogy(wi_fine, 3.0 / ((1.0 - 2.0 * wi_fine) * (1.0 + wi_fine)), "k-", lw=2.0, label=r"Exact Oldroyd-B $3/[(1-2\mathrm{Wi})(1+\mathrm{Wi})]$")
ax.semilogy(wi_ext_ob, tr_ob_num, "ko", ms=5, label="Oldroyd-B numerical")
ax.semilogy(wi_ext_nl, tr_fenep_120, "-s", color="#4d66b3", ms=4.5, lw=1.9, label="FENE-P ($b = 120$)")
ax.semilogy(wi_ext_nl, tr_fenep_50, "-^", color="#4d99bf", ms=4.5, lw=1.9, label="FENE-P ($b = 50$)")
ax.semilogy(wi_ext_nl, tr_gies_02, "-d", color="#b82531", ms=4.5, lw=1.9, label=r"Giesekus ($\alpha = 0.2 \to 2/\alpha = 10$)")
ax.axvline(0.5, color="gray", ls="--", lw=1.5, label=r"Divergence at $\mathrm{Wi} = 1/2$")
ax.set_xlabel(r"Extensional Weissenberg number $\mathrm{Wi} = \lambda\dot{\varepsilon}$")
ax.set_ylabel(r"Trouton ratio $\eta_{E,p} / \eta_p$")
ax.set_title(r"Trouton ratio in uniaxial extension")
ax.legend(fontsize=8)
plt.show()''',
        "post3_sec4_md": r'''## 4. FENE-P and Giesekus models in simple shear

Both the FENE-P and the Giesekus model keep the extensional stress finite and predict shear thinning in simple shear, but they differ in the second normal stress difference $N_2 = \tau _ {yy} - \tau _ {zz}$:
- In the FENE-P model the relaxation term is a scalar function times $\mathbf{C}$, so that $C _ {yy} = C _ {zz}$ and $N_2 = 0$ in simple shear. The model is used for dilute solutions.
- In the Giesekus model the quadratic term couples $C _ {xy}^2$ into $C _ {yy}$, which becomes smaller than $C _ {zz}$, so that $N_2 < 0$. The model is used for concentrated solutions and melts, with $0 < \alpha \leq 1/2$; for larger $\alpha$ the shear stress decreases with shear rate.''',
        "demo4_code": r'''heading("Demonstration 4: FENE-P and Giesekus models in simple shear")

wi_sh_grid = np.logspace(-1.0, 1.2, 10)
t_sh_long = np.linspace(0.0, 14.0, 161)

eta_fp, eta_gk, n2n1_fp, n2n1_gk = [], [], [], []
for w in wi_sh_grid:
    L_s = np.array([[0.0, float(w), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    s_fp = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t, L=L_s: L, t_sh_long, lam=1.0, eta_p=1.0, model="fenep", b_fenep=40.0)
    s_gk = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t, L=L_s: L, t_sh_long, lam=1.0, eta_p=1.0, model="giesekus", alpha_giesekus=0.25)
    tfp, tgk = s_fp["tau_p_hist"][-1], s_gk["tau_p_hist"][-1]
    eta_fp.append(float(tfp[0, 1] / w))
    eta_gk.append(float(tgk[0, 1] / w))
    n2n1_fp.append(float((tfp[1, 1] - tfp[2, 2]) / max(tfp[0, 0] - tfp[1, 1], 1e-12)))
    n2n1_gk.append(float((tgk[1, 1] - tgk[2, 2]) / max(tgk[0, 0] - tgk[1, 1], 1e-12)))

print(f"FENE-P (b=40)     at Wi=10 -> eta/eta_p={eta_fp[-2]:.3f}, N2/N1={n2n1_fp[-2]:.3e}")
print(f"Giesekus (a=0.25) at Wi=10 -> eta/eta_p={eta_gk[-2]:.3f}, N2/N1={n2n1_gk[-2]:.3f}")
assert max(abs(x) for x in n2n1_fp) < 1e-8
assert n2n1_gk[0] < -0.10 and eta_gk[-1] < 0.25 and eta_fp[-1] < 0.55

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].loglog(wi_sh_grid, eta_fp, "-o", color="#4d66b3", lw=2.0, ms=4.5, label="FENE-P ($b=40$)")
axes[0].loglog(wi_sh_grid, eta_gk, "-s", color="#b82531", lw=2.0, ms=4.5, label=r"Giesekus ($\alpha=0.25$)")
axes[0].axhline(1.0, color="gray", ls=":", label=r"Oldroyd-B constant $\eta_p$")
axes[0].set_xlabel(r"Shear Weissenberg number $\mathrm{Wi} = \lambda\dot{\gamma}$")
axes[0].set_ylabel(r"Normalized shear viscosity $\eta_p(\mathrm{Wi}) / \eta_{p,0}$")
axes[0].set_title(r"Shear viscosity")
axes[0].legend(fontsize=8.5)

axes[1].semilogx(wi_sh_grid, n2n1_fp, "-o", color="#4d66b3", lw=2.0, ms=4.5, label=r"FENE-P ($N_2 \equiv 0$)")
axes[1].semilogx(wi_sh_grid, n2n1_gk, "-s", color="#b82531", lw=2.0, ms=4.5, label=r"Giesekus ($N_2 < 0$)")
axes[1].axhline(-0.125, color="gray", ls="--", label=r"Low-$\mathrm{Wi}$ Giesekus limit $-\alpha / 2 = -0.125$")
axes[1].set_xlabel(r"Shear Weissenberg number $\mathrm{Wi} = \lambda\dot{\gamma}$")
axes[1].set_ylabel(r"Normal stress ratio $N_2 / N_1$")
axes[1].set_title(r"Normal-stress ratio")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The cell below prints the source of `tensors_kinematics.check_spd_conformation`. The function computes the symmetry error $\max _ {i,j}\lvert C _ {ij} - C _ {ji}\rvert$ and the smallest eigenvalue of the symmetric part of $\mathbf{C}$, and evaluates the logarithm of the determinant as $\sum_i \ln\lambda_i$ only if that eigenvalue exceeds a tolerance.

### Check against the package

The check below verifies the relation $\boldsymbol{\tau} _ p = 2\mathbf{C}\frac{\partial\psi}{\partial\mathbf{C}} = G_0(\mathbf{C} - \mathbf{I})$ numerically. It differentiates $\psi(\mathbf{C} + \epsilon\mathbf{E} _ {ij})$ by central differences in all coordinate directions $\mathbf{E} _ {ij}$, for an anisotropic positive definite $\mathbf{C}$, and compares the result with $G_0(\mathbf{C} - \mathbf{I})$; the difference is below $10^{-8}$.''',
        "inside_code": r'''heading("Inside the algorithm: the free energy and the stress derived from it")
print(show_source(tensors_kinematics.check_spd_conformation))

C_probe = np.array([[2.6, 0.85, -0.25], [0.85, 1.15, 0.20], [-0.25, 0.20, 0.75]], dtype=float)
G0_probe = 3.5

def psi_pure_numpy(C_mat: np.ndarray, G0_val: float) -> float:
    return 0.5 * G0_val * (float(np.trace(C_mat)) - math.log(float(np.linalg.det(C_mat))) - C_mat.shape[0])

eps_fd = 1e-6
dpsi_dC = np.zeros((3, 3), dtype=float)
for i in range(3):
    for j in range(3):
        E = np.zeros((3, 3), dtype=float)
        E[i, j] = 1.0
        # Differentiate on the unrestricted GL+(3) matrix manifold so (dpsi/dC)_ij = (G0/2)*(delta_ij - (C^-1)_ji):
        p_plus = psi_pure_numpy(C_probe + eps_fd * E, G0_probe)
        p_minus = psi_pure_numpy(C_probe - eps_fd * E, G0_probe)
        dpsi_dC[i, j] = (p_plus - p_minus) / (2.0 * eps_fd)

tau_from_thermodynamics = 2.0 * (C_probe @ dpsi_dC.T)
tau_kramers_exact = G0_probe * (C_probe - np.eye(3))
grad_err = float(np.linalg.norm(tau_from_thermodynamics - tau_kramers_exact, ord="fro"))
pkg_psi = tensors_kinematics.check_spd_conformation(C_probe, G0=G0_probe)["free_energy_hookean"]

print(f"NumPy psi(C) = {psi_pure_numpy(C_probe, G0_probe):.8f} against package = {pkg_psi:.8f}")
print(f"Thermodynamic stress ||2 C (dpsi/dC)^T - G0(C - I)||_F = {grad_err:.3e}")
assert abs(psi_pure_numpy(C_probe, G0_probe) - pkg_psi) < 1e-14
assert grad_err < 1e-8''',
        "check_code": r'''heading("Self-check for the exercises")
atlas_01 = [entry for entry in constants_benchmarks.RHEO_ATLAS_DB if entry["lecture"] == "01"]
assert len(atlas_01) == 1
assert budget_err < 2e-2 and grad_err < 1e-8
assert max(abs(x) for x in n2n1_fp) < 1e-8 and n2n1_gk[0] < -0.10
print("All checks passed.")''',
        "ex1_problem": r'''Check with `tensors_kinematics.integrate_homogeneous_constitutive` that the Trouton ratio $(\tau _ {xx} - \tau _ {yy})/(\eta_p\dot{\varepsilon})$ of an Oldroyd-B fluid is $\frac{3}{(1 - 2\mathrm{Wi})(1 + \mathrm{Wi})}$ in uniaxial extension and $\frac{4}{1 - 4\mathrm{Wi}^2}$ in planar extension, for $0.02 \le \mathrm{Wi} \le 0.40$.''',
        "ex1_code": r'''heading("Exercise 1: Trouton ratios in uniaxial and planar extension")

wi_ex1 = np.linspace(0.02, 0.40, 9)
t_ex1 = np.linspace(0.0, 65.0, 326)
tr_uni_num, tr_pl_num = [], []

for w in wi_ex1:
    L_u = np.diag([float(w), -0.5 * float(w), -0.5 * float(w)])
    L_p = np.diag([float(w), -float(w), 0.0])
    su = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t, L=L_u: L, t_ex1, lam=1.0, eta_p=1.0, model="oldroyd_b")
    sp = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t, L=L_p: L, t_ex1, lam=1.0, eta_p=1.0, model="oldroyd_b")
    tr_uni_num.append(float(su["tau_p_hist"][-1, 0, 0] - su["tau_p_hist"][-1, 1, 1]) / float(w))
    tr_pl_num.append(float(sp["tau_p_hist"][-1, 0, 0] - sp["tau_p_hist"][-1, 1, 1]) / float(w))

tr_uni_ex = 3.0 / ((1.0 - 2.0 * wi_ex1) * (1.0 + wi_ex1))
tr_pl_ex = 4.0 / (1.0 - 4.0 * (wi_ex1**2))
err_u = float(np.max(np.abs(np.array(tr_uni_num) - tr_uni_ex) / tr_uni_ex))
err_p = float(np.max(np.abs(np.array(tr_pl_num) - tr_pl_ex) / tr_pl_ex))

print(f"Low-Wi Trouton limits (Wi=0.02): uniaxial = {tr_uni_num[0]:.3f} (exact {tr_uni_ex[0]:.3f}), planar = {tr_pl_num[0]:.3f} (exact {tr_pl_ex[0]:.3f})")
print(f"Max relative error across Wi <= 0.40: uniaxial = {err_u:.3e}, planar = {err_p:.3e}")
assert err_u < 5e-3 and err_p < 5e-3

fig, ax = plt.subplots(figsize=(7.2, 3.8))
w_curve = np.linspace(0.0, 0.48, 200)
ax.semilogy(w_curve, 3.0 / ((1.0 - 2.0 * w_curve) * (1.0 + w_curve)), "-", color="#4d66b3", lw=2.0, label=r"Exact uniaxial $3/[(1-2\mathrm{Wi})(1+\mathrm{Wi})]$")
ax.semilogy(wi_ex1, tr_uni_num, "o", color="#4d66b3", ms=5, label="Numerical uniaxial")
ax.semilogy(w_curve, 4.0 / (1.0 - 4.0 * w_curve**2), "-", color="#b82531", lw=2.0, label=r"Exact planar $4/(1 - 4\mathrm{Wi}^2)$")
ax.semilogy(wi_ex1, tr_pl_num, "s", color="#b82531", ms=5, label="Numerical planar")
ax.axvline(0.5, color="gray", ls=":", label=r"Divergence at $\mathrm{Wi} = 0.5$")
ax.set_xlabel(r"Extensional Weissenberg number $\mathrm{Wi} = \lambda\dot{\varepsilon}$")
ax.set_ylabel("Trouton ratio")
ax.set_title(r"Uniaxial and planar Trouton ratios")
ax.legend(fontsize=8)
log_ticks(ax, "y", [3, 6, 10, 20, 40])
plt.show()''',
        "ex1_explain": r'''**Explanation.** In planar extension ($L _ {xx} = \dot{\varepsilon}$, $L _ {yy} = -\dot{\varepsilon}$, $L _ {zz} = 0$) the steady conformation is $C _ {xx} = (1 - 2\mathrm{Wi})^{-1}$, $C _ {yy} = (1 + 2\mathrm{Wi})^{-1}$, $C _ {zz} = 1$, so that $C _ {xx} - C _ {yy} = 4\mathrm{Wi}/(1 - 4\mathrm{Wi}^2)$ and the Trouton ratio tends to 4 at low rates, against 3 in uniaxial extension. The largest rate of stretching is $\dot{\varepsilon}$ in both flows, and both ratios diverge at $\mathrm{Wi} = 1/2$. The integrator reproduces both formulas with a relative error below $4\times10^{-6}$.''',
        "ex2_problem": r'''Take the symmetric $3\times 3$ tensor family $\mathbf{C}(s)$ with non-zero entries $C _ {11} = 2.2$, $C _ {22} = 0.30$, $C _ {33} = 1.0$, and $C _ {12} = C _ {21} = s$, which is positive definite for $s < s _ {\mathrm{crit}} = \sqrt{2.2 \times 0.30} \approx 0.8124$. For $s$ up to 0.95 compute the leading minor $\Delta_2(s)$, the smallest eigenvalue $\lambda _ {\min}(s)$, whether the Cholesky factorization fails, and the dissipation $\Phi _ {\mathrm{diss}}(s)$ of the Oldroyd-B model.''',
        "ex2_code": r'''heading("Exercise 2: a conformation tensor that is not positive definite")

s_crit = math.sqrt(2.2 * 0.30)
s_sweep = np.linspace(0.0, 0.98, 120)
min_eigs, delta2_vals, phi_vals = [], [], []

for s_val in s_sweep:
    C_s = np.array([[2.2, float(s_val), 0.0], [float(s_val), 0.30, 0.0], [0.0, 0.0, 1.0]])
    ev = np.linalg.eigvalsh(C_s)
    min_eigs.append(float(np.min(ev)))
    delta2_vals.append(float(np.linalg.det(C_s[:2, :2])))
    if abs(np.prod(ev)) > 1e-4:
        phi_vals.append(0.5 * float(np.sum(((ev - 1.0) ** 2) / ev)))
    else:
        phi_vals.append(np.nan)

C_broken = np.array([[2.2, 0.95, 0.0], [0.95, 0.30, 0.0], [0.0, 0.0, 1.0]])
audit_broken = tensors_kinematics.check_spd_conformation(C_broken, G0=1.0)
chol_failed = False
try:
    np.linalg.cholesky(C_broken)
except np.linalg.LinAlgError:
    chol_failed = True

ev_b = audit_broken["eigenvalues"]
phi_broken = 0.5 * float(np.sum(((ev_b - 1.0) ** 2) / ev_b))
print(f"Critical SPD shear bound s_crit = {s_crit:.4f}")
print(f"At s = 0.95: is_spd={audit_broken['is_spd']}, min_eig={audit_broken['min_eigenvalue']:.4f}, det(C)={audit_broken['det_C']:.4f}")
print(f"Cholesky LinAlgError raised: {chol_failed} | dissipation Phi_diss = {phi_broken:.3f} < 0")

assert not audit_broken["is_spd"]
assert chol_failed
assert audit_broken["min_eigenvalue"] < -0.08
assert phi_broken < -3.0

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(s_sweep, delta2_vals, color="#4d66b3", lw=2.0, label=r"Sylvester minor $\Delta_2 = C_{11}C_{22} - s^2$")
axes[0].plot(s_sweep, min_eigs, color="#b82531", lw=2.0, label=r"Minimum eigenvalue $\lambda_{\min}$")
axes[0].axhline(0.0, color="k", lw=1.0)
axes[0].axvline(s_crit, color="gray", ls="--", label=rf"$s_{{\mathrm{{crit}}}} = {s_crit:.3f}$")
axes[0].set_xlabel(r"Off-diagonal shear component $s = C_{12}$")
axes[0].set_ylabel("Minor and eigenvalue")
axes[0].set_title(r"Second minor and smallest eigenvalue")
axes[0].legend(fontsize=8)

axes[1].plot(s_sweep, phi_vals, color="#802e80", lw=2.1, label=r"$\Phi_{\mathrm{diss}} / (G_0/\lambda)$")
axes[1].axhline(0.0, color="k", lw=1.0)
axes[1].axvline(s_crit, color="gray", ls="--")
axes[1].set_ylim(-15.0, 15.0)
axes[1].set_xlabel(r"Off-diagonal shear component $s = C_{12}$")
axes[1].set_ylabel(r"Normalized dissipation $\Phi_{\mathrm{diss}}\lambda / G_0$")
axes[1].set_title(r"Dissipation computed from $\mathbf{C}$")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** When $\Delta_2$ passes through zero the smallest eigenvalue changes sign, and its contribution $(\lambda _ {\min} - 1)^2/\lambda _ {\min}$ to the dissipation jumps from $+\infty$ to $-\infty$. At $s = 0.95$ the smallest eigenvalue is $-0.094$, the Cholesky factorization fails and the dissipation is $-5.9$. A tensor of this kind in a flow calculation returns energy to the flow instead of dissipating it, and the calculation diverges. Replacing negative eigenvalues by a small positive number changes the stress without a physical basis; Lecture 2 avoids the problem by evolving $\boldsymbol{\Psi} = \log\mathbf{C}$.''',
        "ex3_problem": r'''Write a fourth-order Runge–Kutta solver in NumPy for the Giesekus model ($G_0 = 2.5\ \mathrm{Pa}$, $\lambda = 0.6\ \mathrm{s}$, $\alpha = 0.3$) in start-up of shear at $5.0\ \mathrm{s}^{-1}$ followed by cessation at $t = 1.2\ \mathrm{s}$. Compare the shear stress with `integrate_homogeneous_constitutive`, and check that the dissipation $\Phi _ {\mathrm{diss}}^{\mathrm{G}} = \frac{G_0}{2\lambda}\operatorname{tr}[(\mathbf{I} - \mathbf{C}^{-1})((\mathbf{C}-\mathbf{I}) + \alpha(\mathbf{C}-\mathbf{I})^2)]$ is never negative.''',
        "ex3_code": r'''heading("Exercise 3: a Runge-Kutta solver for the Giesekus model, and its dissipation")

G0_g, lam_g, alpha_g = 2.5, 0.6, 0.3
eta_p_g = G0_g * lam_g
t_g = np.linspace(0.0, 2.4, 481)
dt_g = float(t_g[1] - t_g[0])
L_g_fn = lambda tv: np.array([[0.0, 5.0 if tv < 1.2 else 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

def rhs_giesekus(C_m: np.ndarray, tv: float) -> np.ndarray:
    L_m = L_g_fn(tv)
    cm1 = C_m - np.eye(3)
    return L_m @ C_m + C_m @ L_m.T - (cm1 + alpha_g * (cm1 @ cm1)) / lam_g

C_rk4 = np.zeros((t_g.size, 3, 3), dtype=float)
C_rk4[0] = np.eye(3)
for k in range(t_g.size - 1):
    tk = float(t_g[k])
    Ck = C_rk4[k]
    k1 = rhs_giesekus(Ck, tk)
    k2 = rhs_giesekus(Ck + 0.5 * dt_g * k1, tk + 0.5 * dt_g)
    k3 = rhs_giesekus(Ck + 0.5 * dt_g * k2, tk + 0.5 * dt_g)
    k4 = rhs_giesekus(Ck + dt_g * k3, tk + dt_g)
    C_rk4[k + 1] = 0.5 * ((Ck + (dt_g / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)) + (Ck + (dt_g / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).T)

pkg_g = tensors_kinematics.integrate_homogeneous_constitutive(
    L_g_fn, t_g, lam=lam_g, eta_p=eta_p_g, model="giesekus", alpha_giesekus=alpha_g, formulation="log_psi"
)

tau_rk4 = G0_g * (C_rk4 - np.eye(3)[None, :, :])
err_tau_g = float(np.max(np.abs(tau_rk4[:, 0, 1] - pkg_g["tau_p_hist"][:, 0, 1])))

phi_hook = np.zeros_like(t_g)
phi_gies = np.zeros_like(t_g)
for k in range(t_g.size):
    Ck = C_rk4[k]
    ev = np.linalg.eigvalsh(Ck)
    assert np.all(ev > 0.0)
    phi_hook[k] = (0.5 * G0_g / lam_g) * float(np.sum(((ev - 1.0) ** 2) / ev))
    phi_gies[k] = (0.5 * G0_g / lam_g) * float(np.sum(((ev - 1.0) ** 2) * (1.0 + alpha_g * (ev - 1.0)) / ev))

print(f"Max |tau_xy(RK4) - tau_xy(computational_rheology_applied log_psi)|: {err_tau_g:.3e} Pa")
print(f"Min Giesekus dissipation: {np.min(phi_gies):.3e} W/m^3 (strictly >= 0 for alpha in [0, 1])")
assert err_tau_g < 1e-2
assert np.all(phi_gies >= -1e-14)

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(t_g, pkg_g["tau_p_hist"][:, 0, 1], "k-", lw=2.2, label="Package solver (log-conformation)")
axes[0].plot(t_g[::10], tau_rk4[::10, 0, 1], "o", color="#4d66b3", ms=4.5, label=r"This solver, RK4 $\tau_{xy}$")
axes[0].plot(t_g, tau_rk4[:, 1, 1] - tau_rk4[:, 2, 2], "--", color="#b82531", lw=1.8, label="This solver, RK4 $N_2(t) < 0$")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel("Stress [Pa]")
axes[0].set_title(r"Stresses")
axes[0].legend(fontsize=8)

axes[1].plot(t_g, phi_gies, color="#4d99bf", lw=2.1, label=r"Total Giesekus $\Phi_{\mathrm{diss}}^{\mathrm{G}}$")
axes[1].plot(t_g, phi_hook, "--", color="#802e80", lw=1.8, label=r"Linear part $\Phi_{\mathrm{diss}}^{\mathrm{Hookean}}$")
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Dissipation [$\mathrm{W/m^3}$]")
axes[1].set_title(r"Dissipation")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** In principal axes the Giesekus term multiplies the dissipation $(\lambda_i - 1)^2/\lambda_i$ of each eigenvalue by $1 + \alpha(\lambda_i - 1) = (1 - \alpha) + \alpha\lambda_i$, which is positive for $\lambda_i > 0$ and $0 \le \alpha \le 1$. The dissipation is therefore non-negative for every positive definite conformation tensor; the computed minimum is zero, the value at rest. The shear stresses of the two integrators differ by at most $6.5\times10^{-3}$ Pa.''',
    },
    {
        "num": r'''02''',
        "slug": r'''02_log_conformation''',
        "title": r'''2. The high Weissenberg number problem and the log-conformation formulation''',
        "hook": r'''For many years calculations of viscoelastic flow failed to converge above a Weissenberg number of order 1, whatever the constitutive model and however fine the grid. This is known as the high Weissenberg number problem. Near stagnation points and corners the conformation tensor grows exponentially in space and in time; a polynomial discretization cannot follow this growth, and a time step or an interpolation produces a tensor that is not positive definite.

Fattal and Kupferman (2004) proposed to evolve the logarithm $\boldsymbol{\Psi} = \log\mathbf{C}$ instead. An exponential profile of $\mathbf{C}$ is a linear profile of $\boldsymbol{\Psi}$, and $\exp\boldsymbol{\Psi}$ is positive definite whatever the numerical error. This lecture derives the equation for $\boldsymbol{\Psi}$, treats the case of equal eigenvalues, and compares the two formulations.''',
        "objectives": [
            r'''Explain the two causes of the high Weissenberg number problem: exponential growth of the conformation tensor, and discretizations that produce $\det\mathbf{C} \leq 0$.''',
            r'''Derive the decomposition $\mathbf{L} = \boldsymbol{\Omega} + \mathbf{B} + \mathbf{N}\mathbf{C}^{-1}$ of the velocity gradient and apply it with `tensors_kinematics.log_conformation_decompose` and `exp_conformation`.''',
            r'''Show that the factor $(\lambda_j - \lambda_i)^{-1}$ of the rotation term has a finite limit inside the commutator $[\boldsymbol{\Omega}, \boldsymbol{\Psi}]$ when two eigenvalues coincide.''',
            r'''Map the stability of the direct update and of the logarithmic update in the plane $(\mathrm{Wi}, \Delta t / \lambda)$, and check second-order convergence.''',
        ],
        "sec1_md": r'''## 1. Why direct integration fails: exponential profiles and polynomial approximations

Near a stagnation point or a re-entrant corner, where the local rate of extension is $\dot{\varepsilon}$, the conformation tensor grows exponentially along a streamline, $\mathbf{C}(x) \propto \exp[(2\dot{\varepsilon} - 1/\lambda)x/U]$. Finite-volume and finite-element schemes and explicit time steps approximate fields by polynomials. When a polynomial represents an exponential profile on a step $\Delta x$ or $\Delta t$ that is not small, it undershoots. The undershoot is largest relative to the smallest eigenvalue, which decays as $\lambda _ {\min}(\mathbf{C}) \sim e^{-\dot{\varepsilon}t}$, and it can make this eigenvalue zero or negative ($\det\mathbf{C} \le 0$); the calculation then diverges.

Fattal and Kupferman (2004) removed both difficulties with the one-to-one map between positive definite matrices and symmetric matrices:

$$
\mathbf{C} = \mathbf{R}\boldsymbol{\Lambda}\mathbf{R}^\top \iff \boldsymbol{\Psi} = \log\mathbf{C} \equiv \mathbf{R}(\log\boldsymbol{\Lambda})\mathbf{R}^\top, \qquad \mathbf{C} = \exp\boldsymbol{\Psi} \equiv \mathbf{R}(\exp\operatorname{diag}\boldsymbol{\Psi}_{\mathrm{eig}})\mathbf{R}^\top \succ \mathbf{0}.
$$

The map has two consequences:
1. An exponential profile becomes a linear one: if $\mathbf{C}(t) \sim e^{\alpha t}$ then $\boldsymbol{\Psi}(t) \sim \alpha t$, which a scheme of first or second order represents accurately.
2. Positive definiteness cannot be lost: for every finite symmetric $\boldsymbol{\Psi}$ the eigenvalues $\exp(\psi_i)$ of $\exp\boldsymbol{\Psi}$ are positive, and $\det(\exp\boldsymbol{\Psi}) = \exp(\operatorname{tr}\boldsymbol{\Psi}) > 0$.''',
        "demo1_code": r'''heading("Demonstration 1: exponential stretch, its logarithm, and a reversal of the flow")

t_exp = np.linspace(0.0, 2.2, 45)
eps_rate = 1.4  # Wi = 1.4 > 0.5 -> exponential growth
L_el = np.diag([eps_rate, -0.5 * eps_rate, -0.5 * eps_rate])
sol_exp = tensors_kinematics.integrate_homogeneous_constitutive(
    lambda _t: L_el, t_exp, lam=1.0, eta_p=1.0, model="oldroyd_b", formulation="log_psi"
)
c_xx = sol_exp["C_hist"][:, 0, 0]
c_yy = sol_exp["C_hist"][:, 1, 1]
psi_xx = np.log(c_xx)
psi_yy = np.log(c_yy)

# Stiff elongation followed by sudden reversal on a coarse step (dt = 0.5, lam = 0.22):
t_coarse = np.linspace(0.0, 3.0, 7)
L_stiff_base = np.diag([2.5, -1.25, -1.25])
L_rev_stiff = lambda tv: L_stiff_base if tv < 1.0 else -1.8 * L_stiff_base

eul_bad = tensors_kinematics.integrate_homogeneous_constitutive(
    L_rev_stiff, t_coarse, lam=0.22, eta_p=1.0, model="oldroyd_b", formulation="direct_euler"
)
log_good = tensors_kinematics.integrate_homogeneous_constitutive(
    L_rev_stiff, t_coarse, lam=0.22, eta_p=1.0, model="oldroyd_b", formulation="log_psi"
)

print(f"Exponential range at t=2.2: C_xx = {c_xx[-1]:.2f}, C_yy = {c_yy[-1]:.4f} | log-space Psi_xx = {psi_xx[-1]:.2f}, Psi_yy = {psi_yy[-1]:.2f}")
print(f"Coarse reversal (dt=0.5): direct_euler diverged: {eul_bad['blew_up']} (min det C = {eul_bad['min_det_C']:.3e})")
print(f"Coarse reversal (dt=0.5): log_psi      diverged: {log_good['blew_up']} (min det C = {log_good['min_det_C']:.3e} > 0)")
assert eul_bad["blew_up"] or eul_bad["min_det_C"] <= 0.0
assert (not log_good["blew_up"]) and log_good["min_det_C"] > 0.0

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(t_exp, c_xx, color="#b82531", lw=2.0, label=r"Exponential $C_{xx}(t)$")
axes[0].plot(t_exp, psi_xx, "--", color="#4d66b3", lw=2.2, label=r"Quasi-linear $\Psi_{xx}(t) = \ln C_{xx}$")
axes[0].plot(t_exp, np.abs(psi_yy), ":", color="#4d99bf", lw=2.0, label=r"$|\Psi_{yy}(t)| = |\ln C_{yy}|$")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda$")
axes[0].set_ylabel("Component magnitude")
axes[0].set_title(r"A growing component and its logarithm")
axes[0].legend(fontsize=8)

det_log_hist = [float(np.linalg.det(Cm)) for Cm in log_good["C_hist"]]
det_eul_hist = [float(np.linalg.det(Cm)) for Cm in eul_bad["C_hist"]]
eig_log_hist = [float(np.min(np.linalg.eigvalsh(Cm))) for Cm in log_good["C_hist"]]
eig_eul_hist = [float(np.min(np.linalg.eigvalsh(Cm))) for Cm in eul_bad["C_hist"]]
axes[1].plot(t_coarse, eig_log_hist, "-o", color="#4d99bf", lw=2.1, label="Log-conformation")
axes[1].plot(t_coarse, eig_eul_hist, "--s", color="#b82531", lw=2.0, label="Direct Euler update")
axes[1].axhline(0.0, color="k", lw=1.1)
axes[1].set_yscale("symlog", linthresh=1e-2)
axes[1].set_ylim(min(eig_eul_hist) * 3.0, max(eig_log_hist) * 3.0)
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Smallest eigenvalue of $\mathbf{C}$")
axes[1].set_title(r"Smallest eigenvalue with a coarse step")
axes[1].legend(fontsize=8, loc="lower left")
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. The log-conformation decomposition and the limit of equal eigenvalues

The equation for $\boldsymbol{\Psi}$ cannot be obtained from $\dot{\mathbf{C}} = \mathbf{L}\mathbf{C} + \mathbf{C}\mathbf{L}^\top + \mathbf{f} _ {\mathrm{rel}}(\mathbf{C})$ by writing $\dot{\boldsymbol{\Psi}} = \mathbf{C}^{-1}\dot{\mathbf{C}}$, because matrices do not commute ($\mathbf{L}\mathbf{C} \neq \mathbf{C}\mathbf{L}$). Fattal and Kupferman (2004) showed that for any positive definite tensor $\mathbf{C} = \mathbf{R}\boldsymbol{\Lambda}\mathbf{R}^\top$ and any velocity gradient $\mathbf{L}$ there is a unique decomposition

$$
\mathbf{L} = \boldsymbol{\Omega} + \mathbf{B} + \mathbf{N}\mathbf{C}^{-1}, \qquad \boldsymbol{\Omega}^\top = -\boldsymbol{\Omega}, \qquad \mathbf{N}^\top = -\mathbf{N}, \qquad \mathbf{B}^\top = \mathbf{B}, \quad [\mathbf{B}, \mathbf{C}] = \mathbf{0}.
$$

When this is substituted into $\mathbf{L}\mathbf{C} + \mathbf{C}\mathbf{L}^\top$, the terms with $\mathbf{N}$ cancel, $\mathbf{N}\mathbf{C}^{-1}\mathbf{C} + \mathbf{C}(-\mathbf{C}^{-1}\mathbf{N}) = \mathbf{0}$. What remains is a rotation of the principal axes, $[\boldsymbol{\Omega}, \mathbf{C}]$, and a stretch along them, $2\mathbf{B}\mathbf{C}$, in which $\mathbf{B}$ commutes with $\mathbf{C}$. In the principal axes, with $\tilde{\mathbf{M}} = \mathbf{R}^\top\mathbf{L}\mathbf{R}$,

$$
\tilde{B}_{ii} = \tilde{M}_{ii}, \qquad \tilde{\Omega}_{ij} = \frac{\lambda_j\tilde{M}_{ij} + \lambda_i\tilde{M}_{ji}}{\lambda_j - \lambda_i} \quad (i \neq j), \qquad \frac{D\boldsymbol{\Psi}}{Dt} = [\boldsymbol{\Omega}, \boldsymbol{\Psi}] + 2\mathbf{B} + \mathbf{R}\boldsymbol{\Lambda}^{-1}\mathbf{R}^\top\mathbf{f}_{\mathrm{rel}}(\mathbf{C}).
$$

At equilibrium, $\mathbf{C} = \mathbf{I}$, the eigenvalues are equal, $\lambda_j = \lambda_i$, and the rotation term contains a division by zero. The commutator in which it appears nevertheless has a finite limit:

$$
[\tilde{\boldsymbol{\Omega}}, \log\boldsymbol{\Lambda}]_{ij} = \tilde{\Omega}_{ij}(\ln\lambda_j - \ln\lambda_i) = (\lambda_j\tilde{M}_{ij} + \lambda_i\tilde{M}_{ji})\frac{\ln\lambda_j - \ln\lambda_i}{\lambda_j - \lambda_i} \xrightarrow{\lambda_j \to \lambda_i} \lambda_i(\tilde{M}_{ij} + \tilde{M}_{ji})\frac{1}{\lambda_i} = \tilde{M}_{ij} + \tilde{M}_{ji}.
$$

Together with the diagonal part, $2\tilde{B} _ {ii} = 2\tilde{M} _ {ii}$, this gives $[\boldsymbol{\Omega}, \boldsymbol{\Psi}] + 2\mathbf{B} \to \mathbf{L} + \mathbf{L}^\top = 2\mathbf{D}$ in the limit, without a singularity.''',
        "demo2_code": r'''heading("Demonstration 2: the logarithm and its inverse, and the limit of equal eigenvalues")

L_gen = np.array([[0.3, 2.4, -0.5], [-0.7, -0.1, 0.8], [0.2, -0.4, -0.2]])
Q_rot, _ = np.linalg.qr(np.array([[1.0, 2.0, -1.0], [0.5, -1.0, 2.0], [-1.5, 0.5, 1.0]]))

gaps = np.logspace(-13, 0, 27)
kin_diffs_from_2D = []
naive_omega_norms = []
safe_omega_norms = []

for eps in gaps:
    lam_vec = np.array([1.0 + eps, 1.0, 1.0 - 0.5 * min(eps, 0.9)])
    C_eps = (Q_rot * lam_vec[None, :]) @ Q_rot.T
    dec = tensors_kinematics.log_conformation_decompose(C_eps, L_gen)
    C_rec = tensors_kinematics.exp_conformation(dec["Psi"])
    assert np.linalg.norm(C_rec - C_eps) < 1e-12
    assert np.linalg.norm(dec["Omega"] + dec["Omega"].T) < 1e-8
    kin_diffs_from_2D.append(float(np.linalg.norm(dec["dPsi_dt_kinematic"] - (L_gen + L_gen.T), ord="fro")))
    safe_omega_norms.append(float(np.linalg.norm(dec["Omega"], ord="fro")))
    # Naive unguarded formula for Omega_12 blows up as 1 / eps:
    M_t = Q_rot.T @ L_gen @ Q_rot
    naive_omega_norms.append(abs((lam_vec[1] * M_t[0, 1] + lam_vec[0] * M_t[1, 0]) / (lam_vec[1] - lam_vec[0])))

dec_exact_I = tensors_kinematics.log_conformation_decompose(np.eye(3), L_gen)
err_exact_I = float(np.linalg.norm(dec_exact_I["dPsi_dt_kinematic"] - (L_gen + L_gen.T), ord="fro"))
print(f"Exact C = I kinematic rate error ||dPsi/dt - (L + L^T)||_F: {err_exact_I:.3e}")
print(f"At gap 1e-13: dPsi_kin diff from 2D = {kin_diffs_from_2D[0]:.3e}, and |Omega_12| = {naive_omega_norms[0]:.3e}")
assert err_exact_I < 1e-14
assert kin_diffs_from_2D[0] < 1e-9
assert naive_omega_norms[0] > 1e11

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].loglog(gaps, naive_omega_norms, "--", color="#b82531", lw=2.0, label=r"Without the limit, $|\tilde{\Omega}_{12}| \propto (\lambda_2 - \lambda_1)^{-1}$")
axes[0].loglog(gaps, safe_omega_norms, "-o", color="#4d66b3", ms=4, lw=1.9, label=r"Package, $\|\Omega\|_F$")
axes[0].set_xlabel(r"Eigenvalue separation $\epsilon = \lambda_1 - \lambda_2$")
axes[0].set_ylabel("Rotation operator magnitude [1/s]")
axes[0].set_title(r"Rotation rate near equal eigenvalues")
axes[0].legend(fontsize=8)

axes[1].loglog(gaps, np.maximum(kin_diffs_from_2D, 1e-16), "-s", color="#4d99bf", ms=4, lw=2.0, label=r"$\|\dot{\Psi}_{\mathrm{kin}}(\epsilon) - 2\mathbf{D}\|_F$")
axes[1].set_xlabel(r"Eigenvalue separation $\epsilon = \lambda_1 - \lambda_2$")
axes[1].set_ylabel(r"Distance to isotropic limit $2\mathbf{D}$ [1/s]")
axes[1].set_title(r"Distance of $\dot{\mathbf{\Psi}}$ from its isotropic limit")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. Stability in the plane $(\mathrm{Wi}, \Delta t/\lambda)$ and second-order convergence

Two numerical experiments compare `log_psi` with `direct_euler`:
1. Stability. The Weissenberg number is varied between 0.5 and 9.5 and the time step $\Delta t / \lambda$ between 0.10 and 1.50, ten values of each, in a flow that combines extension with a reversal. For each pair the experiment records whether $\det\mathbf{C}(t)$ stays positive during the whole run.
2. Order of convergence. The error of `log_psi`, which uses a midpoint scheme, is measured in start-up of shear of the Oldroyd-B model at $\mathrm{Wi} = 3$ against the exact solution $\tau _ {xy}(t) = \eta_p\dot{\gamma}(1 - e^{-t/\lambda})$, $N_1(t) = 2\eta_p\lambda\dot{\gamma}^2[1 - (1 + t/\lambda)e^{-t/\lambda}]$, for decreasing $\Delta t$. The expected order is 2.''',
        "demo3_code": r'''heading("Demonstration 3: stability map and order of convergence")

wi_map = np.linspace(0.5, 9.5, 10)
dt_map = np.linspace(0.10, 1.50, 10)
ok_euler = np.zeros((dt_map.size, wi_map.size), dtype=float)
ok_log = np.zeros((dt_map.size, wi_map.size), dtype=float)

for i_d, dtr in enumerate(dt_map):
    n_pts = max(4, int(round(4.0 / dtr)) + 1)
    t_m = np.linspace(0.0, 4.0, n_pts)
    for j_w, wv in enumerate(wi_map):
        L_base = np.diag([0.6 * wv, -0.3 * wv, -0.3 * wv])
        L_fn_m = lambda tv, Lb=L_base: Lb if tv < 1.5 else -1.5 * Lb
        re_m = tensors_kinematics.integrate_homogeneous_constitutive(L_fn_m, t_m, lam=1.0, eta_p=1.0, formulation="direct_euler")
        rl_m = tensors_kinematics.integrate_homogeneous_constitutive(L_fn_m, t_m, lam=1.0, eta_p=1.0, formulation="log_psi")
        ok_euler[i_d, j_w] = 0.0 if (re_m["blew_up"] or re_m["min_det_C"] <= 0.0) else 1.0
        ok_log[i_d, j_w] = 0.0 if (rl_m["blew_up"] or rl_m["min_det_C"] <= 0.0) else 1.0

# RK2 convergence study on Oldroyd-B simple shear startup (Wi = 3.0):
gdot_conv = 3.0
L_sh_conv = np.array([[0.0, gdot_conv, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
dt_conv = np.array([0.10, 0.05, 0.025, 0.0125])
err_n1_rk2 = []
for dtc in dt_conv:
    tc = np.linspace(0.0, 2.0, int(round(2.0 / dtc)) + 1)
    sc = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t: L_sh_conv, tc, lam=1.0, eta_p=1.0, formulation="log_psi")
    n1_num = sc["tau_p_hist"][:, 0, 0] - sc["tau_p_hist"][:, 1, 1]
    n1_ex = 2.0 * (gdot_conv**2) * (1.0 - (1.0 + tc) * np.exp(-tc))
    err_n1_rk2.append(float(np.max(np.abs(n1_num - n1_ex))))

slope_rk2 = float(np.polyfit(np.log(dt_conv), np.log(err_n1_rk2), 1)[0])
print(f"Stability survival fraction across 100 (Wi, dt) cells -> direct_euler: {np.mean(ok_euler)*100:.1f}%, log_psi: {np.mean(ok_log)*100:.1f}%")
print(f"Measured log_psi global convergence order on N1(t): p = {slope_rk2:.3f} (theoretical RK2 = 2.00)")
assert np.mean(ok_log) == 1.0
assert np.mean(ok_euler) < 0.70
assert 1.90 < slope_rk2 < 2.15

from matplotlib.colors import ListedColormap
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
cmap_bin = ListedColormap(["#b82531", "#4d66b3"])
im = axes[0].imshow(ok_euler, origin="lower", aspect="auto", extent=[wi_map[0], wi_map[-1], dt_map[0], dt_map[-1]], cmap=cmap_bin, vmin=0.0, vmax=1.0)
plt.colorbar(im, ax=axes[0], ticks=[0, 1], label="1: positive definite, 0: not")
axes[0].set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
axes[0].set_ylabel(r"Step size $\Delta t / \lambda$")
axes[0].set_title(r"Where the direct Euler update keeps $\mathbf{C}$ positive definite")

axes[1].loglog(dt_conv, err_n1_rk2, "-o", color="#4d66b3", lw=2.0, ms=5.5, label=rf"Log-conformation, RK2 error (slope = {slope_rk2:.2f})")
axes[1].loglog(dt_conv, err_n1_rk2[0] * (dt_conv / dt_conv[0]) ** 2, "k--", lw=1.6, label=r"Reference $\mathcal{O}(\Delta t^2)$")
axes[1].set_xlabel(r"Time step $\Delta t / \lambda$")
axes[1].set_ylabel(r"Max error $\|N_1^{\mathrm{num}} - N_1^{\mathrm{exact}}\|_\infty$")
axes[1].set_title(r"Error of the log-conformation RK2 scheme")
axes[1].legend(fontsize=8.5)
log_ticks(axes[1], "x", [0.0125, 0.025, 0.05, 0.1])
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. A mixed flow at high Weissenberg number

In contraction dies and in microfluidic cross-slots at high Weissenberg number a fluid element is sheared and extended at the same time. Flow birefringence measures two quantities in the $xy$ plane of such a flow:
1. the principal stress difference $\Delta\tau = \sqrt{(\tau _ {xx} - \tau _ {yy})^2 + 4\tau _ {xy}^2}$, which is proportional to the optical retardation by the stress-optical rule, and
2. the extinction angle $\chi = \frac{1}{2}\arctan\!\left(\frac{2\tau _ {xy}}{\tau _ {xx} - \tau _ {yy}}\right)$, the angle between the principal axis of the stress and the streamline.

The demonstration integrates the FENE-P model with $b = 60$ through a pulse of shear and extension that reaches $\mathrm{Wi} = 24$, with the method `log_psi`, and checks that the trace stays below $b$ and the determinant positive.''',
        "demo4_code": r'''heading("Demonstration 4: a pulse of mixed flow at Wi = 24")

t_pulse = np.linspace(0.0, 4.0, 801)

def L_contraction_pulse(tv: float, wi_peak: float = 24.0) -> np.ndarray:
    bell = math.exp(-((tv - 1.5) / 0.55) ** 2)
    g_sh = wi_peak * (0.25 + 0.75 * bell)
    eps_p = 0.35 * wi_peak * bell
    return np.array([[eps_p, g_sh, 0.0], [0.0, -eps_p, 0.0], [0.0, 0.0, 0.0]], dtype=float)

sol_hi = tensors_kinematics.integrate_homogeneous_constitutive(
    L_contraction_pulse, t_pulse, lam=1.0, eta_p=1.0, model="fenep", b_fenep=60.0, formulation="log_psi"
)
C_hi = sol_hi["C_hist"]
tau_hi = sol_hi["tau_p_hist"]
tr_C_hi = np.trace(C_hi, axis1=1, axis2=2)
det_C_hi = np.linalg.det(C_hi)
delta_tau = np.sqrt((tau_hi[:, 0, 0] - tau_hi[:, 1, 1]) ** 2 + 4.0 * (tau_hi[:, 0, 1] ** 2))
chi_deg = 0.5 * np.degrees(np.arctan2(2.0 * tau_hi[:, 0, 1], np.maximum(tau_hi[:, 0, 0] - tau_hi[:, 1, 1], 1e-12)))

print(f"Wi=24 FENE-P pulse -> peak tr(C) = {np.max(tr_C_hi):.2f} (< b = 60.0), min det(C) = {np.min(det_C_hi):.3e} > 0")
print(f"Peak birefringence anisotropy Delta_tau = {np.max(delta_tau):.1f}, min alignment angle chi = {np.min(chi_deg):.2f} deg")
assert not sol_hi["blew_up"]
assert float(np.min(det_C_hi)) > 0.0
assert float(np.max(tr_C_hi)) < 60.0
assert float(np.min(chi_deg)) < 12.0  # Strong chain alignment toward x-axis during pulse

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(t_pulse, tr_C_hi, color="#4d66b3", lw=2.1, label=r"Stretch trace $\mathrm{tr}\,\mathbf{C}(t)$")
axes[0].axhline(60.0, color="#b82531", ls="--", label="Limit $b = 60$")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda$")
axes[0].set_ylabel(r"Conformation trace $\mathrm{tr}\,\mathbf{C}$")
axes[0].set_title(r"Trace of $\mathbf{C}$")
axes[0].legend(fontsize=8)

ax2_twin = axes[1].twinx()
ax2_twin.spines["right"].set_visible(True)
l1 = axes[1].plot(t_pulse, delta_tau, color="#4d99bf", lw=2.1, label=r"Principal stress $\Delta\tau$")
l2 = ax2_twin.plot(t_pulse[8:], chi_deg[8:], "--", color="#802e80", lw=2.0, label=r"Extinction angle $\chi$ [degrees]")
axes[1].set_xlabel(r"Dimensionless time $t / \lambda$")
axes[1].set_ylabel(r"Stress anisotropy $\Delta\tau$", color="#4d99bf")
ax2_twin.set_ylabel(r"Extinction angle $\chi$ [degrees]", color="#802e80")
axes[1].set_title(r"Stress difference and extinction angle")
lines_all = l1 + l2
axes[1].legend(lines_all, [ln.get_label() for ln in lines_all], fontsize=8, loc="upper right")
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The cell below prints the source of `tensors_kinematics.log_conformation_decompose` and `tensors_kinematics.exp_conformation`. The function `log_conformation_decompose` computes `comm_tilde[i, j] = om_ij * (log_lam[j] - log_lam[i])` when the relative difference of two eigenvalues exceeds $10^{-7}$, and uses the limit `m_ij + m_ji` when the eigenvalues are closer.

### Check against the package

The evolution of $\boldsymbol{\Psi}$ does not need the tensor $\mathbf{N}$, because its contributions cancel, $\mathbf{N}\mathbf{C}^{-1}\mathbf{C} + \mathbf{C}(\mathbf{N}\mathbf{C}^{-1})^\top = \mathbf{0}$. The check below constructs it nevertheless, $\tilde{N} _ {ij} = \frac{\tilde{M} _ {ij} + \tilde{M} _ {ji}}{\lambda_j^{-1} - \lambda_i^{-1}}$, in NumPy, and verifies that $\mathbf{L} = \boldsymbol{\Omega} + \mathbf{B} + \mathbf{N}\mathbf{C}^{-1}$ holds to $10^{-13}$ and that $[\boldsymbol{\Omega}, \mathbf{C}] + 2\mathbf{B}\mathbf{C} = \mathbf{L}\mathbf{C} + \mathbf{C}\mathbf{L}^\top$.''',
        "inside_code": r'''heading("Inside the algorithm: the decomposition of the velocity gradient")
print(show_source(tensors_kinematics.log_conformation_decompose))
print(show_source(tensors_kinematics.exp_conformation))

C_fk = np.array([[4.2, 1.3, -0.6], [1.3, 1.5, 0.4], [-0.6, 0.4, 0.8]], dtype=float)
L_fk = np.array([[0.4, 3.1, -0.7], [-0.9, -0.2, 0.6], [0.3, -0.5, -0.2]], dtype=float)

dec_fk = tensors_kinematics.log_conformation_decompose(C_fk, L_fk)
R_fk = dec_fk["eigenvectors"]
ev_fk = dec_fk["eigenvalues"]
M_tilde = R_fk.T @ L_fk @ R_fk

N_tilde = np.zeros((3, 3), dtype=float)
for i in range(3):
    for j in range(i + 1, 3):
        nij = (M_tilde[i, j] + M_tilde[j, i]) / ((1.0 / ev_fk[j]) - (1.0 / ev_fk[i]))
        N_tilde[i, j] = nij
        N_tilde[j, i] = -nij

N_fk = R_fk @ N_tilde @ R_fk.T
Omega_fk = dec_fk["Omega"]
B_fk = dec_fk["B_stretch"]
L_reconstructed = Omega_fk + B_fk + N_fk @ np.linalg.inv(C_fk)

dC_uc = L_fk @ C_fk + C_fk @ L_fk.T
dC_fk = (Omega_fk @ C_fk - C_fk @ Omega_fk) + 2.0 * (B_fk @ C_fk)

err_L_decomp = float(np.linalg.norm(L_reconstructed - L_fk, ord="fro"))
err_dC_id = float(np.linalg.norm(dC_fk - dC_uc, ord="fro"))
err_B_comm = float(np.linalg.norm(B_fk @ C_fk - C_fk @ B_fk, ord="fro"))

print(f"Exact decomposition residual ||(Omega + B + N C^-1) - L||_F : {err_L_decomp:.3e}")
print(f"Upper-convected identity ||([Omega, C] + 2BC) - (LC+CL^T)||_F: {err_dC_id:.3e}")
print(f"Commutativity check ||[B, C]||_F                             : {err_B_comm:.3e}")
assert err_L_decomp < 1e-13 and err_dC_id < 1e-13 and err_B_comm < 1e-13
assert np.linalg.norm(N_fk + N_fk.T) < 1e-13''',
        "check_code": r'''heading("Self-check for the exercises")
atlas_02 = [entry for entry in constants_benchmarks.RHEO_ATLAS_DB if entry["lecture"] == "02"]
assert len(atlas_02) == 1
assert err_L_decomp < 1e-13 and err_exact_I < 1e-14
assert np.mean(ok_log) == 1.0 and 1.90 < slope_rk2 < 2.15
print("All checks passed.")''',
        "ex1_problem": r'''Check numerically that the time derivative of $\exp\boldsymbol{\Psi}(t)$, approximated by the central difference $\frac{\exp(\boldsymbol{\Psi} + \epsilon\dot{\boldsymbol{\Psi}}) - \exp(\boldsymbol{\Psi} - \epsilon\dot{\boldsymbol{\Psi}})}{2\epsilon}$ with $\dot{\boldsymbol{\Psi}} = \dot{\boldsymbol{\Psi}} _ {\mathrm{kin}} + \mathbf{C}^{-1}\mathbf{f} _ {\mathrm{rel}}(\mathbf{C})$ from the log-conformation equation, equals the right-hand side $\mathbf{L}\mathbf{C} + \mathbf{C}\mathbf{L}^\top + \mathbf{f} _ {\mathrm{rel}}(\mathbf{C})$ of the conformation equation, for the Oldroyd-B, FENE-P and Giesekus models.''',
        "ex1_code": r'''heading("Exercise 1: the log-conformation equation against the conformation equation")

C_ex1 = np.array([[3.5, -1.1, 0.4], [-1.1, 1.4, -0.3], [0.4, -0.3, 0.9]], dtype=float)
L_ex1 = np.array([[0.5, 2.2, -0.4], [-0.6, -0.3, 0.5], [0.2, -0.3, -0.2]], dtype=float)
dec_ex1 = tensors_kinematics.log_conformation_decompose(C_ex1, L_ex1)
Psi_0 = dec_ex1["Psi"]
C_inv_ex1 = np.linalg.inv(C_ex1)

lam_m, alpha_m, b_m = 0.8, 0.25, 40.0
cm1 = C_ex1 - np.eye(3)
fp_fac = (b_m - 3.0) / (b_m - float(np.trace(C_ex1)))

relax_laws = {
    "Oldroyd-B": -cm1 / lam_m,
    "FENE-P": -(fp_fac * C_ex1 - np.eye(3)) / lam_m,
    "Giesekus": -(cm1 + alpha_m * (cm1 @ cm1)) / lam_m,
}

eps_t = 1e-6
errs_frechet = {}
for name, f_rel in relax_laws.items():
    # Commutativity check [C, f_rel(C)] == 0:
    comm_err = float(np.linalg.norm(C_ex1 @ f_rel - f_rel @ C_ex1, ord="fro"))
    assert comm_err < 1e-13
    dPsi_tot = dec_ex1["dPsi_dt_kinematic"] + 0.5 * (C_inv_ex1 @ f_rel + (C_inv_ex1 @ f_rel).T)
    dC_frechet = (
        tensors_kinematics.exp_conformation(Psi_0 + eps_t * dPsi_tot)
        - tensors_kinematics.exp_conformation(Psi_0 - eps_t * dPsi_tot)
    ) / (2.0 * eps_t)
    dC_exact = L_ex1 @ C_ex1 + C_ex1 @ L_ex1.T + f_rel
    errs_frechet[name] = float(np.linalg.norm(dC_frechet - dC_exact, ord="fro"))
    print(f"{name:12s} | ||[C, f_rel]||_F = {comm_err:.2e} | ||d/dt exp(Psi) - dC/dt||_F = {errs_frechet[name]:.3e}")
    assert errs_frechet[name] < 1e-8

fig, ax = plt.subplots(figsize=(6.8, 3.5))
ax.bar(list(errs_frechet.keys()), list(errs_frechet.values()), color=["#4d66b3", "#4d99bf", "#b82531"], width=0.45)
ax.set_yscale("log")
ax.set_ylabel(r"Fréchet equivalence residual $\|\frac{d}{dt}e^{\Psi} - \dot{\mathbf{C}}\|_F$")
ax.set_title(r"Difference between $\frac{d}{dt}e^{\mathbf{\Psi}}$ and $\dot{\mathbf{C}}$")
log_ticks(ax, "y", [3e-10, 1e-09, 2e-09])
plt.show()''',
        "ex1_explain": r'''**Explanation.** The derivative of $\exp\boldsymbol{\Psi}$ equals $\mathbf{C}\dot{\boldsymbol{\Psi}}$ only when $\dot{\boldsymbol{\Psi}}$ commutes with $\boldsymbol{\Psi}$. The log-conformation equation splits $\dot{\boldsymbol{\Psi}}$ into a rotation of the principal axes, $[\boldsymbol{\Omega}, \boldsymbol{\Psi}]$, whose effect on $\mathbf{C}$ is $[\boldsymbol{\Omega}, \mathbf{C}]$, and the terms $2\mathbf{B} + \mathbf{C}^{-1}\mathbf{f} _ {\mathrm{rel}}(\mathbf{C})$, which commute with $\boldsymbol{\Psi}$ because $\mathbf{f} _ {\mathrm{rel}}$ is an isotropic function of $\mathbf{C}$ (the commutator $[\mathbf{C}, \mathbf{f} _ {\mathrm{rel}}]$ is zero to $10^{-15}$ in the output). The two right-hand sides agree to between $3\times10^{-10}$ and $2\times10^{-9}$ for the three models; differences of this size are expected from the central difference itself.''',
        "ex2_problem": r'''Compare the methods `direct_euler` and `log_psi` in a uniaxial extension that reverses: `lam = 0.22`, $\mathbf{L} = \operatorname{diag}(2.5, -1.25, -1.25)$ for $t < 1$ and $-1.8$ times this tensor for $t \ge 1$, on the grid `np.linspace(0.0, 3.0, 7)`, which has a step of 0.50. Record the smallest and the largest eigenvalue and the determinant of $\mathbf{C}$ at each step, and then reduce the step to find where `direct_euler` becomes stable.''',
        "ex2_code": r'''heading("Exercise 2: loss of positive definiteness after a reversal of the flow")

L_b2 = np.diag([2.5, -1.25, -1.25])
L_step2 = lambda tv: L_b2 if tv < 1.0 else -1.8 * L_b2
t_c2 = np.linspace(0.0, 3.0, 7)

eul_c2 = tensors_kinematics.integrate_homogeneous_constitutive(L_step2, t_c2, lam=0.22, eta_p=1.0, formulation="direct_euler")
log_c2 = tensors_kinematics.integrate_homogeneous_constitutive(L_step2, t_c2, lam=0.22, eta_p=1.0, formulation="log_psi")
ref_fine = tensors_kinematics.integrate_homogeneous_constitutive(L_step2, np.linspace(0.0, 3.0, 601), lam=0.22, eta_p=1.0, formulation="log_psi")

min_eig_eul = [float(np.min(np.linalg.eigvalsh(Cm))) for Cm in eul_c2["C_hist"]]
min_eig_log = [float(np.min(np.linalg.eigvalsh(Cm))) for Cm in log_c2["C_hist"]]
min_eig_ref = [float(np.min(np.linalg.eigvalsh(Cm))) for Cm in ref_fine["C_hist"]]

dt_scan = np.linspace(0.02, 0.50, 25)
min_det_vs_dt_eul = []
min_det_vs_dt_log = []
for dts in dt_scan:
    ts = np.linspace(0.0, 3.0, max(3, int(round(3.0 / dts)) + 1))
    re_s = tensors_kinematics.integrate_homogeneous_constitutive(L_step2, ts, lam=0.22, eta_p=1.0, formulation="direct_euler")
    rl_s = tensors_kinematics.integrate_homogeneous_constitutive(L_step2, ts, lam=0.22, eta_p=1.0, formulation="log_psi")
    min_det_vs_dt_eul.append(re_s["min_det_C"])
    min_det_vs_dt_log.append(rl_s["min_det_C"])

print(f"Coarse dt=0.50 -> direct_euler min_eig = {min(min_eig_eul):.3f} (diverged: {eul_c2['blew_up']})")
print(f"Coarse dt=0.50 -> log_psi      min_eig = {min(min_eig_log):.4f} (diverged: {log_c2['blew_up']})")
assert min(min_eig_eul) <= 0.0 and eul_c2["blew_up"]
assert min(min_eig_log) > 0.0 and not log_c2["blew_up"]
assert all(d > 0.0 for d in min_det_vs_dt_log)

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(np.linspace(0.0, 3.0, 601), min_eig_ref, "k-", lw=1.8, label=r"Fine reference $\lambda_{\min}(t)$")
axes[0].plot(t_c2, min_eig_log, "-o", color="#4d99bf", lw=2.0, label=r"Log-conformation ($\Delta t=0.5$)")
axes[0].plot(t_c2, min_eig_eul, "--s", color="#b82531", lw=2.0, label=r"Direct Euler update ($\Delta t=0.5$)")
axes[0].axhline(0.0, color="k", ls=":")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel(r"Minimum conformation eigenvalue $\lambda_{\min}$")
axes[0].set_title(r"Smallest eigenvalue during the reversal")
axes[0].legend(fontsize=8)

axes[1].plot(dt_scan / 0.22, np.clip(min_det_vs_dt_eul, -2.0, 2.0), "--s", color="#b82531", ms=4.5, lw=1.9, label="Direct Euler update")
axes[1].plot(dt_scan / 0.22, min_det_vs_dt_log, "-o", color="#4d99bf", ms=4.5, lw=1.9, label="Log-conformation")
axes[1].axhline(0.0, color="k", ls=":")
axes[1].set_xlabel(r"Dimensionless step $\Delta t / \lambda$")
axes[1].set_ylabel(r"Minimum determinant $\min_t \det\mathbf{C}$")
axes[1].set_title(r"Smallest determinant against the time step")
axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The explicit update of a diagonal component is $C _ {ii}^{n+1} = C _ {ii}^n[1 + (2L _ {ii} - 1/\lambda)\Delta t] + \Delta t/\lambda$. After the reversal $L _ {xx} = -4.5$, and with $\Delta t = 0.50$ the factor in brackets is $1 + (-9 - 4.55)\times 0.5 = -5.8$. The large value of $C _ {xx}$ built up during the stretch therefore becomes negative in one step, and the smallest eigenvalue reaches $-35.6$. In the logarithmic variable the same compression lowers $\Psi _ {xx}$, and $e^{\Psi _ {xx}}$ stays positive: the smallest eigenvalue is 0.34. When the step is reduced, the direct update stays positive definite up to $\Delta t/\lambda = 0.27$ ($\Delta t = 0.06$); at $\Delta t/\lambda = 0.36$ the determinant is already negative (Figure S2.2b).''',
        "ex3_problem": r'''Write a second-order Runge–Kutta solver of the log-conformation equation in NumPy for the FENE-P model ($\lambda = 0.75\ \mathrm{s}$, $\eta_p = 1.5\ \mathrm{Pa\cdot s}$, $b = 45$) in a three-dimensional flow with $L _ {xy}(t) = 6\sin(\pi t/2)$, $L _ {xx} = -0.8$, $L _ {yy} = 0.3$, $L _ {zz} = 0.5$, $L _ {xz} = 0.25$, $L _ {yz} = -0.15$ (all other entries zero) for $0 \le t \le 2.0\ \mathrm{s}$, and compare the conformation tensors with those of `tensors_kinematics.integrate_homogeneous_constitutive`.''',
        "ex3_code": r'''heading("Exercise 3: a log-conformation solver for the FENE-P model in three dimensions")

lam_3, eta_p_3, b_3 = 0.75, 1.5, 45.0
G0_3 = eta_p_3 / lam_3
t_3 = np.linspace(0.0, 2.0, 101)

def L_3d_mixed(tv: float) -> np.ndarray:
    g_t = 6.0 * math.sin(0.5 * math.pi * tv)
    return np.array([[-0.8, g_t, 0.25], [0.0, 0.3, -0.15], [0.0, 0.0, 0.5]], dtype=float)

def exp_sym_scratch(Psi_m: np.ndarray) -> np.ndarray:
    P_s = 0.5 * (Psi_m + Psi_m.T)
    ev, R = np.linalg.eigh(P_s)
    C_o = (R * np.exp(np.clip(ev, -80.0, 80.0))[None, :]) @ R.T
    return 0.5 * (C_o + C_o.T)

def rhs_psi_fenep_scratch(Psi_m: np.ndarray, tv: float) -> np.ndarray:
    C_m = exp_sym_scratch(Psi_m)
    L_m = L_3d_mixed(tv)
    ev, R = np.linalg.eigh(C_m)
    log_ev = np.log(ev)
    M_t = R.T @ L_m @ R
    B_t = np.diag(np.diag(M_t))
    comm_t = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(i + 1, 3):
            gap = abs(ev[j] - ev[i]) / (0.5 * (ev[i] + ev[j]))
            if gap > 1e-7:
                om_ij = (ev[j] * M_t[i, j] + ev[i] * M_t[j, i]) / (ev[j] - ev[i])
                c_ij = om_ij * (log_ev[j] - log_ev[i])
            else:
                c_ij = M_t[i, j] + M_t[j, i]
            comm_t[i, j] = c_ij
            comm_t[j, i] = c_ij
    dPsi_kin = R @ (comm_t + 2.0 * B_t) @ R.T
    fp = (b_3 - 3.0) / max(1e-12, b_3 - float(np.trace(C_m)))
    rel_C = -(fp * C_m - np.eye(3)) / lam_3
    rel_psi = R @ ((1.0 / ev)[:, None] * (R.T @ rel_C @ R)) @ R.T
    out = 0.5 * (dPsi_kin + dPsi_kin.T) + 0.5 * (rel_psi + rel_psi.T)
    return 0.5 * (out + out.T)

Psi_cur = np.zeros((3, 3), dtype=float)
C_scratch = np.zeros((t_3.size, 3, 3), dtype=float)
C_scratch[0] = np.eye(3)
for k in range(t_3.size - 1):
    dtk = float(t_3[k + 1] - t_3[k])
    tk = float(t_3[k])
    k1 = rhs_psi_fenep_scratch(Psi_cur, tk)
    k2 = rhs_psi_fenep_scratch(Psi_cur + 0.5 * dtk * k1, tk + 0.5 * dtk)
    Psi_cur = Psi_cur + dtk * k2
    C_scratch[k + 1] = exp_sym_scratch(Psi_cur)

pkg_3 = tensors_kinematics.integrate_homogeneous_constitutive(
    L_3d_mixed, t_3, lam=lam_3, eta_p=eta_p_3, model="fenep", b_fenep=b_3, formulation="log_psi"
)

max_diff_C = float(np.max(np.abs(C_scratch - pkg_3["C_hist"])))
min_det_3 = float(np.min(np.linalg.det(C_scratch)))
print(f"Max |C_scratch - C_package| across all 101 3x3 tensors: {max_diff_C:.3e}")
print(f"Minimum det(C) during 3-D mixed flow                      : {min_det_3:.4f} > 0")
assert max_diff_C < 1e-11
assert min_det_3 > 0.5

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(t_3, pkg_3["C_hist"][:, 0, 1], "k-", lw=2.2, label="Package solver, $C_{xy}$")
axes[0].plot(t_3[::4], C_scratch[::4, 0, 1], "o", color="#4d66b3", ms=4.5, label="This solver, $C_{xy}$")
axes[0].plot(t_3, C_scratch[:, 2, 2], "--", color="#4d99bf", lw=2.0, label="This solver, $C_{zz}$")
axes[0].set_xlabel("Time $t$ [s]")
axes[0].set_ylabel("Conformation components")
axes[0].set_title(r"Components of $\mathbf{C}$")
axes[0].legend(fontsize=8)

evals_hist = np.linalg.eigvalsh(C_scratch)
for m_i, col in enumerate(["#b82531", "#e48066", "#4d66b3"]):
    axes[1].semilogy(t_3, evals_hist[:, m_i], lw=2.0, color=col, label=rf"Eigenvalue $\lambda_{m_i+1}(t)$")
axes[1].set_xlabel("Time $t$ [s]")
axes[1].set_ylabel(r"Principal stretch eigenvalues $\lambda_i > 0$")
axes[1].set_title(r"Eigenvalues of $\mathbf{C}$")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** The solver needs one symmetric eigenvalue problem (`np.linalg.eigh`) for each stage, uses the limit of the off-diagonal formula when two eigenvalues are equal, and returns $\mathbf{C} = \exp\boldsymbol{\Psi}$ with positive eigenvalues for any velocity gradient. It reproduces the result of the package exactly (the difference over the 101 tensors is zero), and the smallest determinant during the flow is 1.0000, the value at the start. The same step is applied in every cell of the two-dimensional solver of Lectures 13, 14 and 17.''',
    },
    {
        "num": r'''03''',
        "slug": r'''03_fene_dumbbells_brownian_dynamics''',
        "title": r'''3. Stochastic differential equations and FENE dumbbells''',
        "hook": r'''A constitutive equation for the conformation tensor is an average over polymer molecules that are moved by the flow and by thermal collisions with the solvent. The average can also be computed directly, by simulating many model molecules. The simplest model is a dumbbell: two beads joined by a spring, whose connector vector $\mathbf{Q}$ obeys a stochastic differential equation.

For a spring of finite length (the FENE spring, whose force $\mathbf{F}(\mathbf{Q}) = \frac{H\mathbf{Q}}{1 - Q^2/Q_0^2}$ diverges at the length $Q_0$) the explicit Euler scheme fails: a random displacement can carry the connector beyond $Q_0$, where the force changes sign. The semi-implicit scheme of Öttinger evaluates the spring force at the new length. This leads to a cubic equation with exactly one root below $Q_0$, for any time step. The lecture derives the scheme and uses it to compute viscometric functions.''',
        "objectives": [
            r'''Write the dimensionless stochastic differential equation of a dumbbell with a Hookean, a FENE and a wormlike-chain spring.''',
            r'''Derive the cubic equation $R^3 - \lVert\mathbf{Y}\rVert R^2 - b(1 + \alpha)R + b\lVert\mathbf{Y}\rVert = 0$ of the semi-implicit scheme, show that it has one root in $[0, \sqrt{b})$, and solve it with `brownian_chains.solve_fene_cubic_radial`.''',
            r'''Compare the explicit scheme (`explicit_unsafe=True`) with the semi-implicit scheme (`explicit_unsafe=False`) in `brownian_chains.simulate_dumbbell_bd`.''',
            r'''Compute the viscosity and the first normal stress coefficient in shear, and the stretch in extension above $\mathrm{Wi} _ {\mathrm{ext}} = 1/2$.''',
        ],
        "sec1_md": r'''## 1. Stochastic differential equations of dumbbells, and spring laws

Lengths are scaled by $\sqrt{k_B T / H}$, the root-mean-square length of one component of the connector of a Hookean dumbbell at equilibrium, and times by the relaxation time $\lambda_H = \zeta / (4H)$. The connector vector $\mathbf{Q}(t)$ then obeys the stochastic differential equation

$$
d\mathbf{Q}(t) = \left[\mathbf{L}(t)\mathbf{Q}(t) - \frac{1}{2}\mathbf{F}(\mathbf{Q}(t))\right]dt + d\mathbf{W}(t), \qquad \langle dW_i(t)\,dW_j(t')\rangle = \delta_{ij}\delta(t - t')\,dt,
$$

in which $d\mathbf{W}$ is the increment of a Wiener process. For a spring of finite length, $b = H Q_0^2 / (k_B T)$ is the square of the dimensionless maximum length, so that $\lVert\mathbf{Q}\rVert < \sqrt{b}$. Three spring laws are used:

$$
\mathbf{F}_{\mathrm{Hook}}(\mathbf{Q}) = \mathbf{Q}, \qquad \mathbf{F}_{\mathrm{FENE}}(\mathbf{Q}) = \frac{\mathbf{Q}}{1 - Q^2 / b}, \qquad \mathbf{F}_{\mathrm{WLC}}(\mathbf{Q}) = \frac{\sqrt{b}}{6 Q}\left[\frac{1}{(1 - Q/\sqrt{b})^2} - 1 + \frac{4Q}{\sqrt{b}}\right]\mathbf{Q}.
$$

The Hookean spring has no maximum length. The FENE spring describes flexible polymers, and the wormlike-chain (WLC) spring describes semiflexible ones such as DNA; its force diverges more steeply at full extension.

The semi-implicit scheme of Öttinger (1996) is a trapezoidal predictor–corrector method. An explicit Euler–Maruyama predictor $\mathbf{Q} _ {\mathrm{pred}} = \mathbf{Q}^n + [\mathbf{L}^n\mathbf{Q}^n - \tfrac{1}{2}\mathbf{F}(\mathbf{Q}^n)]\Delta t + \Delta\mathbf{W}^n$ defines the known right-hand-side vector

$$
\mathbf{Y} = \mathbf{Q}^n + \frac{\Delta t}{2}\left(\mathbf{L}^n\mathbf{Q}^n + \mathbf{L}^{n+1}\mathbf{Q}_{\mathrm{pred}}\right) - \frac{\Delta t}{4}\mathbf{F}(\mathbf{Q}^n) + \Delta\mathbf{W}^n.
$$

In the corrector $\mathbf{Q}^{n+1} + \tfrac{\Delta t}{4}\mathbf{F}(\mathbf{Q}^{n+1}) = \mathbf{Y}$ the spring force is evaluated implicitly at the new time, which makes the new connector parallel to $\mathbf{Y}$, $\mathbf{Q}^{n+1} = R\,\mathbf{Y}/\lVert\mathbf{Y}\rVert$, and leaves one scalar equation for the new length $R = \lVert\mathbf{Q}^{n+1}\rVert$, with $\alpha = \Delta t / 4$:

$$
R\left(1 + \frac{\alpha}{1 - R^2 / b}\right) = \lVert\mathbf{Y}\rVert \iff P(R) \equiv R^3 - \lVert\mathbf{Y}\rVert R^2 - b(1 + \alpha)R + b\lVert\mathbf{Y}\rVert = 0.
$$

Because $P(0) = b\lVert\mathbf{Y}\rVert \geq 0$ and $P(\sqrt{b}) = -\alpha b^{3/2} < 0$, the cubic $P(R)$ has exactly one root in $[0, \sqrt{b})$, however large the predictor $\lVert\mathbf{Y}\rVert$ is.''',
        "demo1_code": r'''heading("Demonstration 1: spring laws and the root of the cubic equation")

b_demo = 49.0  # sqrt(b) = 7.0
r_grid = np.linspace(0.0, 6.85, 200)
x_rel = r_grid / math.sqrt(b_demo)
f_hook = r_grid
f_fene = r_grid / (1.0 - (r_grid**2) / b_demo)
f_wlc = brownian_chains._wlc_spring_factor(x_rel) * r_grid

Y_sweep = np.logspace(-2, 2.5, 60)
R_cubic = brownian_chains.solve_fene_cubic_radial(Y_sweep, b_ext=b_demo, coeff_alpha=0.25)
res_alg = R_cubic * (1.0 + 0.25 / (1.0 - (R_cubic**2) / b_demo)) - Y_sweep

print(f"Max algebraic residual across Y in [1e-2, 316]: {np.max(np.abs(res_alg)):.3e}")
print(f"At extreme RHS Y = {Y_sweep[-1]:.1f} -> R = {R_cubic[-1]:.8f} < sqrt(b) = {math.sqrt(b_demo):.1f}")
assert np.max(np.abs(res_alg)) < 1e-11
assert np.all((R_cubic >= 0.0) & (R_cubic < math.sqrt(b_demo)))
assert brownian_chains.solve_fene_cubic_radial(np.array([0.0]), b_ext=b_demo, coeff_alpha=0.25)[0] == 0.0

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].semilogy(x_rel[1:], f_hook[1:], "--", color="gray", lw=1.8, label="Hookean $Q$")
axes[0].semilogy(x_rel[1:], f_fene[1:], "-", color="#4d66b3", lw=2.1, label="FENE $(1 - Q^2/b)^{-1}$")
axes[0].semilogy(x_rel[1:], f_wlc[1:], "-", color="#b82531", lw=2.1, label=r"Wormlike chain $(1 - Q/\sqrt{b})^{-2}$")
axes[0].axvline(1.0, color="k", ls=":", label=r"Maximum length $Q / \sqrt{b} = 1$")
axes[0].set_xlabel(r"Fractional extension $Q / \sqrt{b}$")
axes[0].set_ylabel(r"Dimensionless spring force $|\mathbf{F}(Q)|$")
axes[0].set_title(r"Spring forces")
axes[0].legend(fontsize=8)

axes[1].semilogx(Y_sweep, R_cubic, "-o", color="#4d99bf", ms=3.5, lw=2.0, label=r"Cubic root $R(\|\mathbf{Y}\|)$")
axes[1].axhline(math.sqrt(b_demo), color="#b82531", ls="--", lw=1.8, label=rf"Maximum length $\sqrt{{b}} = {math.sqrt(b_demo):.1f}$")
axes[1].set_xlabel(r"Length of the predictor $\|\mathbf{Y}\|$")
axes[1].set_ylabel(r"New length $R \in [0, \sqrt{b})$")
axes[1].set_title(r"Root of the cubic equation")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. The explicit Euler scheme against the semi-implicit scheme

The explicit Euler–Maruyama scheme (`explicit_unsafe=True`) fails for FENE springs in two ways. Near $Q \approx \sqrt{b}$ the restoring displacement $-\frac{1}{2}\frac{\mathbf{Q}}{1 - Q^2/b}\Delta t$ is either
1. too small to compensate the displacement by the flow and by the noise, $\mathbf{L}\mathbf{Q}\Delta t + \Delta\mathbf{W}$, so that $\lVert\mathbf{Q}^{n+1}\rVert \geq \sqrt{b}$; there $1 - Q^2/b < 0$, and the spring force points outwards; or
2. too large, so that the connector is carried through the origin and beyond the maximum length on the other side.

The demonstration runs the same ensemble (`n_trajectories = 700`, `seed = 7`) with both schemes in shear at $\mathrm{Wi} = 8.0$ with the step $\Delta t = 0.10$ (`b_ext = 25`).''',
        "demo2_code": r'''heading("Demonstration 2: explicit and semi-implicit schemes at Wi = 8 and dt = 0.1")

L_wi8 = np.array([[0.0, 8.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
t_coarse_bd = np.linspace(0.0, 2.0, 21)  # dt = 0.10
t_fine_bd = np.linspace(0.0, 2.0, 81)    # dt = 0.025 reference

bd_safe_8 = brownian_chains.simulate_dumbbell_bd(
    lambda _t: L_wi8, t_coarse_bd, model="fene", b_ext=25.0, n_trajectories=700, explicit_unsafe=False, seed=7
)
bd_unsafe_8 = brownian_chains.simulate_dumbbell_bd(
    lambda _t: L_wi8, t_coarse_bd, model="fene", b_ext=25.0, n_trajectories=700, explicit_unsafe=True, seed=7
)
bd_ref_8 = brownian_chains.simulate_dumbbell_bd(
    lambda _t: L_wi8, t_fine_bd, model="fene", b_ext=25.0, n_trajectories=1000, explicit_unsafe=False, seed=17
)

print(f"Explicit Euler (dt=0.10): overstretched events = {bd_unsafe_8['overstretched_count']}, max <Q^2> = {np.max(bd_unsafe_8['mean_Q2']):.2f}")
print(f"Semi-implicit  (dt=0.10): overstretched events = {bd_safe_8['overstretched_count']}, max <Q^2> = {np.max(bd_safe_8['mean_Q2']):.2f} (< b=25)")
assert bd_safe_8["overstretched_count"] == 0
assert bd_unsafe_8["overstretched_count"] > 0
assert float(np.max(bd_safe_8["mean_Q2"])) < 25.0

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(t_fine_bd, bd_ref_8["mean_Q2"], "k-", lw=2.0, label=r"Fine reference ($\Delta t=0.025$)")
axes[0].plot(t_coarse_bd, bd_safe_8["mean_Q2"], "-o", color="#4d99bf", lw=2.0, ms=4.5, label=r"Semi-implicit ($\Delta t=0.10$, 0 violations)")
axes[0].plot(t_coarse_bd, np.clip(bd_unsafe_8["mean_Q2"], 0.0, 45.0), "--s", color="#b82531", lw=1.9, ms=4.5, label=r"Explicit Euler (overstretches $Q \geq \sqrt{b}$)")
axes[0].axhline(25.0, color="gray", ls=":", lw=1.5, label="Limit $b = 25$")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[0].set_ylabel(r"Mean-square extension $\langle Q^2 \rangle$")
axes[0].set_title(r"Mean-square extension ($\mathrm{Wi} = 8$, $\Delta t = 0.1$)")
axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

axes[1].plot(t_fine_bd, bd_ref_8["tau_xy"], "k-", lw=2.0, label=r"Fine reference $\tau_{xy}$")
axes[1].plot(t_coarse_bd, bd_safe_8["tau_xy"], "-o", color="#4d66b3", lw=2.0, ms=4.5, label=r"Semi-implicit $\tau_{xy}$")
axes[1].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[1].set_ylabel(r"Dimensionless shear stress $\tau_{xy} / (n_p k_B T)$")
axes[1].set_title(r"Shear stress")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. Viscosity and normal stress coefficient in shear

For Hookean dumbbells the viscosity $\eta_p = n_p k_B T \lambda_H$ and the first normal stress coefficient $\Psi_1 = 2 n_p k_B T \lambda_H^2$ do not depend on the shear rate. A finite length $b$ limits the stretch of a dumbbell along the axis of extension of the shear flow, at $45^\circ$, before the rotation of the flow turns it towards the flow direction. FENE dumbbells therefore thin in shear, with $\eta_p$ decreasing approximately as $\mathrm{Wi}^{-2/3}$ at high $\mathrm{Wi}$. The simulation gives this result directly, without a closure approximation.''',
        "demo3_code": r'''heading("Demonstration 3: viscosity and first normal stress coefficient against shear rate")

wi_list = np.array([0.4, 1.0, 2.0, 4.0, 7.0])
eta_fene_20, eta_fene_60, psi1_fene_20 = [], [], []

for wv in wi_list:
    Lw = np.array([[0.0, float(wv), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    t_w = np.linspace(0.0, 3.6, 55)
    b20 = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lw: L, t_w, model="fene", b_ext=20.0, n_trajectories=900, seed=31)
    b60 = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lw: L, t_w, model="fene", b_ext=60.0, n_trajectories=900, seed=31)
    # Average over the steady tail:
    eta_fene_20.append(float(np.mean(b20["tau_xy"][35:]) / wv))
    eta_fene_60.append(float(np.mean(b60["tau_xy"][35:]) / wv))
    psi1_fene_20.append(float(np.mean(b20["N1"][35:]) / (wv**2)))

print(f"FENE (b=20) viscosity drops from {eta_fene_20[0]:.3f} (Wi=0.4) to {eta_fene_20[-1]:.3f} (Wi=7.0)")
print(f"FENE (b=60) viscosity drops from {eta_fene_60[0]:.3f} (Wi=0.4) to {eta_fene_60[-1]:.3f} (Wi=7.0)")
assert eta_fene_20[-1] < 0.65 * eta_fene_20[0]
assert eta_fene_60[0] > eta_fene_20[0]  # Larger b approaches Hookean limit eta_p -> 1
assert psi1_fene_20[-1] < 0.45 * psi1_fene_20[0]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].loglog(wi_list, eta_fene_60, "-s", color="#4d66b3", lw=2.0, ms=5, label="FENE BD ($b = 60$)")
axes[0].loglog(wi_list, eta_fene_20, "-o", color="#b82531", lw=2.0, ms=5, label="FENE BD ($b = 20$)")
axes[0].axhline(1.0, color="gray", ls=":", label=r"Hookean limit $\eta_p = 1$")
axes[0].set_xlabel(r"Weissenberg number $\mathrm{Wi} = \lambda_H\dot{\gamma}$")
axes[0].set_ylabel(r"Dimensionless viscosity $\eta_p(\mathrm{Wi})$")
axes[0].set_title(r"Polymer viscosity")
axes[0].legend(fontsize=8.5)

axes[1].loglog(wi_list, psi1_fene_20, "-^", color="#4d99bf", lw=2.0, ms=5.5, label=r"FENE BD $\Psi_1(\mathrm{Wi}) = N_1 / \mathrm{Wi}^2$ ($b=20$)")
axes[1].axhline(2.0, color="gray", ls=":", label=r"Hookean limit $\Psi_1 = 2$")
axes[1].set_xlabel(r"Weissenberg number $\mathrm{Wi} = \lambda_H\dot{\gamma}$")
axes[1].set_ylabel(r"First normal-stress coeff. $\Psi_1$")
axes[1].set_title(r"First normal stress coefficient")
axes[1].legend(fontsize=8.5)
log_ticks(axes[0], "x", [0.4, 1, 2, 4, 7])
log_ticks(axes[0], "y", [0.4, 0.6, 0.8, 1.0])
log_ticks(axes[1], "x", [0.4, 1, 2, 4, 7])
log_ticks(axes[1], "y", [0.3, 0.5, 1, 2])
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. Uniaxial extension: Hookean, FENE and wormlike-chain springs

In Lecture 1 the stress of the Oldroyd-B model diverged in uniaxial extension at $\mathrm{Wi} _ {\mathrm{ext}} = 1/2$. The demonstration follows the molecules above this value, at $\mathrm{Wi} _ {\mathrm{ext}} = 1.0$ with $b = 30$. The extension of Hookean dumbbells grows exponentially without limit. FENE and wormlike-chain dumbbells reach a steady extension with $\langle Q^2 \rangle < b$.''',
        "demo4_code": r'''heading("Demonstration 4: uniaxial extension at Wi_ext = 1.0")

L_ext_1 = np.diag([1.0, -0.5, -0.5])
t_ext_bd = np.linspace(0.0, 5.0, 61)

bd_ext_hook = brownian_chains.simulate_dumbbell_bd(lambda _t: L_ext_1, t_ext_bd, model="hookean", b_ext=30.0, n_trajectories=650, control_variate=False, seed=19)
bd_ext_fene = brownian_chains.simulate_dumbbell_bd(lambda _t: L_ext_1, t_ext_bd, model="fene", b_ext=30.0, n_trajectories=650, control_variate=False, seed=19)
bd_ext_wlc = brownian_chains.simulate_dumbbell_bd(lambda _t: L_ext_1, t_ext_bd, model="wlc", b_ext=30.0, n_trajectories=650, control_variate=False, seed=19)

print("At t=5.0 (Wi_ext=1.0, b=30):")
print(f"  Hookean <Q^2> = {bd_ext_hook['mean_Q2'][-1]:.1f} (diverges exponentially >> b=30)")
print(f"  FENE    <Q^2> = {bd_ext_fene['mean_Q2'][-1]:.2f} (< 30.0, steady stretched plateau)")
print(f"  WLC     <Q^2> = {bd_ext_wlc['mean_Q2'][-1]:.2f} (< FENE due to stiffer (1 - Q/sqrt(b))^-2 force)")
assert bd_ext_hook["mean_Q2"][-1] > 40.0
assert 8.0 < bd_ext_fene["mean_Q2"][-1] < 30.0
assert 4.0 < bd_ext_wlc["mean_Q2"][-1] < bd_ext_fene["mean_Q2"][-1]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].semilogy(t_ext_bd, bd_ext_hook["mean_Q2"], "--", color="gray", lw=2.0, label="Hookean (unbounded)")
axes[0].semilogy(t_ext_bd, bd_ext_fene["mean_Q2"], "-", color="#4d66b3", lw=2.1, label="FENE ($b=30$)")
axes[0].semilogy(t_ext_bd, bd_ext_wlc["mean_Q2"], "-", color="#b82531", lw=2.1, label="Wormlike chain ($b=30$)")
axes[0].axhline(30.0, color="k", ls=":", label="Limit $b = 30$")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[0].set_ylabel(r"Mean-square extension $\langle Q^2 \rangle(t)$")
axes[0].set_title(r"Mean-square extension at $\mathrm{Wi}_{\mathrm{ext}} = 1$")
axes[0].legend(fontsize=8)

# Weak dt convergence check on FENE <Q^2>(t=1.2):
dt_weak = np.array([0.24, 0.12, 0.06, 0.03])
q2_ref = brownian_chains.simulate_dumbbell_bd(lambda _t: L_ext_1, np.linspace(0.0, 1.2, 121), model="fene", b_ext=30.0, n_trajectories=2200, control_variate=False, seed=55)["mean_Q2"][-1]
weak_errs = []
for dtw in dt_weak:
    tw = np.linspace(0.0, 1.2, int(round(1.2 / dtw)) + 1)
    val = brownian_chains.simulate_dumbbell_bd(lambda _t: L_ext_1, tw, model="fene", b_ext=30.0, n_trajectories=2200, control_variate=False, seed=55)["mean_Q2"][-1]
    weak_errs.append(abs(val - q2_ref))
axes[1].loglog(dt_weak, weak_errs, "-o", color="#4d99bf", lw=2.0, ms=5.5, label=r"$|\langle Q^2\rangle_{\Delta t} - \langle Q^2\rangle_{\mathrm{ref}}|$")
axes[1].loglog(dt_weak, weak_errs[0] * (dt_weak / dt_weak[0]), "k--", lw=1.6, label=r"Weak $\mathcal{O}(\Delta t)$ reference")
axes[1].set_xlabel(r"Time step $\Delta t / \lambda_H$")
axes[1].set_ylabel(r"Weak observable error at $t = 1.2$")
axes[1].set_title(r"Error against the time step")
axes[1].legend(fontsize=8.5)
log_ticks(axes[1], "x", [0.03, 0.06, 0.12, 0.25])
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The cell below prints the source of `brownian_chains.solve_fene_cubic_radial`. The substitution $R = x + Y/3$ reduces $R^3 - Y R^2 - b(1+\alpha)R + b Y = 0$ to $x^3 + p x + q = 0$ with $p = -b(1+\alpha) - Y^2/3$, which is negative for all $Y \geq 0$. The cubic then has three real roots, $R_1 < 0 \leq R_2 < \sqrt{b} < R_3$. The function takes the middle root from the trigonometric formula for the roots of a cubic and improves it with one Newton step.

### Check against the package

The check below computes the three roots of $P(R) = 0$ with `np.roots` for random values of $(Y, b, \alpha)$, and verifies that exactly one of them lies in $[0, \sqrt{b})$ and that it agrees with `solve_fene_cubic_radial` to $10^{-13}$.''',
        "inside_code": r'''heading("Inside the algorithm: the root of the cubic equation against np.roots")
print(show_source(brownian_chains.solve_fene_cubic_radial))

rng_cub = np.random.default_rng(303)
Y_rand = rng_cub.uniform(0.01, 120.0, size=25)
b_rand = 36.0
alpha_rand = 0.18

R_vec = brownian_chains.solve_fene_cubic_radial(Y_rand, b_ext=b_rand, coeff_alpha=alpha_rand)
max_root_diff = 0.0
for idx, yv in enumerate(Y_rand):
    coeffs = [1.0, -yv, -b_rand * (1.0 + alpha_rand), b_rand * yv]
    roots_all = np.sort(np.real_if_close(np.roots(coeffs)))
    # Verify exact root separation R_1 < 0 < R_2 < sqrt(b) < R_3:
    assert roots_all[0] < 0.0 < roots_all[1] < math.sqrt(b_rand) < roots_all[2]
    max_root_diff = max(max_root_diff, abs(float(roots_all[1]) - float(R_vec[idx])))

print("Verified root ordering R_1 < 0 < R_2 < sqrt(b) < R_3 across all 25 test cases.")
print(f"Max |R_viete_newton - np.roots middle root|: {max_root_diff:.3e}")
assert max_root_diff < 1e-13''',
        "check_code": r'''heading("Self-check for the exercises")
atlas_03 = [entry for entry in constants_benchmarks.RHEO_ATLAS_DB if entry["lecture"] == "03"]
assert len(atlas_03) == 1
assert bd_safe_8["overstretched_count"] == 0 and bd_unsafe_8["overstretched_count"] > 0
assert max_root_diff < 1e-13
print("All checks passed.")''',
        "ex1_problem": r'''Check by numerical quadrature, for $b$ between 6 and 200, that the equilibrium distribution $\psi _ {\mathrm{eq}}(\mathbf{Q}) \propto (1 - Q^2/b)^{b/2}$ of a FENE dumbbell gives $\langle Q^2\rangle _ {\mathrm{eq}} = \frac{3b}{b + 5}$, and compare with a Brownian dynamics simulation without flow (`simulate_dumbbell_bd` with $\mathbf{L} = \mathbf{0}$).''',
        "ex1_code": r'''heading("Exercise 1: equilibrium distribution of the FENE dumbbell")

b_grid_ex1 = np.array([6.0, 10.0, 20.0, 40.0, 80.0, 200.0])
q2_quad = []
for bv in b_grid_ex1:
    r_q = np.linspace(0.0, math.sqrt(bv) * (1.0 - 1e-9), 4000)
    w_boltz = (r_q**2) * ((1.0 - (r_q**2) / bv) ** (0.5 * bv))
    num_int = float(trapezoid((r_q**2) * w_boltz, r_q))
    den_int = float(trapezoid(w_boltz, r_q))
    q2_quad.append(num_int / den_int)

q2_exact = 3.0 * b_grid_ex1 / (b_grid_ex1 + 5.0)
quad_err = float(np.max(np.abs(np.array(q2_quad) - q2_exact)))

# Cross-check zero-flow BD relaxation at b = 20:
bd_eq20 = brownian_chains.simulate_dumbbell_bd(
    lambda _t: np.zeros((3, 3)), np.linspace(0.0, 4.0, 81), model="fene", b_ext=20.0, n_trajectories=4000, control_variate=False, seed=44
)
bd_q2_mean = float(np.mean(bd_eq20["mean_Q2"][40:]))
exact_20 = 3.0 * 20.0 / 25.0

print(f"Quadrature against 3b/(b+5) max error across b in [6, 200]: {quad_err:.3e}")
print(f"Zero-flow BD <Q^2>_eq (b=20): {bd_q2_mean:.4f} against exact 3b/(b+5) = {exact_20:.4f}")
assert quad_err < 1e-7
assert abs(bd_q2_mean - exact_20) < 0.08

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
for bv, col in [(8.0, "#b82531"), (25.0, "#4d66b3"), (120.0, "#4d99bf")]:
    rq = np.linspace(0.0, math.sqrt(bv) * 0.999, 500)
    pdf = (rq**2) * ((1.0 - (rq**2) / bv) ** (0.5 * bv))
    pdf /= float(trapezoid(pdf, rq))
    axes[0].plot(rq, pdf, lw=2.0, color=col, label=rf"FENE $b = {bv:.0f}$ ($\sqrt{{b}}={math.sqrt(bv):.2f}$)")
rq_h = np.linspace(0.0, 5.0, 400)
pdf_h = (rq_h**2) * np.exp(-0.5 * rq_h**2); pdf_h /= float(trapezoid(pdf_h, rq_h))
axes[0].plot(rq_h, pdf_h, "k--", lw=1.7, label=r"Hookean ($b\to\infty$)")
axes[0].set_xlabel("Dimensionless connector length $Q$")
axes[0].set_ylabel(r"Radial PDF $p_{\mathrm{eq}}(Q)$")
axes[0].set_title(r"Equilibrium distribution of the extension")
axes[0].legend(fontsize=8)

axes[1].semilogx(b_grid_ex1, q2_exact, "k-", lw=2.0, label="Exact $3b / (b + 5)$")
axes[1].semilogx(b_grid_ex1, q2_quad, "o", color="#4d66b3", ms=5.5, label="Quadrature")
axes[1].axhline(3.0, color="gray", ls=":", label=r"Hookean, $\langle Q^2\rangle = 3$")
axes[1].set_xlabel("Extensibility parameter $b$")
axes[1].set_ylabel(r"Equilibrium $\langle Q^2 \rangle_{\mathrm{eq}}$")
axes[1].set_title(r"Equilibrium $\langle Q^2\rangle$ against $b$")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** At equilibrium the probability flux is zero, so that $\nabla\ln\psi _ {\mathrm{eq}} = -\mathbf{F}(\mathbf{Q}) = -\frac{\mathbf{Q}}{1 - Q^2/b}$, which integrates to $\psi _ {\mathrm{eq}}(\mathbf{Q}) \propto (1 - Q^2/b)^{b/2}$. With $u = Q^2/b$ the radial integrals are Beta functions, $B(5/2, b/2 + 1) / B(3/2, b/2 + 1) = \frac{3/2}{b/2 + 5/2}$, and $\langle Q^2\rangle _ {\mathrm{eq}} = \frac{3b}{b + 5}$, which is smaller than the value 3 of a Hookean dumbbell. The quadrature agrees with the formula to $2\times10^{-14}$. The simulation with $b = 20$ gives 2.425 against 2.400, a difference of 1 % from a finite ensemble and a finite time step.''',
        "ex2_problem": r'''Run the explicit Euler–Maruyama scheme (`explicit_unsafe=True`) and the semi-implicit scheme (`explicit_unsafe=False`) for $\mathrm{Wi} \in \lbrace 2, 5, 8, 12 \rbrace$ and $\Delta t \in \lbrace 0.02, 0.05, 0.10, 0.15 \rbrace$ with `b_ext = 25`, `n_trajectories = 500` and `t_end = 1.8`, and count the events in which a connector reaches or exceeds its maximum length, $Q \geq \sqrt{b}$.''',
        "ex2_code": r'''heading("Exercise 2: overstretched connectors with the explicit Euler scheme")

wi_grid_2 = [2.0, 5.0, 8.0, 12.0]
dt_grid_2 = [0.02, 0.05, 0.10, 0.15]
viol_unsafe = np.zeros((len(dt_grid_2), len(wi_grid_2)), dtype=float)
viol_safe = np.zeros((len(dt_grid_2), len(wi_grid_2)), dtype=float)

for i_d, dtv in enumerate(dt_grid_2):
    t_g2 = np.linspace(0.0, 1.8, max(3, int(round(1.8 / dtv)) + 1))
    for j_w, wv in enumerate(wi_grid_2):
        Lm = np.array([[0.0, wv, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ru = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lm: L, t_g2, model="fene", b_ext=25.0, n_trajectories=500, explicit_unsafe=True, control_variate=False, seed=9)
        rs = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lm: L, t_g2, model="fene", b_ext=25.0, n_trajectories=500, explicit_unsafe=False, control_variate=False, seed=9)
        viol_unsafe[i_d, j_w] = float(ru["overstretched_count"])
        viol_safe[i_d, j_w] = float(rs["overstretched_count"])

print(f"Total overstretched counts across 16 (Wi, dt) runs -> explicit Euler: {int(np.sum(viol_unsafe))}, semi-implicit: {int(np.sum(viol_safe))}")
print(f"At (Wi=8, dt=0.10): explicit violations = {int(viol_unsafe[2, 2])} against semi-implicit = {int(viol_safe[2, 2])}")
assert int(np.sum(viol_safe)) == 0
assert viol_unsafe[2, 2] > 0 and np.sum(viol_unsafe) > 200

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
im = axes[0].imshow(np.log10(viol_unsafe + 1.0), origin="lower", aspect="auto", cmap="josey2024")
plt.colorbar(im, ax=axes[0], label=r"$\log_{10}(\mathrm{violations} + 1)$")
axes[0].set_xticks(range(len(wi_grid_2)), [str(w) for w in wi_grid_2])
axes[0].set_yticks(range(len(dt_grid_2)), [str(d) for d in dt_grid_2])
axes[0].set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
axes[0].set_ylabel(r"Time step $\Delta t / \lambda_H$")
axes[0].set_title(r"Overstretched steps of the explicit scheme")

q_plot = np.linspace(0.0, 7.0, 350)
q_plot = q_plot[np.abs(q_plot - 5.0) > 0.06]
f_raw = q_plot / (1.0 - (q_plot**2) / 25.0)
axes[1].plot(q_plot[q_plot < 5.0], f_raw[q_plot < 5.0], color="#4d99bf", lw=2.1, label=r"Restoring force ($Q < \sqrt{b}=5$)")
axes[1].plot(q_plot[q_plot > 5.0], f_raw[q_plot > 5.0], "--", color="#b82531", lw=2.1, label=r"Force points outwards ($Q > \sqrt{b}=5$)")
axes[1].axhline(0.0, color="k", lw=1.0)
axes[1].axvline(5.0, color="gray", ls=":")
axes[1].set_ylim(-40.0, 40.0)
axes[1].set_xlabel("Connector length $Q$")
axes[1].set_ylabel("Radial force coefficient $Q / (1 - Q^2/25)$")
axes[1].set_title(r"FENE force coefficient on both sides of $\sqrt{b}$")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** A Gaussian random displacement is unbounded, so an explicit step of any size moves a strongly stretched dumbbell beyond $Q = \sqrt{b}$ with a non-zero probability. Beyond that length $1 - Q^2/b$ is negative and the spring force points outwards. The explicit scheme produces 5848 such events in the 16 runs, 486 of them at $\mathrm{Wi} = 8$ and $\Delta t = 0.10$. The semi-implicit scheme produces none: it evaluates the spring force at the new length, and the cubic equation for that length has exactly one root between 0 and $\sqrt{b}$. No rejection or reflection of steps is needed.''',
        "ex3_problem": r'''Write a vectorized semi-implicit Brownian dynamics solver for FENE dumbbells in NumPy ($b = 36$, $\mathrm{Wi} = 5.0$, 3500 trajectories, $0 \le t \le 3.0$), and compare $\langle Q^2\rangle(t)$, $\tau _ {xy}(t)$ and $N_1(t)$ with `brownian_chains.simulate_dumbbell_bd`; the two should agree within 3 %.''',
        "ex3_code": r'''heading("Exercise 3: a vectorized semi-implicit solver for FENE dumbbells")

b_s3, wi_s3, n_s3 = 36.0, 5.0, 3500
t_s3 = np.linspace(0.0, 3.0, 91)
L_s3 = np.array([[0.0, wi_s3, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

def cubic_radial_scratch(Y_n: np.ndarray, b_v: float, alpha_v: float) -> np.ndarray:
    a1 = -Y_n
    a2 = -b_v * (1.0 + alpha_v)
    a3 = b_v * Y_n
    p = a2 - (a1**2) / 3.0
    q = (2.0 * (a1**3)) / 27.0 - (a1 * a2) / 3.0 + a3
    rt = np.sqrt(np.maximum(-p / 3.0, 1e-30))
    phi = np.arccos(np.clip(-q / (2.0 * (rt**3)), -1.0, 1.0))
    r0 = np.clip(2.0 * rt * np.cos((phi - 2.0 * math.pi) / 3.0) - a1 / 3.0, 0.0, math.sqrt(b_v) * (1.0 - 1e-11))
    den = np.maximum(1.0 - (r0**2) / b_v, 1e-15)
    fv = r0 * (1.0 + alpha_v / den) - Y_n
    dfv = 1.0 + alpha_v * (1.0 + (r0**2) / b_v) / (den**2)
    return np.where(Y_n == 0.0, 0.0, np.clip(r0 - fv / dfv, 0.0, math.sqrt(b_v) * (1.0 - 1e-14)))

rng_s3 = np.random.default_rng(77)
Q_s = rng_s3.normal(0.0, 1.0, size=(n_s3, 3)) * math.sqrt(b_s3 / (b_s3 + 5.0))
n0 = np.linalg.norm(Q_s, axis=1, keepdims=True)
Q_s = np.where(n0 > 0.92 * math.sqrt(b_s3), Q_s * (0.92 * math.sqrt(b_s3) / np.maximum(n0, 1e-12)), Q_s)

txy_sc = np.zeros_like(t_s3)
n1_sc = np.zeros_like(t_s3)
q2_sc = np.zeros_like(t_s3)

for k in range(t_s3.size):
    Fq = Q_s / np.maximum(1.0 - np.sum(Q_s**2, axis=1, keepdims=True) / b_s3, 1e-12)
    txy_sc[k] = float(np.mean(Q_s[:, 0] * Fq[:, 1]))
    n1_sc[k] = float(np.mean(Q_s[:, 0] * Fq[:, 0] - Q_s[:, 1] * Fq[:, 1]))
    q2_sc[k] = float(np.mean(np.sum(Q_s**2, axis=1)))
    if k == t_s3.size - 1:
        break
    dtk = float(t_s3[k + 1] - t_s3[k])
    dW = rng_s3.normal(0.0, math.sqrt(dtk), size=(n_s3, 3))
    Qp = Q_s + (Q_s @ L_s3.T - 0.5 * Fq) * dtk + dW
    rp = np.linalg.norm(Qp, axis=1, keepdims=True)
    Qp = np.where(rp >= 0.99 * math.sqrt(b_s3), Qp * (0.99 * math.sqrt(b_s3) / np.maximum(rp, 1e-12)), Qp)
    Yv = Q_s + 0.5 * (Q_s @ L_s3.T + Qp @ L_s3.T) * dtk - 0.25 * Fq * dtk + dW
    Yn = np.linalg.norm(Yv, axis=1)
    Rn = cubic_radial_scratch(Yn, b_s3, 0.25 * dtk)
    Q_s = Rn[:, None] * (Yv / np.maximum(Yn[:, None], 1e-15))

pkg_s3 = brownian_chains.simulate_dumbbell_bd(
    lambda _t: L_s3, t_s3, model="fene", b_ext=b_s3, n_trajectories=n_s3, control_variate=False, seed=77
)

# Because seed=77 without control_variate draws one extra dummy Q_cv array at initialization in simulate_dumbbell_bd,
# ensemble steady means agree within standard Monte Carlo error (~1-2%):
rel_q2 = abs(float(np.mean(q2_sc[50:])) - float(np.mean(pkg_s3["mean_Q2"][50:]))) / float(np.mean(pkg_s3["mean_Q2"][50:]))
rel_txy = abs(float(np.mean(txy_sc[50:])) - float(np.mean(pkg_s3["tau_xy"][50:]))) / float(np.mean(pkg_s3["tau_xy"][50:]))
print(f"Steady <Q^2>: this solver={np.mean(q2_sc[50:]):.3f} against package={np.mean(pkg_s3['mean_Q2'][50:]):.3f} (rel diff={rel_q2:.3f})")
print(f"Steady tau_xy: this solver={np.mean(txy_sc[50:]):.3f} against package={np.mean(pkg_s3['tau_xy'][50:]):.3f} (rel diff={rel_txy:.3f})")
assert rel_q2 < 0.03 and rel_txy < 0.04
assert float(np.max(q2_sc)) < b_s3

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(t_s3, pkg_s3["tau_xy"], "k-", lw=2.0, label=r"Package solver, $\tau_{xy}$")
axes[0].plot(t_s3, txy_sc, "--", color="#4d66b3", lw=2.0, label=r"This solver, $\tau_{xy}$")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[0].set_ylabel(r"Shear stress $\tau_{xy}$")
axes[0].set_title(r"Shear stress ($\mathrm{Wi} = 5$, $b = 36$)")
axes[0].legend(fontsize=8.5)

axes[1].plot(t_s3, pkg_s3["N1"], "k-", lw=2.0, label="Package solver, $N_1$")
axes[1].plot(t_s3, n1_sc, "--", color="#4d99bf", lw=2.0, label="This solver, $N_1$")
axes[1].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[1].set_ylabel(r"First normal stress difference $N_1$")
axes[1].set_title(r"First normal stress difference")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** All trajectories are advanced together with array operations, and the cubic equation is solved in closed form at a fixed cost for each step. The steady values of $\langle Q^2\rangle$ and of the shear stress agree within a fraction of 1 %. The fluctuations that remain on the curves are the statistical error of 3500 trajectories. At low Weissenberg number this error is larger than the stress itself, which is the reason for the control variate of Lecture 4.''',
    },
    {
        "num": r'''04''',
        "slug": r'''04_kramers_stress_control_variates''',
        "title": r'''4. The Kramers stress and variance reduction with control variates''',
        "hook": r'''The stress of an ensemble of dumbbells is an average of $\mathbf{Q}\mathbf{F}$ over the trajectories (the Kramers expression). At equilibrium each component of this product fluctuates with a standard deviation of order 1 in units of $n_p k_B T$, while the shear stress at a Weissenberg number of 0.05 is about 0.05 in the same units. With 2000 trajectories the statistical error is then about half of the signal. Because the error decreases as $N _ {\mathrm{tr}}^{-1/2}$, an error ten times smaller needs a hundred times more trajectories.

A control variate removes most of this error at little cost. A Hookean dumbbell, whose stress is known exactly, is simulated with the same random numbers as the FENE dumbbell; the difference between its simulated and its exact stress estimates the statistical error, which is then subtracted. This lecture derives the method and measures the reduction of the variance.''',
        "objectives": [
            r'''Write the Kramers expression $\boldsymbol{\tau} _ p = n_p\langle \mathbf{Q}\otimes\mathbf{F}(\mathbf{Q})\rangle - n_p k_B T\,\mathbf{I}$ and explain why its relative statistical error grows as the Weissenberg number decreases.''',
            r'''Derive the Hookean control variate driven by the same random numbers, and measure the variance reduction factor with `brownian_chains.simulate_dumbbell_bd`.''',
            r'''Check that the standard error decreases as $N _ {\mathrm{tr}}^{-1/2}$ and that the variance reduction factor is $(1 - \rho^2)^{-1}$, with $\rho$ the correlation between the two stresses.''',
            r'''Show that a control variate with independent random numbers increases the variance.''',
        ],
        "sec1_md": r'''## 1. The Kramers expression and its statistical error at low Weissenberg number

In the kinetic theory of polymers the polymer stress is given by the Kramers expression (in units in which $n_p k_B T = 1$ and $\lambda_H = 1$):

$$
\boldsymbol{\tau}_p(t) = \langle \mathbf{Q}(t) \otimes \mathbf{F}(\mathbf{Q}(t)) \rangle - \mathbf{I} \approx \frac{1}{N_{\mathrm{tr}}}\sum_{m=1}^{N_{\mathrm{tr}}} \left[\mathbf{Q}^{(m)}(t)\mathbf{F}(\mathbf{Q}^{(m)}(t))^\top - \mathbf{I}\right].
$$

At rest $\langle Q_x F_y \rangle = 0$, but the variance $\operatorname{Var}(Q_x F_y) = \langle Q_x^2 F_y^2 \rangle$ is about 1. The standard error of the shear stress from $N _ {\mathrm{tr}}$ trajectories is therefore about $N _ {\mathrm{tr}}^{-1/2}$, whatever the Weissenberg number, and the ratio of the stress to its error decreases as $\mathrm{Wi}\sqrt{N _ {\mathrm{tr}}}$ when $\mathrm{Wi} \to 0$.

To remove this error without a closure approximation, a Hookean dumbbell $\mathbf{Q} _ {\mathrm{cv}}^{(m)}(t)$ is simulated next to each trajectory $m$, with the same random increments $d\mathbf{W}^{(m)}(t)$. The exact second moment of Hookean dumbbells, $\mathbf{C} _ {\mathrm{det}}$, obeys the deterministic equation $\dot{\mathbf{C}} _ {\mathrm{det}} = \mathbf{L}\mathbf{C} _ {\mathrm{det}} + \mathbf{C} _ {\mathrm{det}}\mathbf{L}^\top - (\mathbf{C} _ {\mathrm{det}} - \mathbf{I})$ and is integrated alongside. The estimator of the stress is

$$
\hat{\tau}_{xy}(t) = \frac{1}{N_{\mathrm{tr}}}\sum_{m=1}^{N_{\mathrm{tr}}} \Bigl[\underbrace{Q_x^{(m)} F_y(\mathbf{Q}^{(m)})}_{\text{Unbiased nonlinear virial}} - \beta^{\ast}\bigl(\underbrace{Q_{\mathrm{cv},x}^{(m)} Q_{\mathrm{cv},y}^{(m)} - C_{\mathrm{det},xy}(t)}_{\text{Exact mean zero}}\bigr)\Bigr], \qquad \beta^{\ast} = \frac{\operatorname{Cov}(\tau_{\mathrm{raw}}, \tau_{\mathrm{cv}})}{\operatorname{Var}(\tau_{\mathrm{cv}})}.
$$

The expectation of $Q _ {\mathrm{cv},x} Q _ {\mathrm{cv},y} - C _ {\mathrm{det},xy}$ is zero, so the estimator $\hat{\tau} _ {xy}$ is unbiased for the FENE and wormlike-chain springs. Its variance is smaller than that of the plain estimator by the variance reduction factor $\mathrm{VRF} = (1 - \rho^2)^{-1}$, where $\rho$ is the correlation between the two terms.''',
        "demo1_code": r'''heading("Demonstration 1: shear stress with and without the control variate at Wi = 0.08")

t_cv = np.linspace(0.0, 3.0, 61)
wi_low = 0.08
L_low = np.array([[0.0, wi_low, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

bd_raw = brownian_chains.simulate_dumbbell_bd(
    lambda _t: L_low, t_cv, model="fene", b_ext=40.0, n_trajectories=1500, control_variate=False, seed=12
)
bd_cv = brownian_chains.simulate_dumbbell_bd(
    lambda _t: L_low, t_cv, model="fene", b_ext=40.0, n_trajectories=1500, control_variate=True, seed=12
)

vrf_achieved = bd_cv["variance_reduction_factor"]
mean_se_raw = float(np.mean(bd_raw["std_err_tau_xy"][1:]))
mean_se_cv = float(np.mean(bd_cv["std_err_tau_xy"][1:]))

print("FENE (b=40, Wi=0.08, N_tr=1500):")
print(f"  Without control variate mean std error           : {mean_se_raw:.4e} (noise ~ {mean_se_raw/wi_low*100:.1f}% of signal)")
print(f"  Control-variate mean std error      : {mean_se_cv:.4e}")
print(f"  Achieved variance reduction factor  : {vrf_achieved:.1f}x (equivalent to {int(1500*vrf_achieved):,d} raw trajectories)")
assert vrf_achieved > 15.0
assert mean_se_cv < 0.25 * mean_se_raw

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(t_cv, bd_raw["tau_xy"], color="#99cce6", lw=1.5, label="Without control variate")
axes[0].fill_between(t_cv, bd_raw["tau_xy"] - 1.96 * bd_raw["std_err_tau_xy"], bd_raw["tau_xy"] + 1.96 * bd_raw["std_err_tau_xy"], color="#4d66b3", alpha=0.15, label="95 % interval, without control variate")
axes[0].plot(t_cv, bd_cv["tau_xy"], color="#b82531", lw=2.2, label=rf"With control variate (VRF = {vrf_achieved:.1f}x)")
axes[0].plot(t_cv, (40.0 / 45.0) * wi_low * (1.0 - np.exp(-t_cv)), "k--", lw=1.4, label="Linear estimate")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[0].set_ylabel(r"Shear stress $\tau_{xy}(t)$")
axes[0].set_title(r"Shear stress at $\mathrm{Wi} = 0.08$")
axes[0].legend(fontsize=8)

axes[1].semilogy(t_cv[1:], bd_raw["std_err_tau_xy"][1:], "--", color="#4d66b3", lw=1.9, label="Without control variate")
axes[1].semilogy(t_cv[1:], bd_cv["std_err_tau_xy"][1:], "-", color="#b82531", lw=2.1, label="With control variate")
axes[1].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[1].set_ylabel(r"Standard error $\mathrm{SE}(\tau_{xy})$")
axes[1].set_title(r"Standard error")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. The Hookean control variate and the $N _ {\mathrm{tr}}^{-1/2}$ law

A first test applies `control_variate=True` to an ensemble of Hookean dumbbells (`model="hookean"`). The control variate is then identical to the simulated dumbbell at every step, $\mathbf{Q}^{(m)}(t) = \mathbf{Q} _ {\mathrm{cv}}^{(m)}(t)$, so that $\rho = 1$, the optimal weight is $\beta^{\ast} = 1$, and the fluctuations cancel completely. What remains is the deterministic solution $\tau _ {xy}(t) = \mathrm{Wi}(1 - e^{-t})$, reproduced to better than $10^{-4}$ even with a very small ensemble. For FENE springs the cancellation is incomplete; the remaining error still decreases as $N _ {\mathrm{tr}}^{-1/2}$, with a much smaller prefactor.''',
        "demo2_code": r'''heading("Demonstration 2: the Hookean dumbbell and the dependence of the standard error on N_tr")

bd_hook_cv = brownian_chains.simulate_dumbbell_bd(
    lambda _t: L_low, t_cv, model="hookean", n_trajectories=600, control_variate=True, seed=11
)
exact_hook_low = wi_low * (1.0 - np.exp(-t_cv))
hook_err = float(np.max(np.abs(bd_hook_cv["tau_xy"] - exact_hook_low)))

ntr_list = np.array([120, 240, 480, 960, 1920])
se_raw_n, se_cv_n = [], []
L_w015 = np.array([[0.0, 0.15, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
t_short = np.linspace(0.0, 1.6, 33)

for n_tr in ntr_list:
    r_run = brownian_chains.simulate_dumbbell_bd(lambda _t: L_w015, t_short, model="fene", b_ext=45.0, n_trajectories=int(n_tr), control_variate=True, seed=25)
    se_raw_n.append(float(np.mean(r_run["raw_std_err_tau_xy"][8:])))
    se_cv_n.append(float(np.mean(r_run["std_err_tau_xy"][8:])))

slope_raw = float(np.polyfit(np.log(ntr_list), np.log(se_raw_n), 1)[0])
slope_cv = float(np.polyfit(np.log(ntr_list), np.log(se_cv_n), 1)[0])
print(f"Hookean CV max |tau_xy - Wi*(1 - e^-t)| with N_tr=600: {hook_err:.3e}")
print(f"Monte Carlo SE slopes against N_tr -> raw: {slope_raw:.3f}, CV: {slope_cv:.3f} (exact = -0.500)")
assert hook_err < 1e-4
assert -0.58 < slope_raw < -0.42 and -0.58 < slope_cv < -0.42
assert se_cv_n[-1] < 0.22 * se_raw_n[-1]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(t_cv, exact_hook_low, "k-", lw=2.2, label=r"Exact $0.08(1 - e^{-t})$")
axes[0].plot(t_cv[::3], bd_hook_cv["tau_xy"][::3], "o", color="#4d99bf", ms=5, label=r"Hookean, with control variate ($N_{\mathrm{tr}}=600$)")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[0].set_ylabel(r"Shear stress $\tau_{xy}(t)$")
axes[0].set_title(r"Hookean dumbbells with the control variate")
axes[0].legend(fontsize=8.5)

axes[1].loglog(ntr_list, se_raw_n, "--o", color="#4d66b3", lw=2.0, ms=5, label=rf"Without control variate (slope={slope_raw:.2f})")
axes[1].loglog(ntr_list, se_cv_n, "-s", color="#b82531", lw=2.1, ms=5, label=rf"With control variate (slope={slope_cv:.2f})")
axes[1].loglog(ntr_list, se_cv_n[0] * np.sqrt(ntr_list[0] / ntr_list), "k:", lw=1.5, label=r"Reference $N_{\mathrm{tr}}^{-1/2}$")
axes[1].set_xlabel(r"Ensemble size $N_{\mathrm{tr}}$")
axes[1].set_ylabel(r"Mean standard error $\mathrm{SE}(\tau_{xy})$")
axes[1].set_title(r"Standard error against ensemble size")
axes[1].legend(fontsize=8)
log_ticks(axes[1], "x", [150, 300, 600, 1200, 2000])
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. The variance reduction factor against $\mathrm{Wi}$ and $b$

A Hookean control variate is most effective at low $\mathrm{Wi}$ and large $b$, and loses its correlation with the FENE simulation at high $\mathrm{Wi}$:
- For $\mathrm{Wi} \ll 1$ the dumbbells stay close to equilibrium, where $1 - Q^2/b \approx 1 - 3/b$. The FENE and the Hookean trajectories are then nearly the same, $\rho$ is close to 1, and the reduction factor is large.
- For $\mathrm{Wi} \gg 1$ the FENE dumbbells approach their maximum length while the Hookean ones continue to stretch, and the correlation decreases. At high $\mathrm{Wi}$, however, the stress is large compared with its statistical error, and the plain estimator is already accurate. The control variate is needed where the plain estimator is poor.''',
        "demo3_code": r'''heading("Demonstration 3: variance reduction factor against Wi and b")

wi_scan = np.array([0.05, 0.20, 0.6, 1.8, 5.0])
vrf_b25, vrf_b60, vrf_wlc = [], [], []
t_vrf = np.linspace(0.0, 1.6, 33)

for wv in wi_scan:
    Lw = np.array([[0.0, float(wv), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    r25 = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lw: L, t_vrf, model="fene", b_ext=25.0, n_trajectories=650, control_variate=True, seed=33)
    r60 = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lw: L, t_vrf, model="fene", b_ext=60.0, n_trajectories=650, control_variate=True, seed=33)
    rwl = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lw: L, t_vrf, model="wlc", b_ext=40.0, n_trajectories=650, control_variate=True, seed=33)
    vrf_b25.append(r25["variance_reduction_factor"])
    vrf_b60.append(r60["variance_reduction_factor"])
    vrf_wlc.append(rwl["variance_reduction_factor"])

print(f"Low-Wi=0.05 VRF -> FENE(b=60): {vrf_b60[0]:.1f}x, FENE(b=25): {vrf_b25[0]:.1f}x, WLC(b=40): {vrf_wlc[0]:.1f}x")
print(f"High-Wi=5.0 VRF -> FENE(b=60): {vrf_b60[-1]:.2f}x, FENE(b=25): {vrf_b25[-1]:.2f}x (not below 1)")
assert vrf_b60[0] > vrf_b25[0] > 10.0
assert vrf_wlc[0] > 4.0
assert min(vrf_b25) >= 1.0

fig, ax = plt.subplots(figsize=(7.6, 3.9))
ax.loglog(wi_scan, vrf_b60, "-s", color="#4d66b3", lw=2.1, ms=5.5, label="FENE ($b = 60$)")
ax.loglog(wi_scan, vrf_b25, "-o", color="#4d99bf", lw=2.1, ms=5.5, label="FENE ($b = 25$)")
ax.loglog(wi_scan, vrf_wlc, "-^", color="#b82531", lw=2.1, ms=5.5, label="Wormlike chain ($b = 40$)")
ax.axhline(1.0, color="gray", ls=":", label="VRF = 1")
ax.set_xlabel(r"Weissenberg number $\mathrm{Wi} = \lambda_H\dot{\gamma}$")
ax.set_ylabel("Variance reduction factor (VRF)")
ax.set_title(r"Variance reduction factor")
ax.legend(fontsize=8.5)
plt.show()''',
        "post3_sec4_md": r'''## 4. Flow curves from low to high Weissenberg number

With the control variate, flow curves can be computed from the Newtonian plateau ($\mathrm{Wi} = 0.05$) up to $\mathrm{Wi} = 4.5$ with $N _ {\mathrm{tr}} = 650$ dumbbells for each point, with errors small enough to distinguish Hookean, FENE and wormlike-chain springs.''',
        "demo4_code": r'''heading("Demonstration 4: flow curves from Wi = 0.05 to Wi = 4.5")

wi_fc = np.array([0.05, 0.15, 0.45, 1.5, 4.5])
t_fc = np.linspace(0.0, 5.6, 57)
eta_h, eta_f, eta_w, se_f_cv, se_f_raw = [], [], [], [], []

for wv in wi_fc:
    Lw = np.array([[0.0, float(wv), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rh = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lw: L, t_fc, model="hookean", n_trajectories=650, control_variate=True, seed=61)
    rf = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lw: L, t_fc, model="fene", b_ext=30.0, n_trajectories=650, control_variate=True, seed=61)
    rw = brownian_chains.simulate_dumbbell_bd(lambda _t, L=Lw: L, t_fc, model="wlc", b_ext=30.0, n_trajectories=650, control_variate=True, seed=61)
    eta_h.append(float(np.mean(rh["tau_xy"][38:]) / wv))
    eta_f.append(float(np.mean(rf["tau_xy"][38:]) / wv))
    eta_w.append(float(np.mean(rw["tau_xy"][38:]) / wv))
    se_f_cv.append(float(np.mean(rf["std_err_tau_xy"][38:]) / wv))
    se_f_raw.append(float(np.mean(rf["raw_std_err_tau_xy"][38:]) / wv))

print(f"Wi=0.05 zero-shear viscosity: Hookean={eta_h[0]:.4f}, FENE(b=30)={eta_f[0]:.4f} +/- {se_f_cv[0]:.4f} (without the control variate: +/- {se_f_raw[0]:.4f})")
assert abs(eta_h[0] - 1.0) < 0.02
assert se_f_cv[0] < 0.25 * se_f_raw[0]
assert eta_f[-1] < eta_f[0] and eta_w[-1] < eta_w[0]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].semilogx(wi_fc, eta_h, "-k", lw=2.0, label=r"Hookean ($\eta_p = 1$)")
axes[0].errorbar(wi_fc, eta_f, yerr=1.96 * np.array(se_f_cv), fmt="-o", color="#4d66b3", lw=2.0, capsize=3, label="FENE ($b=30$, CV 95% CI)")
axes[0].semilogx(wi_fc, eta_w, "-s", color="#b82531", lw=2.0, label="Wormlike chain ($b=30$, CV)")
axes[0].set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
axes[0].set_ylabel(r"Dimensionless polymer viscosity $\eta_p(\mathrm{Wi})$")
axes[0].set_title(r"Polymer viscosity")
axes[0].legend(fontsize=8)

axes[1].loglog(wi_fc, se_f_raw, "--o", color="#4d66b3", lw=1.9, label=r"Without control variate, $\mathrm{SE}(\tau_{xy})/\mathrm{Wi}$")
axes[1].loglog(wi_fc, se_f_cv, "-s", color="#4d99bf", lw=2.1, label="With control variate")
axes[1].set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
axes[1].set_ylabel(r"Viscosity standard error $\mathrm{SE}(\eta_p)$")
axes[1].set_title(r"Standard error of the viscosity")
axes[1].legend(fontsize=8)
log_ticks(axes[1], "y", [0.03, 0.1, 0.3, 0.7])
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The cell below prints the source of `brownian_chains.simulate_dumbbell_bd`. The relevant parts are the function `_record` and the block `if control_variate:`.
1. `Q` and `Q_cv` are advanced with the same array `dW`, drawn once in each step.
2. `C_det` is advanced with a midpoint scheme, so that `cv_xy = Q_cv[:, 0] * Q_cv[:, 1] - C_det[0, 1]` has zero expectation.
3. The weight `beta_opt = Cov(raw_xy, cv_xy) / Var(cv_xy)` is computed from the ensemble. It is close to 1 at low $\mathrm{Wi}$ and smaller when finite extensibility reduces the correlation.

### Check against the package

The check below verifies the identity $\operatorname{Var}(X - \beta^{\ast} Y) = (1 - \rho _ {XY}^2)\operatorname{Var}(X)$ in NumPy for coupled ensembles of FENE and Hookean dumbbells: the measured ratio of variances equals `1 / (1 - rho^2)` to rounding error.''',
        "inside_code": r'''heading("Inside the algorithm: the variance reduction factor and 1/(1 - rho^2)")
print(show_source(brownian_chains.simulate_dumbbell_bd))

rng_v = np.random.default_rng(404)
n_v = 5000
Z0 = rng_v.normal(0.0, 1.0, size=(n_v, 3))
b_v = 45.0
Q_f = Z0 * math.sqrt(b_v / (b_v + 5.0))
Q_h = Z0.copy()

# Advance 10 synchronized shear steps at Wi = 0.1, dt = 0.04:
dt_v = 0.04
L_v = np.array([[0.0, 0.10, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
C_d = np.eye(3)
for _ in range(10):
    dW_v = rng_v.normal(0.0, math.sqrt(dt_v), size=(n_v, 3))
    Ff = Q_f / np.maximum(1.0 - np.sum(Q_f**2, axis=1, keepdims=True) / b_v, 1e-12)
    Yv = Q_f + (Q_f @ L_v.T - 0.25 * Ff) * dt_v + dW_v
    Yn = np.linalg.norm(Yv, axis=1)
    Rn = brownian_chains.solve_fene_cubic_radial(Yn, b_ext=b_v, coeff_alpha=0.25 * dt_v)
    Q_f = Rn[:, None] * (Yv / np.maximum(Yn[:, None], 1e-15))
    Q_h = (Q_h + (Q_h @ L_v.T - 0.25 * Q_h) * dt_v + dW_v) / (1.0 + 0.25 * dt_v)
    C_d = C_d + dt_v * (L_v @ C_d + C_d @ L_v.T - (C_d - np.eye(3)))

X_raw = Q_f[:, 0] * (Q_f[:, 1] / (1.0 - np.sum(Q_f**2, axis=1) / b_v))
Y_cv = Q_h[:, 0] * Q_h[:, 1] - C_d[0, 1]
cov_mat = np.cov(X_raw, Y_cv, ddof=0)
beta_star = cov_mat[0, 1] / cov_mat[1, 1]
rho_xy = cov_mat[0, 1] / math.sqrt(cov_mat[0, 0] * cov_mat[1, 1])
var_ratio_emp = float(np.var(X_raw) / np.var(X_raw - beta_star * Y_cv))
var_ratio_theo = 1.0 / (1.0 - rho_xy**2)

print(f"Correlation rho(X_FENE, Y_Hook) = {rho_xy:.6f}, optimal beta* = {beta_star:.4f}")
print(f"Empirical VRF = {var_ratio_emp:.4f}x against theoretical 1/(1 - rho^2) = {var_ratio_theo:.4f}x")
assert abs(var_ratio_emp - var_ratio_theo) < 1e-10
assert var_ratio_emp > 20.0''',
        "check_code": r'''heading("Self-check for the exercises")
atlas_04 = [entry for entry in constants_benchmarks.RHEO_ATLAS_DB if entry["lecture"] == "04"]
assert len(atlas_04) == 1
assert vrf_achieved > 15.0 and hook_err < 1e-4
assert abs(var_ratio_emp - var_ratio_theo) < 1e-10
print("All checks passed.")''',
        "ex1_problem": r'''Check by radial quadrature that for a FENE dumbbell with $b = 15$, although $\langle Q^2\rangle _ {\mathrm{eq}} = \frac{3b}{b+5} = 2.25$ is smaller than 3, the mean $\langle \mathbf{Q}\cdot\mathbf{F}(\mathbf{Q})\rangle _ {\mathrm{eq}}$ equals 3 (that is, $\langle Q_i F_j\rangle _ {\mathrm{eq}} = \delta _ {ij}$), so that the Kramers expression gives zero polymer stress at rest. Repeat for other values of $b$.''',
        "ex1_code": r'''heading("Exercise 1: the equilibrium mean of Q.F for the FENE spring")

b_vals_eq = np.array([8.0, 15.0, 30.0, 60.0, 120.0])
q2_means, qf_means = [], []

for bv in b_vals_eq:
    rq = np.linspace(0.0, math.sqrt(bv) * (1.0 - 1e-8), 5000)
    # U(r) = -(b/2)*ln(1 - r^2/b) -> exp(-U) = (1 - r^2/b)^(b/2), F(r) = r / (1 - r^2/b)
    boltz = (rq**2) * ((1.0 - (rq**2) / bv) ** (0.5 * bv))
    z_norm = float(trapezoid(boltz, rq))
    q2_m = float(trapezoid((rq**2) * boltz, rq)) / z_norm
    qf_m = float(trapezoid((rq**2 / (1.0 - (rq**2) / bv)) * boltz, rq)) / z_norm
    q2_means.append(q2_m)
    qf_means.append(qf_m)

max_virial_err = float(np.max(np.abs(np.array(qf_means) - 3.0)))
print(f"At b = 15: <Q^2>_eq = {q2_means[1]:.6f} (< 3.0), yet <Q . F(Q)>_eq = {qf_means[1]:.8f} == 3.0")
print(f"Max |<Q . F>_eq - 3| across all b: {max_virial_err:.3e}")
assert max_virial_err < 1e-6
assert all(q2 < 2.95 for q2 in q2_means[:-1])

fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.semilogx(b_vals_eq, qf_means, "-o", color="#4d99bf", lw=2.2, ms=5.5, label=r"$\langle \mathbf{Q}\cdot\mathbf{F}(\mathbf{Q})\rangle_{\mathrm{eq}} \equiv 3$")
ax.semilogx(b_vals_eq, q2_means, "--s", color="#4d66b3", lw=2.0, ms=5.5, label=r"$\langle Q^2\rangle_{\mathrm{eq}} = 3b/(b+5) < 3$")
ax.set_xlabel("Extensibility parameter $b$")
ax.set_ylabel("Equilibrium average")
ax.set_title(r"$\langle\mathbf{Q}\cdot\mathbf{F}\rangle_{\mathrm{eq}}$ and $\langle Q^2\rangle_{\mathrm{eq}}$")
ax.legend(fontsize=8.5)
log_ticks(ax, "x", [8, 15, 30, 60, 120])
plt.show()''',
        "ex1_explain": r'''**Explanation.** Integration by parts gives $\int Q_i \frac{\partial U}{\partial Q_j} e^{-U}\,d^3\mathbf{Q} = \delta _ {ij}\int e^{-U}\,d^3\mathbf{Q}$ whenever $e^{-U}$ vanishes on the boundary, as $(1 - Q^2/b)^{b/2}$ does at $Q = \sqrt{b}$. Finite extensibility reduces $\langle Q^2\rangle _ {\mathrm{eq}}$, and the larger spring force compensates exactly: the quadrature gives 3.00000000 at $b = 15$ and differs from 3 by at most $2\times10^{-14}$ for the other values of $b$. The result holds for any spring law, which is why the isotropic term of the Kramers expression is $-\mathbf{I}$ for all of them.''',
        "ex2_problem": r'''Show the effect of a control variate that is not driven by the same random numbers as the simulation. At $\mathrm{Wi} = 0.08$, $b = 40$ and 1500 trajectories compare (1) the FENE simulation alone (`seed=12`), (2) the Hookean control variate with the same random numbers (`seed=12`), and (3) an estimator that subtracts an independent Hookean simulation (`seed=99`) and adds the exact Hookean result $C _ {\mathrm{det},xy}(t)$. Compute the variance reduction factor of (2) and of (3).''',
        "ex2_code": r'''heading("Exercise 2: a control variate with independent random numbers")

t_bug = np.linspace(0.0, 3.0, 61)
wi_b = 0.08
L_b = np.array([[0.0, wi_b, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

fene_raw = brownian_chains.simulate_dumbbell_bd(lambda _t: L_b, t_bug, model="fene", b_ext=40.0, n_trajectories=1500, control_variate=False, seed=12)
fene_sync = brownian_chains.simulate_dumbbell_bd(lambda _t: L_b, t_bug, model="fene", b_ext=40.0, n_trajectories=1500, control_variate=True, seed=12)
hook_indep = brownian_chains.simulate_dumbbell_bd(lambda _t: L_b, t_bug, model="hookean", b_ext=40.0, n_trajectories=1500, control_variate=False, seed=99)

exact_c_xy = wi_b * (1.0 - np.exp(-t_bug))
# Unbiased control-variate subtraction (beta = 1) with uncorrelated random numbers:
tau_buggy = fene_raw["tau_xy"] - (hook_indep["tau_xy"] - exact_c_xy)
se_buggy = np.sqrt(fene_raw["std_err_tau_xy"] ** 2 + hook_indep["std_err_tau_xy"] ** 2)

# Detrend smooth startup curvature to measure temporal fluctuation jitter directly:
smooth_trend = (40.0 / 45.0) * exact_c_xy
var_raw_time = float(np.var(fene_raw["tau_xy"][15:] - smooth_trend[15:]))
var_bug_time = float(np.var(tau_buggy[15:] - smooth_trend[15:]))
var_sync_time = float(np.var(fene_sync["tau_xy"][15:] - smooth_trend[15:]))
var_inflation = float(np.mean((se_buggy[1:] / fene_raw["std_err_tau_xy"][1:]) ** 2))
vrf_bug = 1.0 / var_inflation

print(f"Estimator VRF -> same random numbers: {fene_sync['variance_reduction_factor']:.1f}x | independent random numbers: {vrf_bug:.3f}x ({var_inflation:.2f} times the variance)")
print(f"Detrended fluctuation variance -> raw: {var_raw_time:.3e}, independent random numbers: {var_bug_time:.3e}, control variate: {var_sync_time:.3e}")
assert 0.35 < vrf_bug < 0.65 and var_inflation > 1.80
assert fene_sync["variance_reduction_factor"] > 15.0 and var_sync_time < 0.15 * var_raw_time

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(t_bug, tau_buggy, color="#e48066", lw=1.4, alpha=0.85, label="Independent random numbers")
axes[0].plot(t_bug, fene_raw["tau_xy"], color="#4d66b3", lw=1.5, alpha=0.85, label="Without control variate")
axes[0].plot(t_bug, fene_sync["tau_xy"], color="#4d99bf", lw=2.3, label=rf"Control variate ({fene_sync['variance_reduction_factor']:.1f}x reduction)")
axes[0].set_xlabel(r"Dimensionless time $t / \lambda_H$")
axes[0].set_ylabel(r"Shear stress $\tau_{xy}(t)$")
axes[0].set_title(r"Three estimates of the shear stress")
axes[0].legend(fontsize=8)

labels = ["Independent\nrandom numbers", "Without\ncontrol variate", "With\ncontrol variate"]
vrfs = [vrf_bug, 1.0, fene_sync["variance_reduction_factor"]]
axes[1].bar(labels, vrfs, color=["#b82531", "#4d66b3", "#4d99bf"], width=0.5)
axes[1].set_yscale("log")
axes[1].axhline(1.0, color="k", ls=":")
axes[1].set_ylabel("Variance reduction factor (VRF)")
axes[1].set_title(r"Variance reduction factor")
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** For a weight of 1, $\operatorname{Var}(X - Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) - 2\operatorname{Cov}(X, Y)$. With independent random numbers the covariance is zero and the variances add: the variance is 1.9 times that of the simulation alone (a reduction factor of 0.53), at twice the cost. With the same random numbers the variance falls by a factor of 96. The function `simulate_dumbbell_bd` computes the weight as `Cov(raw, cv) / Var(cv)`, which tends to zero when the two simulations are uncorrelated, so the estimator of the package does not increase the variance in that case.''',
        "ex3_problem": r'''Use the control variate (`model="fene"`, `b_ext=80`, `n_trajectories=1000`) to simulate small-amplitude oscillatory shear, $\dot{\gamma}(t) = \gamma_0\omega\cos(\omega t)$ with $\gamma_0 = 0.08$ and $\omega \in \lbrace 0.4, 1.0, 2.5 \rbrace$. Obtain $G'(\omega)$ and $G''(\omega)$ by projecting the stress of the steady cycles on $\sin(\omega t)$ and $\cos(\omega t)$, and compare them with the Maxwell moduli $G _ {\mathrm{eff}}\frac{(\omega\lambda _ {\mathrm{eff}})^2}{1 + (\omega\lambda _ {\mathrm{eff}})^2}$ and $G _ {\mathrm{eff}}\frac{\omega\lambda _ {\mathrm{eff}}}{1 + (\omega\lambda _ {\mathrm{eff}})^2}$ of a Hookean dumbbell with effective constants.''',
        "ex3_code": r'''heading("Exercise 3: storage and loss moduli from oscillatory shear with a control variate")

gam0 = 0.08
b_saos = 80.0
freqs = np.array([0.4, 1.0, 2.5])
gp_cv, gpp_cv, gp_raw, gpp_raw = [], [], [], []

for om in freqs:
    period = 2.0 * math.pi / float(om)
    t_osc = np.linspace(0.0, 3.0 * period, 121)
    L_osc_fn = lambda tv, w=float(om): np.array([[0.0, gam0 * w * math.cos(w * tv), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    res_cv = brownian_chains.simulate_dumbbell_bd(L_osc_fn, t_osc, model="fene", b_ext=b_saos, n_trajectories=1000, control_variate=True, seed=51)
    res_rw = brownian_chains.simulate_dumbbell_bd(L_osc_fn, t_osc, model="fene", b_ext=b_saos, n_trajectories=1000, control_variate=False, seed=51)
    # Project final 2 cycles (t >= period) onto gamma0*sin(om*t) [G'] and gamma0*cos(om*t) [G'']:
    t_ss = t_osc[40:]
    s_b = np.sin(om * t_ss)
    c_b = np.cos(om * t_ss)
    gp_cv.append(float(2.0 * trapezoid(res_cv["tau_xy"][40:] * s_b, t_ss) / (2.0 * period * gam0)))
    gpp_cv.append(float(2.0 * trapezoid(res_cv["tau_xy"][40:] * c_b, t_ss) / (2.0 * period * gam0)))
    gp_raw.append(float(2.0 * trapezoid(res_rw["tau_xy"][40:] * s_b, t_ss) / (2.0 * period * gam0)))
    gpp_raw.append(float(2.0 * trapezoid(res_rw["tau_xy"][40:] * c_b, t_ss) / (2.0 * period * gam0)))

# Analytical FENE dumbbell linear viscoelastic limit at b=80: lam_eff = b/(b+5), eta_eff = b/(b+5) -> G_eff = 1:
lam_eff = b_saos / (b_saos + 5.0)
gp_theo = ((freqs * lam_eff) ** 2) / (1.0 + (freqs * lam_eff) ** 2)
gpp_theo = (freqs * lam_eff) / (1.0 + (freqs * lam_eff) ** 2)

err_cv_mod = float(np.max(np.abs(np.array(gp_cv) - gp_theo)) + np.max(np.abs(np.array(gpp_cv) - gpp_theo)))
err_raw_mod = float(np.max(np.abs(np.array(gp_raw) - gp_theo)) + np.max(np.abs(np.array(gpp_raw) - gpp_theo)))
print(f"SAOS moduli error sum |Delta G'| + |Delta G''| -> control variate: {err_cv_mod:.4f} against, without it, {err_raw_mod:.4f}")
assert err_cv_mod < 0.06
assert err_cv_mod < 0.45 * err_raw_mod

om_fine = np.logspace(-0.6, 0.6, 100)
fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.loglog(om_fine, ((om_fine * lam_eff) ** 2) / (1.0 + (om_fine * lam_eff) ** 2), "-", color="#4d66b3", lw=2.0, label=r"Analytical $G'(\omega)$")
ax.loglog(om_fine, (om_fine * lam_eff) / (1.0 + (om_fine * lam_eff) ** 2), "-", color="#b82531", lw=2.0, label=r"Analytical $G''(\omega)$")
ax.loglog(freqs, gp_cv, "o", color="#4d66b3", ms=6.5, label=r"With control variate, $G'(\omega)$ ($\gamma_0=0.08$)")
ax.loglog(freqs, gpp_cv, "s", color="#b82531", ms=6.5, label=r"With control variate, $G''(\omega)$ ($\gamma_0=0.08$)")
ax.loglog(freqs, np.abs(gp_raw), "x", color="#4d66b3", ms=7, mew=1.8, label=r"Without control variate, $|G'|$")
ax.set_xlabel(r"Dimensionless frequency $\omega\lambda_H$")
ax.set_ylabel(r"Dynamic moduli $G', G'' / (n_p k_B T)$")
ax.set_title(r"Storage and loss moduli from oscillatory shear")
ax.legend(fontsize=8)
log_ticks(ax, "x", [0.3, 0.5, 1, 2, 4])
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** At a strain amplitude of 0.08 the shear stress is small compared with its statistical error, and the moduli from the simulation alone scatter around the Maxwell curves. With the control variate the summed error of $G'$ and $G''$ over the three frequencies is 0.029, against 0.217 without it. The same idea, one set of random numbers shared by two calculations, is used by the Brownian configuration fields of Lecture 12, where the random numbers are shared by all positions in the flow.''',
    },
    {
        "num": r'''05''',
        "slug": r'''05_rouse_zimm_chains_hydrodynamic_interaction''',
        "title": r'''5. Rouse and Zimm chains with Rotne–Prager–Yamakawa hydrodynamic interactions''',
        "hook": r'''A polymer molecule has many relaxation times. Rouse (1953) modelled it as beads joined by springs, each bead with its own friction; the longest relaxation time then grows as $N^2$ with the number of beads. In a dilute solution the motion of one bead also moves the solvent around the other beads (hydrodynamic interaction). Zimm (1956) included this effect in a pre-averaged form and found a longest relaxation time that grows as $N^{3/2}$.

A simulation with hydrodynamic interaction needs a square root of the mobility matrix of the beads. With the Oseen tensor, which treats the beads as points, this matrix is not positive definite when two beads are closer than 1.5 radii, and the square root does not exist. The Rotne–Prager–Yamakawa tensor is positive definite at all distances. This lecture computes the Rouse and Zimm relaxation times, builds the mobility matrix, and simulates chains in shear.''',
        "objectives": [
            r'''Derive the Rouse relaxation times $\tau_p = [8\sin^2(p\pi / 2N)]^{-1}$ and compare their dependence on $N$ with that of the Zimm relaxation times (`brownian_chains.simulate_rouse_zimm_chain_bd`).''',
            r'''Assemble the $3N \times 3N$ Rotne–Prager–Yamakawa mobility with `brownian_chains.rpy_mobility_tensor`, and check its continuity at $r = 2a$ and its positive eigenvalues.''',
            r'''Show where the Oseen mobility (`oseen_unsafe=True`) loses positive definiteness.''',
            r'''Compute $G'(\omega)$ and $G''(\omega)$ of Rouse and Zimm chains and compare their slopes with the limits $1/2$ and $2/3$.''',
        ],
        "sec1_md": r'''## 1. Relaxation times of Rouse and Zimm chains

A linear polymer is modelled as $N$ beads at the positions $\mathbf{R} _ 1, \dots, \mathbf{R} _ N$, joined by $N - 1$ Hookean springs, in units in which $H = 1$, $k_B T = 1$ and $\zeta = 1$. In the model of Rouse (1953) each bead has its own friction and the beads do not interact through the solvent ($\mathbf{D} _ {ij} = \delta _ {ij}\mathbf{I}$). The motion of the chain then separates into the modes of the $N \times N$ connectivity matrix $\mathbf{A} _ {\mathrm{Rouse}}$, whose non-zero eigenvalues ($p = 1, \dots, N - 1$) are known in closed form:

$$
\mu_p = 4\sin^2\!\left(\frac{p\pi}{2N}\right), \qquad \tau_p^{\mathrm{Rouse}} = \frac{1}{2\mu_p} = \frac{1}{8\sin^2\!\left(\frac{p\pi}{2N}\right)} \underset{p \ll N}{\approx} \frac{N^2}{2\pi^2 p^2}.
$$

In a dilute solution the motion of one bead moves the solvent at the positions of the others. Zimm (1956) introduced the hydrodynamic interaction parameter $h^{\ast} = \frac{\zeta}{\eta_s\sqrt{36\pi^3 k_B T / H}} = \frac{a}{\sqrt{\pi k_B T / H}}$, which is at most about 0.25, and replaced the hydrodynamic interaction tensor by its average at equilibrium. For a Gaussian chain $\langle 1/r _ {ij}\rangle \propto \lvert i - j\rvert^{-1/2}$, which gives the matrix

$$
H_{ij} = \delta_{ij} + (1 - \delta_{ij})\,\frac{\sqrt{2}\,h^{\ast}}{\sqrt{\lvert i - j\rvert}}, \qquad \tau_p^{\mathrm{Zimm}} = \frac{1}{2 a_p},
$$

where $a_p$ are the non-zero eigenvalues of $\mathbf{H}\mathbf{A} _ {\mathrm{Rouse}}$. The function `simulate_rouse_zimm_chain_bd` returns these relaxation times. For long chains the longest one grows as $\tau_1 \propto N^{3/2}$, against $\tau_1 \propto N^2$ for the Rouse chain. For short chains the difference is small, and the fast modes of the Zimm chain are slower than those of the Rouse chain at the same bead friction.''',
        "demo1_code": r'''heading("Demonstration 1: relaxation times of Rouse and Zimm chains")

N8 = 8
A_rouse = np.zeros((N8, N8), dtype=float)
for i in range(N8):
    if i > 0:
        A_rouse[i, i] += 1.0; A_rouse[i, i - 1] -= 1.0
    if i < N8 - 1:
        A_rouse[i, i] += 1.0; A_rouse[i, i + 1] -= 1.0

evals_A = np.sort(np.linalg.eigvalsh(A_rouse))[1:]  # Drop p=0 center-of-mass translation mode
tau_from_laplacian = 1.0 / (2.0 * evals_A)

rz8_r = brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=8, h_star=0.0, n_steps=1, n_chains=1, use_hi=False)
rz8_z = brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=8, h_star=0.25, n_steps=1, n_chains=1, use_hi=True)
assert np.allclose(tau_from_laplacian, rz8_r["relaxation_modes"], atol=1e-13)

n_beads_sweep = np.array([6, 10, 16, 24, 36])
tau1_rouse_n, tau1_zimm_n = [], []
for nb in n_beads_sweep:
    rr = brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=int(nb), h_star=0.0, n_steps=1, n_chains=1, use_hi=False)
    rz = brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=int(nb), h_star=0.25, n_steps=1, n_chains=1, use_hi=True)
    tau1_rouse_n.append(float(rr["relaxation_modes"][0]))
    tau1_zimm_n.append(float(rz["relaxation_modes"][0]))

exp_rouse = float(np.polyfit(np.log(n_beads_sweep[-3:]), np.log(tau1_rouse_n[-3:]), 1)[0])
exp_zimm = float(np.polyfit(np.log(n_beads_sweep[-3:]), np.log(tau1_zimm_n[-3:]), 1)[0])
print(f"8-bead Laplacian against package Rouse modes max diff: {np.max(np.abs(tau_from_laplacian - rz8_r['relaxation_modes'])):.3e}")
print(f"Exponent of tau_1 ~ N^nu fitted over N = 16, 24, 36 -> Rouse: {exp_rouse:.3f} (limit 2), Zimm: {exp_zimm:.3f} (limit 3/2)")
assert 1.98 < exp_rouse < 2.02
assert 1.45 < exp_zimm < 1.56

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
p_idx = np.arange(1, N8)
axes[0].semilogy(p_idx, rz8_r["relaxation_modes"], "-o", color="#4d66b3", lw=2.0, ms=5.5, label=r"Rouse ($h^{\ast}=0$)")
axes[0].semilogy(p_idx, rz8_z["relaxation_modes"], "-s", color="#4d99bf", lw=2.0, ms=5.5, label=r"Zimm ($h^{\ast}=0.25$)")
axes[0].set_xlabel("Normal mode index $p$")
axes[0].set_ylabel(r"Mode relaxation time $\tau_p$")
axes[0].set_title(r"Relaxation times of an 8-bead chain")
axes[0].legend(fontsize=8.5)

axes[1].loglog(n_beads_sweep, tau1_rouse_n, "-o", color="#4d66b3", lw=2.1, ms=5.5, label=rf"Rouse $\tau_1 \propto N^{{{exp_rouse:.2f}}}$")
axes[1].loglog(n_beads_sweep, tau1_zimm_n, "-s", color="#4d99bf", lw=2.1, ms=5.5, label=rf"Zimm $\tau_1 \propto N^{{{exp_zimm:.2f}}}$")
axes[1].set_xlabel("Chain length $N$ [beads]")
axes[1].set_ylabel(r"Longest relaxation time $\tau_1(N)$")
axes[1].set_title(r"Longest relaxation time against chain length")
axes[1].legend(fontsize=8.5)
log_ticks(axes[1], "x", [6, 10, 16, 24, 36])
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. The Rotne–Prager–Yamakawa mobility and the Oseen mobility

In a simulation with hydrodynamic interaction (Ermak and McCammon, 1978) the random displacements of the beads are correlated: they are $\sqrt{2 k_B T \Delta t}\,\mathbf{B}\,\Delta\mathbf{W}$, where the matrix $\mathbf{B}$ satisfies $\mathbf{D} = \mathbf{B}\mathbf{B}^\top$ and $\mathbf{D}$ is the $3N \times 3N$ mobility matrix. A real matrix $\mathbf{B}$ exists only if $\mathbf{D}$ is positive semi-definite.

The Oseen tensor, $\mathbf{D} _ {ij}^{\mathrm{Oseen}} = \frac{1}{8\pi\eta_s r _ {ij}}(\mathbf{I} + \hat{\mathbf{r}} _ {ij}\hat{\mathbf{r}} _ {ij})$, treats beads of radius $a$ as points. When two beads are closer than $r _ {ij} = 1.5a$, the coupling between them exceeds the mobility $(6\pi\eta_s a)^{-1}$ of a single bead, and the mobility matrix has a negative eigenvalue. Rotne and Prager (1969) and Yamakawa (1970) derived the mobility of two spheres of finite radius $a$:

$$
\mathbf{D}_{ij}^{\mathrm{RPY}} = \frac{1}{6\pi\eta_s a}\begin{cases} \frac{3a}{4r_{ij}}\!\left[\left(1 + \frac{2a^2}{3r_{ij}^2}\right)\mathbf{I} + \left(1 - \frac{2a^2}{r_{ij}^2}\right)\hat{\mathbf{r}}_{ij}\hat{\mathbf{r}}_{ij}\right], & r_{ij} \geq 2a, \\ \left(1 - \frac{9r_{ij}}{32a}\right)\mathbf{I} + \frac{3r_{ij}}{32a}\hat{\mathbf{r}}_{ij}\hat{\mathbf{r}}_{ij}, & r_{ij} < 2a, \end{cases}
$$

This mobility is positive definite at all distances, and it is continuous with a continuous first derivative at $r _ {ij} = 2a$.''',
        "demo2_code": r'''heading("Demonstration 2: the Rotne-Prager-Yamakawa and Oseen mobilities of two beads")

r_over_a = np.linspace(0.08, 4.0, 120)
min_eig_rpy, min_eig_oseen, d_xx_rpy, d_xx_oseen = [], [], [], []
zeta0_inv = 1.0 / (6.0 * math.pi)  # a = 1.0, eta_s = 1.0

for rv in r_over_a:
    pos2 = np.array([[0.0, 0.0, 0.0], [float(rv), 0.0, 0.0]])
    Dr = brownian_chains.rpy_mobility_tensor(pos2, bead_radius_a=1.0, eta_s=1.0, oseen_unsafe=False)
    Do = brownian_chains.rpy_mobility_tensor(pos2, bead_radius_a=1.0, eta_s=1.0, oseen_unsafe=True)
    min_eig_rpy.append(float(np.min(np.linalg.eigvalsh(Dr))) / zeta0_inv)
    min_eig_oseen.append(float(np.min(np.linalg.eigvalsh(Do))) / zeta0_inv)
    d_xx_rpy.append(float(Dr[0, 3]) / zeta0_inv)
    d_xx_oseen.append(float(Do[0, 3]) / zeta0_inv)

D_minus = brownian_chains.rpy_mobility_tensor(np.array([[0.0, 0.0, 0.0], [1.999999, 0.0, 0.0]]), bead_radius_a=1.0)
D_plus = brownian_chains.rpy_mobility_tensor(np.array([[0.0, 0.0, 0.0], [2.000001, 0.0, 0.0]]), bead_radius_a=1.0)
jump_2a = float(np.max(np.abs(D_plus - D_minus))) / zeta0_inv

print(f"Continuity jump across r = 2a: {jump_2a:.3e}")
print(f"Minimum normalized eigenvalue across r/a in [0.08, 4.0] -> RPY: {min(min_eig_rpy):.4f} (> 0), Oseen: {min(min_eig_oseen):.2f} (< 0)")
assert jump_2a < 1e-5
assert min(min_eig_rpy) > 0.0
assert min(min_eig_oseen) < -5.0

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(r_over_a, d_xx_rpy, color="#4d99bf", lw=2.2, label="RPY longitudinal $D_{12,xx} / D_0$")
axes[0].plot(r_over_a, np.clip(d_xx_oseen, 0.0, 3.0), "--", color="#b82531", lw=2.0, label="Oseen tensor, $3a/(2r)$ (above 1 for $r < 1.5a$)")
axes[0].axvline(2.0, color="gray", ls=":", label="Contact, $r = 2a$")
axes[0].axhline(1.0, color="k", lw=1.0, ls="--", label="Single-bead mobility $D_0$")
axes[0].set_xlabel("Normalized separation $r / a$")
axes[0].set_ylabel(r"Normalized pair mobility $D_{12,xx} / D_0$")
axes[0].set_title(r"Pair mobility along the line of centres")
axes[0].legend(fontsize=8)

axes[1].plot(r_over_a, min_eig_rpy, color="#4d99bf", lw=2.2, label=r"RPY $\lambda_{\min} / D_0 > 0$ (positive definite)")
axes[1].plot(r_over_a, np.clip(min_eig_oseen, -2.5, 1.0), "--", color="#b82531", lw=2.0, label=r"Oseen $\lambda_{\min} = 1 - 3a/(2r) < 0$")
axes[1].axhline(0.0, color="k", lw=1.0)
axes[1].axvline(1.5, color="#b82531", ls=":", label="Oseen limit $r = 1.5a$")
axes[1].set_xlabel("Normalized separation $r / a$")
axes[1].set_ylabel(r"Minimum mobility eigenvalue $\lambda_{\min} / D_0$")
axes[1].set_title(r"Smallest eigenvalue of the two-bead mobility")
axes[1].legend(fontsize=8)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. Brownian dynamics of chains in shear, without and with hydrodynamic interaction

The demonstration simulates 60 chains of six beads in shear at the rates 0, 0.5, 1.0 and 1.5, without hydrodynamic interaction (`use_hi=False`) and with the Rotne–Prager–Yamakawa mobility (`use_hi=True, h_star=0.25`). At equilibrium the mean-square radius of gyration and end-to-end distance are the same in both cases: hydrodynamic interaction changes the dynamics and leaves the equilibrium distribution, which depends on the spring potential alone, unchanged. In shear the chains with hydrodynamic interaction stretch less and carry a lower shear stress. The runs last 8 time units (about four times the longest Rouse relaxation time of a 6-bead chain, 1.87) and the averages are taken over the second half.''',
        "demo3_code": r'''heading("Demonstration 3: 6-bead Rouse chains and chains with hydrodynamic interaction in shear")

rates_rz = np.array([0.0, 0.5, 1.0, 1.5])
rg2_r, rg2_z, stress_r, stress_z = [], [], [], []

for sr in rates_rz:
    sim_r = brownian_chains.simulate_rouse_zimm_chain_bd(
        n_beads=6, h_star=0.0, shear_rate=float(sr), n_steps=400, dt=0.02, n_chains=60, use_hi=False, seed=14
    )
    sim_z = brownian_chains.simulate_rouse_zimm_chain_bd(
        n_beads=6, h_star=0.25, shear_rate=float(sr), n_steps=400, dt=0.02, n_chains=60, use_hi=True, seed=14
    )
    assert sim_z["spd_preserved"] and sim_z["min_mobility_eig"] > 0.0
    rg2_r.append(sim_r["rg2_mean"])
    rg2_z.append(sim_z["rg2_mean"])
    stress_r.append(sim_r["intrinsic_stress_xy"])
    stress_z.append(sim_z["intrinsic_stress_xy"])

rg2_eq_exact = (6**2 - 1.0) / (2.0 * 6.0)
eta0_rouse = float(np.sum(sim_r["relaxation_modes"]))      # Rouse: tau_xy = shear rate * sum of relaxation times
print(f"Equilibrium <Rg^2> (rate=0): Rouse={rg2_r[0]:.3f}, Zimm={rg2_z[0]:.3f} (analytical Gaussian = {rg2_eq_exact:.4f})")
print(f"Shear rate = 0.5 stress_xy -> Rouse BD: {stress_r[1]:.2f} (exact steady value {0.5 * eta0_rouse:.2f}), RPY BD: {stress_z[1]:.2f}")
print(f"Shear rate = 1.5 stress_xy -> Rouse BD: {stress_r[-1]:.2f} (exact steady value {1.5 * eta0_rouse:.2f}), RPY BD: {stress_z[-1]:.2f}")
print(f"Shear rate = 1.5 <Rg^2>    -> Rouse BD: {rg2_r[-1]:.2f}, RPY BD: {rg2_z[-1]:.2f}")
assert 2.0 < rg2_r[0] < 4.0 and 2.0 < rg2_z[0] < 4.0
assert stress_z[-1] < stress_r[-1] and rg2_z[-1] < rg2_r[-1]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(rates_rz, stress_r, "-o", color="#4d66b3", lw=2.1, ms=5.5, label=r"Rouse ($h^{\ast}=0$)")
axes[0].plot(rates_rz, stress_z, "-s", color="#4d99bf", lw=2.1, ms=5.5, label=r"With hydrodynamic interaction ($h^{\ast}=0.25$)")
axes[0].set_xlabel(r"Dimensionless shear rate $\dot{\gamma}$")
axes[0].set_ylabel(r"Shear stress $\tau_{xy}$")
axes[0].plot(rates_rz, rates_rz * eta0_rouse, "k:", lw=1.3, label="Rouse, exact steady value")
axes[0].set_title(r"Shear stress")
axes[0].legend(fontsize=8.5)

axes[1].plot(rates_rz, rg2_r, "-o", color="#4d66b3", lw=2.1, ms=5.5, label=r"Rouse $\langle R_g^2 \rangle$")
axes[1].plot(rates_rz, rg2_z, "-s", color="#4d99bf", lw=2.1, ms=5.5, label=r"With hydrodynamic interaction, $\langle R_g^2 \rangle$")
axes[1].axhline(rg2_eq_exact, color="gray", ls=":", label=rf"Equilibrium $(N^2-1)/(2N) = {rg2_eq_exact:.2f}$")
axes[1].set_xlabel(r"Dimensionless shear rate $\dot{\gamma}$")
axes[1].set_ylabel(r"Mean-square gyration radius $\langle R_g^2 \rangle$")
axes[1].set_title(r"Mean-square radius of gyration")
axes[1].legend(fontsize=8.5)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. Dynamic moduli: the slopes 1/2 and 2/3

Each mode contributes a Maxwell element to the moduli, $G'(\omega) = n_c k_B T \sum _ {p=1}^{N-1} \frac{(\omega\tau_p)^2}{1 + (\omega\tau_p)^2}$ and $G''(\omega) = n_c k_B T \sum _ {p=1}^{N-1} \frac{\omega\tau_p}{1 + (\omega\tau_p)^2}$. At frequencies between the inverse of the longest and of the shortest relaxation time ($\tau _ {N-1} \ll \omega^{-1} \ll \tau_1$) the sums give power laws in the limit of long chains:
- Rouse ($h^{\ast} = 0$): $\tau_p \propto p^{-2}$ gives $G'(\omega) \approx G''(\omega) \propto \omega^{1/2}$, with a phase angle of $45^\circ$.
- Zimm ($h^{\ast} > 0$): $\tau_p \propto p^{-3/2}$ gives $G'(\omega)$ and $G''(\omega) \propto \omega^{2/3}$, with a phase angle of $60^\circ$.

A chain of 100 beads is still some way from this limit: the fitted slopes of $G'$ and $G''$ lie on either side of the limiting value, so the demonstration fits the slope of $|G^{\ast}| = \sqrt{G'^2 + G''^2}$.''',
        "demo4_code": r'''heading("Demonstration 4: dynamic moduli of 100-bead Rouse and Zimm chains")

N_long = 100
modes_r = brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=N_long, h_star=0.0, n_steps=1, n_chains=1, use_hi=False)["relaxation_modes"]
modes_z = brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=N_long, h_star=0.25, n_steps=1, n_chains=1, use_hi=True)["relaxation_modes"]

# Exponent of tau_p ~ p^(-nu) over the slowest quarter of the modes
p_fit = np.arange(1, N_long // 4)
nu_rouse = -float(np.polyfit(np.log(p_fit), np.log(modes_r[: p_fit.size]), 1)[0])
nu_zimm = -float(np.polyfit(np.log(p_fit), np.log(modes_z[: p_fit.size]), 1)[0])


def moduli(om, tau):
    wt = om[:, None] * tau[None, :]
    return np.sum(wt**2 / (1.0 + wt**2), axis=1), np.sum(wt / (1.0 + wt**2), axis=1)


om_grid = np.logspace(-4.0, 1.5, 160)
gp_r, gpp_r = moduli(om_grid, modes_r)
gp_z, gpp_z = moduli(om_grid, modes_z)

# Slope of |G*| between the slowest and the fastest relaxation rate
mid_r = (om_grid > 3.0 / modes_r[0]) & (om_grid < 0.3 / modes_r[-1])
mid_z = (om_grid > 3.0 / modes_z[0]) & (om_grid < 0.3 / modes_z[-1])
slope_rouse = float(np.polyfit(np.log(om_grid[mid_r]), np.log(np.hypot(gp_r, gpp_r)[mid_r]), 1)[0])
slope_zimm = float(np.polyfit(np.log(om_grid[mid_z]), np.log(np.hypot(gp_z, gpp_z)[mid_z]), 1)[0])

print(f"Exponent of tau_p ~ p^(-nu), modes 1 to {p_fit[-1]} -> Rouse: {nu_rouse:.3f} (limit 2), Zimm: {nu_zimm:.3f} (limit 3/2)")
print(f"Slope of |G*|(omega) in the intermediate range -> Rouse: {slope_rouse:.3f} (limit 1/2), Zimm: {slope_zimm:.3f} (limit 2/3)")
assert 1.95 < nu_rouse < 2.02 and 1.48 < nu_zimm < 1.58
assert 0.47 < slope_rouse < 0.56 and 0.60 < slope_zimm < 0.72

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].loglog(om_grid, gp_r, "-", color="#4d66b3", lw=2.1, label=r"$G'(\omega)$")
axes[0].loglog(om_grid, gpp_r, "--", color="#4d66b3", lw=1.9, label=r"$G''(\omega)$")
axes[0].loglog(om_grid[mid_r], 4.0 * np.hypot(gp_r, gpp_r)[mid_r][0] * (om_grid[mid_r] / om_grid[mid_r][0]) ** 0.5, "k:", lw=1.8, label=r"Slope $1/2$")
axes[0].set_xlabel(r"Dimensionless frequency $\omega$")
axes[0].set_ylabel(r"Moduli $G', G'' / (n_c k_B T)$")
axes[0].set_title(r"100-bead Rouse chain")
axes[0].legend(fontsize=8, loc="lower right")

axes[1].loglog(om_grid, gp_z, "-", color="#4d99bf", lw=2.1, label=r"$G'(\omega)$")
axes[1].loglog(om_grid, gpp_z, "--", color="#4d99bf", lw=1.9, label=r"$G''(\omega)$")
axes[1].loglog(om_grid[mid_z], 4.0 * np.hypot(gp_z, gpp_z)[mid_z][0] * (om_grid[mid_z] / om_grid[mid_z][0]) ** (2.0 / 3.0), "k:", lw=1.8, label=r"Slope $2/3$")
axes[1].set_xlabel(r"Dimensionless frequency $\omega$")
axes[1].set_ylabel(r"Moduli $G', G'' / (n_c k_B T)$")
axes[1].set_title(r"100-bead Zimm chain")
axes[1].legend(fontsize=8, loc="lower right")
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm

The cell below prints the source of `brownian_chains.rpy_mobility_tensor`. When the mobility $\mathbf{D}(\mathbf{R})$ depends on the configuration, the stochastic differential equation in the Itô form needs the additional drift $k_B T (\nabla _ {\mathbf{R}}\cdot\mathbf{D})\,dt$ for the simulation to sample the Boltzmann distribution. The function `simulate_rouse_zimm_chain_bd` contains no such term, for the reason given below.

### Check against the package

The velocity field of Stokes flow is divergence free, and as a consequence $\sum _ {j=1}^N \frac{\partial D _ {ij,\alpha\beta}^{\mathrm{RPY}}}{\partial R _ {j,\beta}} = 0$, both for $r \geq 2a$ and for overlapping beads, $r < 2a$. The check below verifies this by central differences for a cluster of four beads that contains overlapping and non-overlapping pairs: the divergence of the mobility is zero to $10^{-10}$.''',
        "inside_code": r'''heading("Inside the algorithm: the mobility matrix and its divergence")
print(show_source(brownian_chains.rpy_mobility_tensor))

# 4-bead cluster containing both overlapping (r = 0.85a < 2a) and separated (r > 2a) bead pairs:
pos_cluster = np.array([
    [0.0, 0.0, 0.0],
    [0.75, 0.40, 0.0],   # r_01 = 0.85 < 2a (Yamakawa overlap branch)
    [-0.30, 1.10, 0.20], # r_02 = 1.16 < 2a (overlap)
    [2.60, -0.50, 0.90], # r > 2a (Rotne-Prager far-field branch)
], dtype=float)
a_test = 1.0

D_cluster = brownian_chains.rpy_mobility_tensor(pos_cluster, bead_radius_a=a_test, eta_s=1.0)
evals_cluster = np.linalg.eigvalsh(D_cluster)

# Compute 3N-vector thermal drift div_R(D)_ia = sum_{j, beta} d(D_{ia, jb}) / d(R_{j, beta}) via central FD:
eps_r = 1e-6
div_D = np.zeros(3 * pos_cluster.shape[0], dtype=float)
for j in range(pos_cluster.shape[0]):
    for beta in range(3):
        p_plus = pos_cluster.copy(); p_plus[j, beta] += eps_r
        p_minus = pos_cluster.copy(); p_minus[j, beta] -= eps_r
        dD = (
            brownian_chains.rpy_mobility_tensor(p_plus, bead_radius_a=a_test)
            - brownian_chains.rpy_mobility_tensor(p_minus, bead_radius_a=a_test)
        ) / (2.0 * eps_r)
        div_D += dD[:, 3 * j + beta]

max_div = float(np.max(np.abs(div_D)))
print(f"4-bead mixed-overlap RPY min eigenvalue: {np.min(evals_cluster):.5e} > 0 (positive definite)")
print(f"Max thermal drift |div_R(D_RPY)|       : {max_div:.3e} == 0")
assert float(np.min(evals_cluster)) > 0.0
assert max_div < 1e-10''',
        "check_code": r'''heading("Self-check for the exercises")
atlas_05 = [entry for entry in constants_benchmarks.RHEO_ATLAS_DB if entry["lecture"] == "05"]
assert len(atlas_05) == 2
assert min(min_eig_rpy) > 0.0 and min(min_eig_oseen) < -5.0
assert max_div < 1e-10
print("All checks passed.")''',
        "ex1_problem": r'''Check by sampling Gaussian chains (35 000 chains for each $N$) with $N \in \lbrace 4, 8, 16, 32, 64 \rbrace$ beads that $\langle R _ {ee}^2\rangle _ {\mathrm{eq}} = 3(N - 1)$, $\langle R_g^2\rangle _ {\mathrm{eq}} = \frac{N^2 - 1}{2N}$ and $\langle R _ {ee}^2\rangle / \langle R_g^2\rangle = \frac{6N}{N + 1}$, which tends to 6 for long chains.''',
        "ex1_code": r'''heading("Exercise 1: end-to-end distance and radius of gyration of Gaussian chains")

rng_g = np.random.default_rng(501)
n_vals_g = np.array([4, 8, 16, 32, 64])
ree2_emp, rg2_emp, ratio_emp = [], [], []

for nb in n_vals_g:
    bonds = rng_g.normal(0.0, 1.0, size=(35000, int(nb) - 1, 3))
    pos = np.zeros((35000, int(nb), 3), dtype=float)
    pos[:, 1:, :] = np.cumsum(bonds, axis=1)
    pos -= np.mean(pos, axis=1, keepdims=True)
    ree = float(np.mean(np.sum((pos[:, -1, :] - pos[:, 0, :]) ** 2, axis=1)))
    rg = float(np.mean(np.sum(pos**2, axis=(1, 2)) / nb))
    ree2_emp.append(ree)
    rg2_emp.append(rg)
    ratio_emp.append(ree / rg)

ree2_ex = 3.0 * (n_vals_g - 1.0)
rg2_ex = (n_vals_g**2 - 1.0) / (2.0 * n_vals_g)
ratio_ex = 6.0 * n_vals_g / (n_vals_g + 1.0)

max_rel_err = float(np.max(np.abs(np.array(ratio_emp) - ratio_ex) / ratio_ex))
print(f"Max relative error on <Ree^2>/<Rg^2> across N in [4, 64]: {max_rel_err:.4f}")
print(f"N=4 ratio = {ratio_emp[0]:.3f} (exact 4.800) -> N=64 ratio = {ratio_emp[-1]:.3f} (exact {ratio_ex[-1]:.3f} -> 6.0)")
assert max_rel_err < 1.5e-2

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].loglog(n_vals_g, ree2_ex, "-k", lw=2.0, label=r"Exact $\langle R_{ee}^2\rangle = 3(N-1)$")
axes[0].loglog(n_vals_g, ree2_emp, "o", color="#4d66b3", ms=5.5, label=r"Monte Carlo $\langle R_{ee}^2\rangle$")
axes[0].loglog(n_vals_g, rg2_ex, "--k", lw=2.0, label=r"Exact $\langle R_g^2\rangle = (N^2-1)/(2N)$")
axes[0].loglog(n_vals_g, rg2_emp, "s", color="#4d99bf", ms=5.5, label=r"Monte Carlo $\langle R_g^2\rangle$")
axes[0].set_xlabel("Bead count $N$")
axes[0].set_ylabel("Mean-square size")
axes[0].set_title(r"Mean-square end-to-end distance and radius of gyration")
axes[0].legend(fontsize=8)

axes[1].semilogx(n_vals_g, ratio_ex, "-k", lw=2.0, label=r"Exact $6N / (N + 1)$")
axes[1].semilogx(n_vals_g, ratio_emp, "o", color="#b82531", ms=6, label="Monte Carlo ratio")
axes[1].axhline(6.0, color="gray", ls=":", label="Limit 6")
axes[1].set_xlabel("Bead count $N$")
axes[1].set_ylabel(r"Ratio $\langle R_{ee}^2\rangle / \langle R_g^2\rangle$")
axes[1].set_title(r"Their ratio")
axes[1].legend(fontsize=8.5)
log_ticks(axes[0], "x", [4, 8, 16, 32, 64])
log_ticks(axes[1], "x", [4, 8, 16, 32, 64])
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** For independent Gaussian steps $\langle (\mathbf{R} _ i - \mathbf{R} _ j)^2 \rangle = 3\lvert i - j\rvert$, and the double sum $\frac{1}{2N^2}\sum _ {i,j} 3\lvert i - j\rvert = \frac{N^2 - 1}{2N}$ is the mean-square radius of gyration. The sampled ratio differs from $6N/(N+1)$ by at most 0.5 %: 4.799 against 4.800 for $N = 4$ and 5.922 against 5.908 for $N = 64$. These are equilibrium averages, which depend on the spring potential alone; hydrodynamic interaction changes the dynamics and leaves them unchanged.''',
        "ex2_problem": r'''Compare the Oseen mobility (`oseen_unsafe=True`) with the Rotne–Prager–Yamakawa mobility (`oseen_unsafe=False`) for three beads of radius $a = 1.0$ at the corners of an equilateral triangle of side $s$, $\mathbf{R}(s) = s \times [(0,0,0),\,(1,0,0),\,(0.5, 0.866, 0)]$, for $s$ between 0.20 and 2.50. Count the failures of the Cholesky factorization and plot the smallest eigenvalue against $s/a$.''',
        "ex2_code": r'''heading("Exercise 2: Cholesky factorization of the Oseen and Rotne-Prager-Yamakawa mobilities")

base_tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, math.sqrt(3.0) / 2.0, 0.0]])
s_vals = np.linspace(0.20, 2.50, 47)
chol_ok_rpy, chol_ok_oseen = [], []
eig_min_r3, eig_min_o3 = [], []

for sv in s_vals:
    pts = float(sv) * base_tri
    Dr = brownian_chains.rpy_mobility_tensor(pts, bead_radius_a=1.0, oseen_unsafe=False)
    Do = brownian_chains.rpy_mobility_tensor(pts, bead_radius_a=1.0, oseen_unsafe=True)
    eig_min_r3.append(float(np.min(np.linalg.eigvalsh(Dr))))
    eig_min_o3.append(float(np.min(np.linalg.eigvalsh(Do))))
    try:
        L_r = np.linalg.cholesky(Dr)
        assert np.allclose(L_r @ L_r.T, Dr, atol=1e-13)
        chol_ok_rpy.append(1)
    except np.linalg.LinAlgError:
        chol_ok_rpy.append(0)
    try:
        np.linalg.cholesky(Do)
        chol_ok_oseen.append(1)
    except np.linalg.LinAlgError:
        chol_ok_oseen.append(0)

n_fail_oseen = len(chol_ok_oseen) - sum(chol_ok_oseen)
n_fail_rpy = len(chol_ok_rpy) - sum(chol_ok_rpy)
first_ok_s = float(s_vals[chol_ok_oseen.index(1)])

print(f"Cholesky factorization fails at: Oseen {n_fail_oseen}/47 spacings | RPY {n_fail_rpy}/47 spacings")
print(f"3-bead equilateral Oseen requires s >= {first_ok_s:.2f}a for a positive definite mobility (two beads: 1.5a).")
assert n_fail_rpy == 0
assert n_fail_oseen >= 25
assert 1.75 <= first_ok_s <= 2.05

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].plot(s_vals, eig_min_r3, "-", color="#4d99bf", lw=2.2, label=r"RPY $\lambda_{\min}(\mathbf{D}) > 0$")
axes[0].plot(s_vals, np.clip(eig_min_o3, -0.15, 0.08), "--", color="#b82531", lw=2.0, label=r"Oseen $\lambda_{\min}(\mathbf{D})$")
axes[0].axhline(0.0, color="k", lw=1.0)
axes[0].set_xlabel("Inter-bead spacing $s / a$")
axes[0].set_ylabel(r"Minimum mobility eigenvalue $\lambda_{\min}$")
axes[0].set_title(r"Smallest eigenvalue of the three-bead mobility")
axes[0].legend(fontsize=8)

axes[1].step(s_vals, chol_ok_rpy, where="mid", color="#4d99bf", lw=2.4, label="RPY: factorization succeeds")
axes[1].step(s_vals, chol_ok_oseen, where="mid", ls="--", color="#b82531", lw=2.0, label="Oseen: factorization fails")
axes[1].set_yticks([0, 1], ["fails", "succeeds"])
axes[1].set_xlabel("Inter-bead spacing $s / a$")
axes[1].set_title(r"Outcome of the Cholesky factorization")
axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The Cholesky factorization of the Oseen mobility fails at 34 of the 47 spacings, and that of the Rotne–Prager–Yamakawa mobility at none. For three beads the Oseen mobility is positive definite only for $s \ge 1.90a$, a larger distance than the limit $1.5a$ for two beads. In a simulation of a chain without excluded volume, beads often come closer than this (with $h^{\ast} = 0.25$ the bead radius is $h^{\ast}\sqrt{\pi} \approx 0.44$ in units of the spring length), and a simulation with the Oseen mobility stops at the first such configuration. The Rotne–Prager–Yamakawa form for $r < 2a$ accounts for the overlap of the two spheres and is positive definite at all distances.''',
        "ex3_problem": r'''Write a Brownian dynamics integrator in NumPy for chains with Rotne–Prager–Yamakawa hydrodynamic interaction that generates the correlated random displacements with a Cholesky factor of the diffusion matrix (`np.linalg.cholesky`). Use 6-bead chains with $h^{\ast} = 0.24$, $\dot{\gamma} = 1.0$ and $\Delta t = 0.015$, and compare $\langle R_g^2\rangle$ and the shear stress $\tau _ {xy}$ with `brownian_chains.simulate_rouse_zimm_chain_bd`.''',
        "ex3_code": r'''heading("Exercise 3: a chain integrator with a Cholesky factor of the diffusion matrix")

nb_3, hs_3, sr_3, dt_3, n_steps_3, n_ch_3 = 6, 0.24, 1.0, 0.015, 60, 18
a_3 = hs_3 * math.sqrt(math.pi)
eta_3 = 1.0 / (6.0 * math.pi * a_3)

rng_3 = np.random.default_rng(88)
st0 = rng_3.normal(0.0, 1.0, size=(n_ch_3, nb_3 - 1, 3))
chains_chol = np.zeros((n_ch_3, nb_3, 3), dtype=float)
chains_chol[:, 1:, :] = np.cumsum(st0, axis=1)
chains_chol -= np.mean(chains_chol, axis=1, keepdims=True)

stress_acc = 0.0
n_stat_3 = n_steps_3 // 2
chol_calls = 0

for st_i in range(n_steps_3):
    for c_i in range(n_ch_3):
        R_c = chains_chol[c_i]
        diff = R_c[1:] - R_c[:-1]
        Fb = np.zeros_like(R_c)
        Fb[:-1] += diff
        Fb[1:] -= diff
        if st_i >= n_steps_3 - n_stat_3:
            stress_acc += float(np.sum(diff[:, 0] * diff[:, 1]))
        vf = np.zeros_like(R_c)
        vf[:, 0] = sr_3 * R_c[:, 1]
        D_m = brownian_chains.rpy_mobility_tensor(R_c, bead_radius_a=a_3, eta_s=eta_3, oseen_unsafe=False)
        # Strict Cholesky factorization D = L_c @ L_c.T (faster O(n^3/3) than eigendecomposition):
        L_c = np.linalg.cholesky(D_m)
        chol_calls += 1
        dW = rng_3.normal(0.0, math.sqrt(2.0 * dt_3), size=3 * nb_3)
        disp = (D_m @ Fb.ravel()) * dt_3 + L_c @ dW
        Rn = R_c + vf * dt_3 + disp.reshape(nb_3, 3)
        chains_chol[c_i] = Rn - np.mean(Rn, axis=0, keepdims=True)

rg2_chol = float(np.mean(np.sum(chains_chol**2, axis=(1, 2)) / nb_3))
txy_chol = stress_acc / (n_ch_3 * n_stat_3)

pkg_rz3 = brownian_chains.simulate_rouse_zimm_chain_bd(
    n_beads=nb_3, h_star=hs_3, shear_rate=sr_3, n_steps=n_steps_3, dt=dt_3, n_chains=n_ch_3, use_hi=True, seed=88
)

# Note: L_chol @ dW vs V @ sqrt(Lambda) @ V^T @ dW are two distinct matrix square roots (L L^T == B B^T == D),
# so both generate the same multivariate Gaussian law N(0, 2*dt*D)
rel_rg = abs(rg2_chol - pkg_rz3["rg2_mean"]) / pkg_rz3["rg2_mean"]
rel_tx = abs(txy_chol - pkg_rz3["intrinsic_stress_xy"]) / pkg_rz3["intrinsic_stress_xy"]
print(f"Completed {chol_calls:,d} Cholesky factorizations without failure")
print(f"<Rg^2>: Cholesky={rg2_chol:.3f} against eigh={pkg_rz3['rg2_mean']:.3f} (rel diff={rel_rg:.3f})")
print(f"tau_xy: Cholesky={txy_chol:.3f} against eigh={pkg_rz3['intrinsic_stress_xy']:.3f} (rel diff={rel_tx:.3f})")
assert chol_calls == n_steps_3 * n_ch_3
assert rel_rg < 0.22 and rel_tx < 0.28

# Verify exact covariance identity L_c @ L_c.T == V @ Lambda @ V.T on final configuration:
D_last = brownian_chains.rpy_mobility_tensor(chains_chol[0], bead_radius_a=a_3, eta_s=eta_3)
Lc_last = np.linalg.cholesky(D_last)
ev_l, V_l = np.linalg.eigh(D_last)
B_sym = (V_l * np.sqrt(ev_l)[None, :]) @ V_l.T
cov_err = float(np.linalg.norm(Lc_last @ Lc_last.T - B_sym @ B_sym.T, ord="fro"))
assert cov_err < 1e-12

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
axes[0].imshow(D_last, cmap="josey2024")
axes[0].set_title(r"Mobility matrix of a 6-bead chain")
axes[0].set_xlabel(r"$3N$ coordinate index")
axes[0].set_ylabel(r"$3N$ coordinate index")

axes[1].bar(["Cholesky factor", "Symmetric square root"], [txy_chol, pkg_rz3["intrinsic_stress_xy"]], color=["#4d66b3", "#4d99bf"], width=0.45)
axes[1].set_ylabel(r"Shear stress $\tau_{xy}$")
axes[1].set_title(r"Shear stress with two matrix square roots")
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** Any matrix $\mathbf{B}$ with $\mathbf{B}\mathbf{B}^\top = \mathbf{D}$ gives random displacements with the required covariance, so the Cholesky factor used here and the symmetric square root that the package computes with `eigh` are equivalent, and the Cholesky factor is cheaper to compute. All 1080 factorizations succeed. The two integrators agree to 0.6 % in $\langle R_g^2\rangle$ (3.497 against 3.517) and to 4.7 % in the shear stress (1.243 against 1.304); they use different random numbers, so differences of this size are expected from the statistical error. Lecture 6 compares simulations of this kind with the FENE-P and FENE-CR closures.''',
    },
]
