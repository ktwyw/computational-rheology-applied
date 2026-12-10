"""Text and code of lectures 12 to 17, as plain data for scripts/build_notebooks.py."""

LECTURES_12_17 = [
    {
        "num": r'''12''',
        "slug": r'''12_channel_startup_configuration_fields''',
        "title": r'''12. Start-up of viscoelastic channel flow: the Waters–King solution and Brownian configuration fields''',
        "hook": r'''When a pressure gradient is applied suddenly to a Newtonian fluid at rest in a channel, the centreline velocity rises monotonically to its steady value. In a polymer solution with a large elasticity number, $\mathrm{El} = \lambda\eta_0/(\rho H^2)$, it overshoots the steady value and oscillates before it settles. Waters and King (1970) solved this problem exactly for the Oldroyd-B fluid, and their solution is a demanding test of a time-dependent viscoelastic solver.

The second subject of the lecture is the coupling of a flow calculation to a stochastic simulation of the polymer, without a constitutive equation. If each cell has its own independent ensemble (the CONNFFESSIT approach of Laso and Öttinger, 1993), the statistical error of the stress differs from cell to cell, and its derivative, which enters the momentum equation, is very noisy. The Brownian configuration fields of Hulsen, van Heel and van den Brule (1997) use the same random numbers in all cells, which makes the stress smooth in space.''',
        "objectives": [
            r'''Write the start-up of plane Poiseuille flow in dimensionless form, with the elasticity number $\mathrm{El} = \mathrm{Wi}/\mathrm{Re} = \lambda\eta_0/(\rho H^2)$ and the viscosity ratio $\beta_s = \eta_s/\eta_0$.''',
            r'''Evaluate the Waters–King solution and find when its modes oscillate.''',
            r'''Compare a finite-volume solver of the Oldroyd-B equations with the Waters–King solution.''',
            r'''Compare Brownian configuration fields with independent ensembles, for Hookean and for FENE dumbbells.''',
        ],
        "sec1_md": r'''## 1. Start-up of channel flow and the Waters–King solution

Consider the flow $\mathbf{u} = (u(y,t), 0, 0)$ of an Oldroyd-B fluid in a plane channel, $-H \le y \le H$, which starts from rest ($u(y,0)=0$, $\boldsymbol{\tau} _ p(y,0)=\mathbf{0}$) when the pressure gradient $-\partial p/\partial x = G_p$ is applied:

$$
\rho \frac{\partial u}{\partial t} = G_p + \eta_s \frac{\partial^2 u}{\partial y^2} + \frac{\partial \tau_{p,xy}}{\partial y}, \qquad \tau_{p,xy} + \lambda \frac{\partial \tau_{p,xy}}{\partial t} = \eta_p \frac{\partial u}{\partial y}
$$

In this parallel flow the convective terms of the equation for $\tau _ {p,xy}$ vanish ($u\,\partial_x \tau _ {p,xy} = 0$), so that the problem for the velocity and the shear stress is linear. The normal stress follows from $\tau _ {p,xx} + \lambda \partial_t \tau _ {p,xx} = 2\lambda \tau _ {p,xy}\,\partial_y u$ and is quadratic in the shear rate.

With $y$ scaled by $H$, $u$ by the steady centreline velocity $U_\infty = G_p H^2/(2\eta_0)$, where $\eta_0 = \eta_s + \eta_p$, and $t$ by the viscous time $\tau_\nu = \rho H^2/\eta_0$, the problem contains two dimensionless groups, which do not depend on $G_p$:

$$
\mathrm{El} = \frac{\mathrm{Wi}}{\mathrm{Re}} = \frac{\lambda \eta_0}{\rho H^2}, \qquad \beta_s = \frac{\eta_s}{\eta_0} \in [0, 1]
$$

Waters and King (1970) expanded the difference between the steady and the current velocity in modes that vanish at the walls, $w(y,t) = u_\infty(y) - u(y,t) = \sum _ {n=0}^{\infty} W_n(t)\cos(k_n y)$ with $k_n = (2n+1)\pi/(2H)$. Eliminating $\tau _ {p,xy}$ gives the equation of a damped oscillator for each mode:

$$
\rho\lambda \ddot{W}_n + \left(\rho + \lambda\eta_s k_n^2\right)\dot{W}_n + \eta_0 k_n^2 W_n = 0
$$

A mode oscillates when its discriminant $\Delta_n = (\rho + \lambda\eta_s k_n^2)^2 - 4\rho\lambda\eta_0 k_n^2$ is negative. Shear waves then travel between the walls with a speed of order $\sqrt{G_0/\rho} = \sqrt{\eta_p/(\rho\lambda)}$, and the centreline velocity overshoots its steady value and oscillates with decreasing amplitude.''',
        "demo1_code": r'''heading("Demonstration 1: the Waters-King solution for several elasticity numbers")

y_wk = np.linspace(-1.0, 1.0, 49)
t_wk = np.linspace(0.0, 12.0, 241)
el_cases = [0.0, 0.35, 1.20, 4.00]  # Since rho=1, H=1, eta_0=1 -> El == lam

wk_runs = {}
for lam_v in el_cases:
    wk_runs[lam_v] = constants_benchmarks.waters_king_startup_poiseuille(
        y_wk, t_wk, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.10, eta_p=0.90, lam=lam_v
    )
    uc = wk_runs[lam_v]["u_centerline"]
    u_inf = wk_runs[lam_v]["u_centerline_steady"]
    print(
        f"El = {wk_runs[lam_v]['elasticity_number']:4.2f} | "
        f"peak u(0,t)/U_inf = {np.max(uc)/u_inf:.4f} | "
        f"post-peak min/U_inf = {np.min(uc[np.argmax(uc):])/u_inf:.4f}"
    )

# Compute microchannel Elasticity number of benchmark Boger PIB fluid in H = 1 mm slit:
boger = constants_benchmarks.BENCHMARK_FLUIDS_DB["BOGER_PIB"]
eta0_boger = boger["eta_s_Pas"] + boger["eta_p_Pas"]
el_boger_1mm = boger["lam_s"] * eta0_boger / (boger["rho_kgm3"] * (1.0e-3 ** 2))
print(f"BOGER_PIB at H = 1.0 mm: El = {el_boger_1mm:.1f} (elasticity dominates inertia)")

assert np.max(wk_runs[0.0]["u_centerline"]) <= wk_runs[0.0]["u_centerline_steady"] + 1e-9
assert np.max(wk_runs[1.20]["u_centerline"]) > 1.25 * wk_runs[1.20]["u_centerline_steady"]
assert np.max(wk_runs[4.00]["u_centerline"]) > np.max(wk_runs[1.20]["u_centerline"])
assert el_boger_1mm > 1000.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
colors = ["#5b6570", "#4d3399", "#e48066", "#802e80"]
for lam_v, col in zip(el_cases, colors):
    lbl = r"Newtonian ($\mathrm{El} = 0$)" if lam_v == 0.0 else rf"Oldroyd-B ($\mathrm{{El}} = {lam_v:.2f}$)"
    ls = "--" if lam_v == 0.0 else "-"
    ax1.plot(t_wk, wk_runs[lam_v]["u_centerline"], color=col, lw=2.1, ls=ls, label=lbl)
ax1.axhline(1.0, color="black", lw=1.0, ls=":", label=r"Steady Poiseuille $U_\infty$")
ax1.set_xlabel(r"Dimensionless time $t$ (viscous units $\rho H^2 / \eta_0$)")
ax1.set_ylabel(r"Centreline velocity $u(0, t) / U_\infty$")
ax1.set_title(r"Centreline velocity ($\beta_s = 0.1$)")
ax1.legend(fontsize=8.2)

snap_times = [0.25, 0.75, 1.35, 2.25, 11.5]
for ts in snap_times:
    idx = int(np.argmin(np.abs(t_wk - ts)))
    ax2.plot(wk_runs[1.20]["u_yt"][idx], y_wk, lw=2.0, label=rf"$t = {t_wk[idx]:.2f}$")
ax2.plot(wk_runs[1.20]["u_steady"], y_wk, "k--", lw=1.4, label=r"Exact parabola $u_\infty(y)$")
ax2.set_xlabel(r"Axial velocity $u(y, t)$")
ax2.set_ylabel(r"Position $y / H$")
ax2.set_title(r"Velocity profiles ($\mathrm{El} = 1.2$)")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. A finite-volume solver on a staggered grid

Demonstration 1 shows how elasticity changes the start-up of the flow. At $\mathrm{El}=0$ the velocity obeys a diffusion equation, and the centreline velocity cannot exceed its steady value, $u(0,t) \leq U_\infty$. For $\mathrm{El} \gtrsim 0.35$ at $\beta_s = 0.10$ the equations behave as a damped wave equation, and the velocity overshoots the steady profile before it settles.

The function `viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup` solves the same problem numerically, also for models that are not linear, on a staggered grid, which avoids a decoupling of velocity and stress between neighbouring points:
- The velocity $u_j^n$ is stored at the $N_y + 1$ cell faces $y_j = -H + j\Delta y$, with $u_0 = u _ {N_y} = 0$ at the walls.
- The polymer stresses $(\tau _ {xy}, \tau _ {xx}, \tau _ {yy}) _ {j+1/2}^n$ are stored at the $N_y$ cell centres. The velocity gradient $\dot{\gamma} _ {j+1/2} = (u _ {j+1} - u_j)/\Delta y$ and the derivative of the stress $(\partial_y \tau _ {xy}) _ j = (\tau _ {xy,j+1/2} - \tau _ {xy,j-1/2})/\Delta y$ are then central differences of second order.
- The solvent term $\eta_s \partial _ {yy} u^{n+1}$ is implicit and is inverted with the discrete sine transform, which removes the restriction $\Delta t \lesssim \rho \Delta y^2 / \eta_s$ of an explicit scheme.''',
        "demo2_code": r'''heading("Demonstration 2: the finite-volume solver against the Waters-King solution")

pde_run = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(
    ny=40, t_end=6.5, dt=0.006, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.20, eta_p=0.80, lam=1.0, method="oldroyd_b_pde"
)
wk_oracle = constants_benchmarks.waters_king_startup_poiseuille(
    pde_run["y_nodes"], pde_run["t"], dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.20, eta_p=0.80, lam=1.0
)

rel_l2_u = float(np.linalg.norm(pde_run["u_centerline_hist"] - wk_oracle["u_centerline"]) / np.linalg.norm(wk_oracle["u_centerline"]))
y_c = pde_run["y_cells"]
# Steady analytical shear rate du/dy = -(G_p / eta_0) * y = -2*y -> tau_p,xy = -eta_p * 2 * y, N1 = 2 * eta_p * lam * (2*y)^2:
tau_xy_exact = -0.80 * 2.0 * y_c
n1_exact = 2.0 * 0.80 * 1.0 * ((-2.0 * y_c) ** 2)
err_tau = float(np.max(np.abs(pde_run["tau_xy_final"] - tau_xy_exact)))
err_n1 = float(np.max(np.abs(pde_run["N1_final"] - n1_exact)))

print(f"Transient centreline relative L2 error against Waters-King : {rel_l2_u:.5f}")
print(f"Final polymer shear stress max error |tau_xy - exact|  : {err_tau:.5f}")
print(f"Final normal stress difference max error |N1 - exact|  : {err_n1:.5f}")

assert rel_l2_u < 0.015
assert err_tau < 0.05
assert err_n1 < 0.25

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.plot(wk_oracle["t"], wk_oracle["u_centerline"], color="#1f2933", lw=2.3, label="Waters and King (1970) exact")
ax1.plot(pde_run["t"][::25], pde_run["u_centerline_hist"][::25], "o", ms=4.5, color="#b82531", label=r"Finite-volume solver ($N_y = 40$)")
ax1.set_xlabel(r"Time $t$ [s]")
ax1.set_ylabel(r"Centreline velocity $u(0, t)$")
ax1.set_title(r"Centreline velocity")
ax1.legend(fontsize=8.3)

ax2.plot(y_c, tau_xy_exact, "k--", lw=1.6, label=r"Exact steady $\tau_{p,xy}(y)$")
ax2.plot(y_c[::2], pde_run["tau_xy_final"][::2], "s", ms=4.2, color="#4d3399", label=r"FVM $\tau_{p,xy}(y, t=6.5)$")
ax2.plot(y_c, n1_exact, color="#5b6570", ls=":", lw=1.8, label=r"Exact steady $N_1(y) = 2\eta_p\lambda\dot{\gamma}^2$")
ax2.plot(y_c[::2], pde_run["N1_final"][::2], "^", ms=4.5, color="#e48066", label=r"FVM $N_1(y, t=6.5)$")
ax2.set_xlabel(r"Position $y / H$")
ax2.set_ylabel("Polymer stress components")
ax2.set_title(r"Polymer stresses at $t = 6.5$")
ax2.legend(fontsize=7.9)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. Coupling to stochastic simulations: configuration fields and independent ensembles

For models such as the FENE dumbbell no exact constitutive equation exists, and a closure such as FENE-P introduces errors in fast start-up flows (Lecture 6). A micro–macro method avoids the constitutive equation: it simulates $N_f$ connector vectors in each cell of the flow calculation and passes the Kramers stress $\boldsymbol{\tau} _ p = G_0(\langle \mathbf{Q}\otimes\mathbf{F}(\mathbf{Q})\rangle - \mathbf{I})$ to the momentum equation. There are two ways to choose the random numbers:

1. Independent ensembles (CONNFFESSIT; Laso and Öttinger, 1993). Each cell $j$ has its own ensemble with its own random increments $d\mathbf{W} _ {j,k}(t)$. The statistical errors of neighbouring cells, $\delta\tau _ {xy,j} \sim N_f^{-1/2}$, are then uncorrelated, and the error of the derivative $\partial_y \tau _ {xy} \approx (\tau _ {xy,j+1} - \tau _ {xy,j})/\Delta y$ is of order $N_f^{-1/2}/\Delta y$, which grows as the grid is refined.
2. Brownian configuration fields (Hulsen, van Heel and van den Brule, 1997). The ensemble consists of $N_f$ fields $\mathbf{Q} _ k(y, t)$, each uniform in $y$ at the start and each driven by a random increment $d\mathbf{W} _ k(t)$ that is the same at all positions ($\partial_y d\mathbf{W} _ k = \mathbf{0}$):

$$
d\mathbf{Q}_k(y, t) = \left[\mathbf{L}(y, t)\mathbf{Q}_k(y, t) - \frac{1}{2\lambda}\mathbf{F}\!\big(\mathbf{Q}_k(y,t)\big)\right]dt + \frac{1}{\sqrt{\lambda}}\,d\mathbf{W}_k(t)
$$

Because neighbouring cells receive the same random increment, a field $\mathbf{Q} _ k(y,t)$ varies in space only through the velocity gradient $\partial_y u(y,t)$, which is smooth. The noise of the derivative of the stress is smaller by more than a factor of ten.''',
        "demo3_code": r'''heading("Demonstration 3: configuration fields against independent ensembles of the same size")

common_kw = dict(ny=32, t_end=3.5, dt=0.005, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.25, eta_p=0.75, lam=0.80)
ref_pde = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(**common_kw, method="oldroyd_b_pde")
bcf_hk = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(**common_kw, method="bcf_hookean", n_fields=450, seed=21)
con_hk = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(**common_kw, method="connffessit_hookean", n_fields=450, seed=21)

rough_ratio = con_hk["spatial_stress_roughness"] / max(bcf_hk["spatial_stress_roughness"], 1e-12)
err_bcf = float(np.linalg.norm(bcf_hk["u_centerline_hist"] - ref_pde["u_centerline_hist"]) / np.linalg.norm(ref_pde["u_centerline_hist"]))

print(f"BCF Hookean centreline error against exact PDE     : {err_bcf:.4f}")
print(f"BCF spatial stress curvature roughness ||d2tau||: {bcf_hk['spatial_stress_roughness']:.4f}")
print(f"CONNFFESSIT spatial stress roughness ||d2tau||  : {con_hk['spatial_stress_roughness']:.4f}")
print(f"Roughness suppression factor (CONNFFESSIT / BCF): {rough_ratio:.1f}x")

assert err_bcf < 0.06
assert rough_ratio > 10.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.plot(ref_pde["t"], ref_pde["u_centerline_hist"], "k-", lw=2.3, label="Exact Oldroyd-B PDE")
ax1.plot(con_hk["t"], con_hk["u_centerline_hist"], color="#e48066", lw=1.3, alpha=0.85, label=r"Independent ensembles ($N_f = 450$)")
ax1.plot(bcf_hk["t"][::18], bcf_hk["u_centerline_hist"][::18], "o", ms=4.3, color="#4d66b3", label=r"Configuration fields ($N_f = 450$)")
ax1.set_xlabel(r"Time $t$ [s]")
ax1.set_ylabel(r"Centreline velocity $u(0, t)$")
ax1.set_title(r"Centreline velocity")
ax1.legend(fontsize=8.0)

ax2.plot(con_hk["y_cells"], con_hk["tau_xy_final"], color="#e48066", lw=1.5, marker="x", ms=4.2, label=f"Independent ensembles (roughness = {con_hk['spatial_stress_roughness']:.1f})")
ax2.plot(bcf_hk["y_cells"], bcf_hk["tau_xy_final"], color="#4d66b3", lw=2.3, label=f"Configuration fields (roughness = {bcf_hk['spatial_stress_roughness']:.2f})")
ax2.plot(ref_pde["y_cells"], ref_pde["tau_xy_final"], "k--", lw=1.4, label="Exact Oldroyd-B PDE")
ax2.set_xlabel(r"Position $y / H$")
ax2.set_ylabel(r"Polymer shear stress $\tau_{p,xy}(y, t_{\mathrm{end}})$")
ax2.set_title(r"Polymer shear stress across the channel")
ax2.legend(fontsize=7.9)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. Start-up with FENE configuration fields

For Hookean dumbbells the configuration fields reproduce the Oldroyd-B model, for which a constitutive equation exists. The method becomes useful when the linear spring is replaced by the FENE spring, $\mathbf{F}(\mathbf{Q}) = \mathbf{Q}/(1 - \lVert\mathbf{Q}\rVert^2/b)$ (implemented here for shear-plane connector fields $\mathbf{Q} = (Q_x, Q_y)$). The fields are then advanced with the semi-implicit step of Lecture 3 (`brownian_chains.solve_fene_cubic_radial`), which keeps $\lVert\mathbf{Q} _ k\rVert < \sqrt{b}$ for any time step.

With a large pressure gradient ($G_p = 3.2$) the shear rate at the walls exceeds $\lambda^{-1}$:
- Near the walls the finite extensibility limits the stretch of the dumbbells, and the polymer viscosity is lower than at rest, $\eta_p(\dot{\gamma}) < \eta _ {p,0}$.
- With less resistance at the walls, the steady velocity in the centre is higher than for the Oldroyd-B fluid, and the overshoot is smaller. No closure approximation is involved.''',
        "demo4_code": r'''heading("Demonstration 4: FENE configuration fields for several values of b")

fene_kw = dict(ny=24, t_end=3.2, dt=0.006, dpdx_neg=3.2, H_half=1.0, rho=1.0, eta_s=0.25, eta_p=0.75, lam=0.80, n_fields=160, seed=19)
bcf_inf = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(**fene_kw, method="bcf_hookean")
b_list = [12.0, 30.0, 100.0]
fene_runs = {b_v: viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(**fene_kw, method="bcf_fene", b_fene=b_v) for b_v in b_list}

print(f"Hookean BCF (b -> inf) : u_c(t_end) = {bcf_inf['u_centerline_hist'][-1]:.4f}, wall |tau_xy| = {abs(bcf_inf['tau_xy_final'][0]):.4f}")
for b_v in b_list:
    r = fene_runs[b_v]
    print(f"FENE BCF (b = {b_v:5.1f})   : u_c(t_end) = {r['u_centerline_hist'][-1]:.4f}, wall |tau_xy| = {abs(r['tau_xy_final'][0]):.4f}")

# Tighter finite extensibility (smaller b) thins polymer shear stress at the wall and boosts centerline speed:
assert fene_runs[12.0]["u_centerline_hist"][-1] > fene_runs[30.0]["u_centerline_hist"][-1] > bcf_inf["u_centerline_hist"][-1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
cols_b = {12.0: "#b82531", 30.0: "#e48066", 100.0: "#4d3399"}
for b_v in b_list:
    ax1.plot(fene_runs[b_v]["t"], fene_runs[b_v]["u_centerline_hist"], color=cols_b[b_v], lw=2.1, label=rf"FENE fields ($b = {b_v:.0f}$)")
ax1.plot(bcf_inf["t"], bcf_inf["u_centerline_hist"], "k--", lw=1.9, label="Hookean fields")
ax1.set_xlabel(r"Time $t$ [s]")
ax1.set_ylabel(r"Centreline velocity $u(0, t)$")
ax1.set_title(r"Centreline velocity")
ax1.legend(fontsize=8.1)

for b_v in b_list:
    ax2.plot(fene_runs[b_v]["u_final"], fene_runs[b_v]["y_nodes"], color=cols_b[b_v], lw=2.1, label=rf"FENE $b = {b_v:.0f}$")
ax2.plot(bcf_inf["u_final"], bcf_inf["y_nodes"], "k--", lw=1.8, label="Hookean limit")
ax2.set_xlabel(r"Velocity $u(y, t_{\mathrm{end}})$")
ax2.set_ylabel(r"Position $y / H$")
ax2.set_title(r"Final velocity profiles")
ax2.legend(fontsize=8.1)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm: the modes of the Waters–King solution

The cell below prints the source of `constants_benchmarks.waters_king_startup_poiseuille` and evaluates the solution independently in NumPy, to check each kind of mode: overdamped ($\Delta_m > 0$), critically damped ($\Delta_m = 0$) and oscillating ($\Delta_m < 0$).

### Check against the package

For each mode $k_m = (2m+1)\pi/(2H)$ the initial amplitude $w_m(0)$ is the Fourier coefficient of the steady profile $u_\infty(y)$. Because the polymer stress is zero at the start, the initial rate of change is $\dot{w} _ m(0) = -(\eta_0 k_m^2/\rho)\,w_m(0)$; the cell checks this with `assert np.allclose(..., atol=1e-13)`. For large $k_m$, and $\eta_s > 0$, $\lambda\eta_s k_m^2 \gg \rho$: the solvent viscosity damps the modes of short wavelength, while the modes of long wavelength oscillate.''',
        "inside_code": r'''heading("Inside the algorithm: the modes of the Waters-King solution")
print(show_source(constants_benchmarks.waters_king_startup_poiseuille))

# Standalone NumPy implementation of Waters & King (1970) planar startup:
y_chk = np.linspace(-1.0, 1.0, 33)
t_chk = np.linspace(0.0, 6.0, 61)
Gp, Hh, rho_v, es, ep, lam_v = 2.4, 1.0, 1.1, 0.15, 0.85, 1.3
eta0 = es + ep
u_inf_chk = (Gp / (2.0 * eta0)) * (Hh**2 - y_chk**2)

m_idx = np.arange(80, dtype=float)
k_m = (2.0 * m_idx + 1.0) * np.pi / (2.0 * Hh)
sgn = np.where((np.arange(80) % 2) == 0, 1.0, -1.0)
w0 = (Gp / eta0) * (2.0 * sgn / (Hh * k_m**3))
v0 = -(eta0 * k_m**2 / rho_v) * w0

a_c = rho_v * lam_v
b_c = rho_v + lam_v * es * (k_m**2)
c_c = eta0 * (k_m**2)
disc = b_c**2 - 4.0 * a_c * c_c
gam = b_c / (2.0 * a_c)

W_mat = np.zeros((t_chk.size, k_m.size))
for j in range(k_m.size):
    if disc[j] < 0.0:
        om = math.sqrt(-disc[j]) / (2.0 * a_c)
        W_mat[:, j] = np.exp(-gam[j] * t_chk) * (w0[j] * np.cos(om * t_chk) + ((v0[j] + gam[j] * w0[j]) / om) * np.sin(om * t_chk))
    else:
        om = math.sqrt(disc[j]) / (2.0 * a_c)
        W_mat[:, j] = 0.5 * ((w0[j] + (v0[j] + gam[j] * w0[j]) / om) * np.exp((-gam[j] + om) * t_chk) + (w0[j] - (v0[j] + gam[j] * w0[j]) / om) * np.exp((-gam[j] - om) * t_chk))

u_standalone = u_inf_chk[None, :] - W_mat @ np.cos(k_m[:, None] * y_chk[None, :])
u_standalone[0, :] = 0.0
u_standalone[:, [0, -1]] = 0.0

lib_wk = constants_benchmarks.waters_king_startup_poiseuille(y_chk, t_chk, dpdx_neg=Gp, H_half=Hh, rho=rho_v, eta_s=es, eta_p=ep, lam=lam_v, n_modes=80)
max_diff = float(np.max(np.abs(u_standalone - lib_wk["u_yt"])))
n_underdamped = int(np.sum(disc < 0.0))
print(f"Number of underdamped viscoelastic Fourier modes (disc < 0): {n_underdamped} / 80")
print(f"Max pointwise discrepancy against package Waters-King          : {max_diff:.3e}")
assert np.allclose(u_standalone, lib_wk["u_yt"], atol=1e-13)''',
        "check_code": r'''heading("Self-check for the exercises")
assert computational_rheology_applied.__version__ == "1.3.0"
assert np.max(wk_runs[4.00]["u_centerline"]) > 1.35 * wk_runs[4.00]["u_centerline_steady"]
assert rel_l2_u < 0.015
assert rough_ratio > 10.0
assert fene_runs[12.0]["u_centerline_hist"][-1] > bcf_inf["u_centerline_hist"][-1]
print("All checks passed.")''',
        "ex1_problem": r'''The lowest mode of the Waters–King solution, with wavenumber $k_0 = \pi/(2H)$, oscillates when $\Delta_0(\mathrm{El}, \beta_s) = (1 + \beta_s \kappa_0 \mathrm{El})^2 - 4\kappa_0 \mathrm{El}$ is negative, where $\kappa_0 = \pi^2/4$. Find the two roots $\mathrm{El} _ \pm^{\ast}(\beta_s)$ of $\Delta_0 = 0$ and plot them for $0.02 < \beta_s < 0.98$. Check with `waters_king_startup_poiseuille` at $\beta_s = 0.20$ that the centreline velocity is monotonic for an elasticity number below $\mathrm{El} _ -^{\ast}$ and exceeds its steady value $U_\infty$ for one between the two roots.''',
        "ex1_code": r'''heading("Exercise 1: the range of elasticity numbers with velocity overshoot")

kappa0 = (math.pi**2) / 4.0
betas = np.linspace(0.02, 0.98, 120)
# Solve beta_s^2 * (kappa0*El)^2 + (2*beta_s - 4)*(kappa0*El) + 1 = 0:
disc_q = (2.0 * betas - 4.0) ** 2 - 4.0 * (betas**2)  # = 16 * (1 - beta_s) > 0 for all beta_s < 1
el_minus = ((4.0 - 2.0 * betas) - 4.0 * np.sqrt(1.0 - betas)) / (2.0 * (betas**2) * kappa0)
el_plus = ((4.0 - 2.0 * betas) + 4.0 * np.sqrt(1.0 - betas)) / (2.0 * (betas**2) * kappa0)

beta_test = 0.20
el_lo_crit = float(((4.0 - 2.0 * beta_test) - 4.0 * math.sqrt(1.0 - beta_test)) / (2.0 * (beta_test**2) * kappa0))
el_hi_crit = float(((4.0 - 2.0 * beta_test) + 4.0 * math.sqrt(1.0 - beta_test)) / (2.0 * (beta_test**2) * kappa0))

y_g = np.linspace(-1.0, 1.0, 33)
t_g = np.linspace(0.0, 14.0, 351)
wk_sub = constants_benchmarks.waters_king_startup_poiseuille(y_g, t_g, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=beta_test, eta_p=1.0 - beta_test, lam=0.70 * el_lo_crit)
wk_mid = constants_benchmarks.waters_king_startup_poiseuille(y_g, t_g, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=beta_test, eta_p=1.0 - beta_test, lam=3.50 * el_lo_crit)

print(f"At beta_s = {beta_test:.2f}: El_-* = {el_lo_crit:.4f}, El_+* = {el_hi_crit:.2f}")
print(f"Subcritical El = {0.70*el_lo_crit:.4f} -> max u(0,t)/U_inf = {np.max(wk_sub['u_centerline']):.5f} (overdamped)")
print(f"Underdamped El = {3.50*el_lo_crit:.4f} -> max u(0,t)/U_inf = {np.max(wk_mid['u_centerline']):.5f} (shear wave overshoot)")

assert np.max(wk_sub["u_centerline"]) <= 1.0 + 1e-6
assert np.max(wk_mid["u_centerline"]) > 1.08

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
ax1.semilogy(betas, el_minus, color="#4d66b3", lw=2.2, label=r"Lower bound $\mathrm{El}_-^{\ast}(\beta_s)$")
ax1.semilogy(betas, el_plus, color="#b82531", lw=2.2, label=r"Upper bound $\mathrm{El}_+^{\ast}(\beta_s)$")
ax1.fill_between(betas, el_minus, el_plus, color="#99cce6", alpha=0.30, label="Oscillating")
ax1.scatter([beta_test, beta_test], [0.70 * el_lo_crit, 3.50 * el_lo_crit], c=["#4d3399", "#b82531"], s=55, zorder=5)
ax1.set_xlabel(r"Solvent viscosity ratio $\beta_s = \eta_s / \eta_0$")
ax1.set_ylabel(r"Elasticity number $\mathrm{El} = \lambda\eta_0/(\rho H^2)$")
ax1.set_title(r"Underdamped range of the first mode")
ax1.legend(fontsize=8.0)

ax2.plot(t_g, wk_sub["u_centerline"], color="#4d3399", lw=2.2, label=rf"Overdamped, $\mathrm{{El}} = {0.70*el_lo_crit:.3f} < \mathrm{{El}}_-^{{\ast}}$")
ax2.plot(t_g, wk_mid["u_centerline"], color="#b82531", lw=2.2, label=rf"Underdamped, $\mathrm{{El}} = {3.50*el_lo_crit:.3f} > \mathrm{{El}}_-^{{\ast}}$")
ax2.axhline(1.0, color="k", ls=":", lw=1.2)
ax2.set_xlabel(r"Time $t$ [s]")
ax2.set_ylabel(r"Centreline velocity $u(0, t) / U_\infty$")
ax2.set_title(r"Centreline velocity at $\beta_s = 0.2$")
ax2.legend(fontsize=8.2)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** For $0 < \beta_s < 1$ the equation $\Delta_0 = 0$ has two positive roots, and the lowest mode oscillates only between them. Below $\mathrm{El} _ -^{\ast}$ the fluid responds almost as a Newtonian fluid; above $\mathrm{El} _ +^{\ast}$ the solvent brings the velocity to its steady profile before the polymer stress has changed. At $\beta_s = 0.20$ the roots are 0.113 and 36.4. The centreline velocity does not exceed its steady value at $\mathrm{El} = 0.079$ and exceeds it by 19 % at $\mathrm{El} = 0.395$. Without solvent ($\beta_s \to 0$) the lower root tends to $1/\pi^2 \approx 0.1013$ and the upper root to infinity.''',
        "ex2_problem": r'''Compare independent ensembles in each cell (the CONNFFESSIT approach) with Brownian configuration fields at a fixed ensemble size $N_f = 180$ on grids of $N_y \in \lbrace 16, 28, 44 \rbrace$ cells (`t_end=2.2, dt=0.006`). Compute the roughness of the stress profile (`spatial_stress_roughness`, the norm of $\partial _ {yy}\tau _ {xy}$) and the root-mean-square error of $\partial_y\tau _ {xy}$, the force that enters the momentum equation, relative to the solution of the Oldroyd-B equation.''',
        "ex2_code": r'''heading("Exercise 2: independent ensembles against configuration fields on finer grids")

ny_grid = [16, 28, 44]
rough_bcf, rough_con, err_div_bcf, err_div_con = [], [], [], []

for ny_v in ny_grid:
    dy_v = 2.0 / ny_v
    kw = dict(ny=ny_v, t_end=2.2, dt=0.006, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.25, eta_p=0.75, lam=0.8)
    r_pde = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(**kw, method="oldroyd_b_pde")
    r_bcf = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(**kw, method="bcf_hookean", n_fields=180, seed=42)
    r_con = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(**kw, method="connffessit_hookean", n_fields=180, seed=42)
    rough_bcf.append(r_bcf["spatial_stress_roughness"])
    rough_con.append(r_con["spatial_stress_roughness"])
    div_pde = np.diff(r_pde["tau_xy_final"]) / dy_v
    div_bcf = np.diff(r_bcf["tau_xy_final"]) / dy_v
    div_con = np.diff(r_con["tau_xy_final"]) / dy_v
    err_div_bcf.append(float(np.sqrt(np.mean((div_bcf - div_pde) ** 2))))
    err_div_con.append(float(np.sqrt(np.mean((div_con - div_pde) ** 2))))
    print(
        f"Ny = {ny_v:2d} | roughness: BCF = {rough_bcf[-1]:6.3f}, CONNFFESSIT = {rough_con[-1]:8.2f} "
        f"| RMSE(dtau/dy): BCF = {err_div_bcf[-1]:.4f}, CONNFFESSIT = {err_div_con[-1]:.4f}"
    )

# Uncorrelated cell noise differentiated grows with Ny in CONNFFESSIT while BCF remains smooth
assert rough_con[-1] > 4.0 * rough_con[0]
assert rough_con[-1] > 200.0 * rough_bcf[-1]
assert err_div_con[-1] > 1.8 * err_div_con[0] and err_div_con[-1] > 3.0 * err_div_bcf[-1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
ax1.semilogy(ny_grid, rough_con, "s-", color="#b82531", lw=2.2, label="Independent ensembles (grows with $N_y$)")
ax1.semilogy(ny_grid, rough_bcf, "o-", color="#4d66b3", lw=2.2, label="Configuration fields (bounded)")
ax1.set_xlabel("Grid cells $N_y$")
ax1.set_ylabel(r"Roughness $\Vert\partial^2\tau_{xy}/\partial y^2\Vert_2$")
ax1.set_title(r"Roughness of the stress profile")
ax1.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

ax2.plot(ny_grid, err_div_con, "s--", color="#b82531", lw=2.1, label="Independent ensembles")
ax2.plot(ny_grid, err_div_bcf, "o-", color="#4d66b3", lw=2.1, label="Configuration fields")
ax2.set_xlabel("Grid cells $N_y$")
ax2.set_ylabel(r"RMS error of $\partial\tau_{xy}/\partial y$")
ax2.set_title(r"Error of the stress gradient")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The momentum equation contains the derivative of the stress. With independent random numbers in each cell, the statistical error of the stress differs from cell to cell, and its derivative grows as the grid is refined: the error of $\partial_y\tau _ {xy}$ rises from 0.61 to 1.40 between 16 and 44 cells, and the roughness from 7.1 to 54. To keep the error constant, the ensemble would have to grow in proportion to $\Delta y^{-2}$. With configuration fields every cell receives the same random numbers, the statistical error is a smooth function of position, and the error of the derivative stays at 0.22 on all three grids.''',
        "ex3_problem": r'''Write a solver in NumPy for start-up of channel flow with Hookean configuration fields: assemble the tridiagonal matrix of the implicit solvent term, and advance $N_f = 400$ fields in antithetic pairs with random increments $d\mathbf{W} _ k$ that are uniform in space. Compare with `solve_1d_channel_viscoelastic_startup`, with which it should agree to rounding error, and with `waters_king_startup_poiseuille`.''',
        "ex3_code": r'''heading("Exercise 3: a configuration-field solver for start-up of channel flow")

ny_s, nf_s = 32, 400
t_end_s, dt_s = 3.6, 0.006
Gp_s, H_s, rho_s, es_s, ep_s, lam_s = 2.0, 1.0, 1.0, 0.25, 0.75, 0.80
dy_s = 2.0 * H_s / ny_s
n_steps_s = int(round(t_end_s / dt_s))
t_arr = np.linspace(0.0, n_steps_s * dt_s, n_steps_s + 1)
G0_s = ep_s / lam_s

# Assemble interior (ny_s - 1) x (ny_s - 1) implicit solvent diffusion matrix I - alpha * D2:
n_i = ny_s - 1
alpha_s = es_s * dt_s / (rho_s * dy_s**2)
A_solv = (1.0 + 2.0 * alpha_s) * np.eye(n_i) - alpha_s * np.eye(n_i, k=1) - alpha_s * np.eye(n_i, k=-1)
A_inv = np.linalg.inv(A_solv)

rng_s = np.random.default_rng(21)
q_half = rng_s.normal(0.0, 1.0, size=(1, nf_s // 2, 2))
Q_f = np.repeat(np.concatenate([q_half, -q_half], axis=1), ny_s, axis=0)
u_s = np.zeros(ny_s + 1)
tau_xy_s = np.zeros(ny_s)
u_c_scratch = np.zeros(n_steps_s + 1)
ds = dt_s / lam_s

for step in range(n_steps_s):
    div_tau = (tau_xy_s[1:] - tau_xy_s[:-1]) / dy_s
    u_s[1:-1] = A_inv @ (u_s[1:-1] + (dt_s / rho_s) * (Gp_s + div_tau))
    gdot_s = (u_s[1:] - u_s[:-1]) / dy_s

    dw_h = rng_s.normal(0.0, math.sqrt(ds), size=(1, nf_s // 2, 2))
    dW_u = np.broadcast_to(np.concatenate([dw_h, -dw_h], axis=1), (ny_s, nf_s, 2))
    Qy_next = (Q_f[:, :, 1] * (1.0 - 0.25 * ds) + dW_u[:, :, 1]) / (1.0 + 0.25 * ds)
    Qx_next = (Q_f[:, :, 0] * (1.0 - 0.25 * ds) + lam_s * gdot_s[:, None] * 0.5 * (Q_f[:, :, 1] + Qy_next) * ds + dW_u[:, :, 0]) / (1.0 + 0.25 * ds)
    Q_f[:, :, 0], Q_f[:, :, 1] = Qx_next, Qy_next
    Qx_c = Qx_next - np.mean(Qx_next, axis=1, keepdims=True)
    Qy_c = Qy_next - np.mean(Qy_next, axis=1, keepdims=True)
    tau_xy_s = G0_s * np.mean(Qx_c * Qy_c, axis=1)
    u_c_scratch[step + 1] = u_s[ny_s // 2]

y_nodes_s = -H_s + np.arange(ny_s + 1) * dy_s
wk_s = constants_benchmarks.waters_king_startup_poiseuille(y_nodes_s, t_arr, dpdx_neg=Gp_s, H_half=H_s, rho=rho_s, eta_s=es_s, eta_p=ep_s, lam=lam_s)
lib_bcf = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=ny_s, t_end=t_end_s, dt=dt_s, dpdx_neg=Gp_s, H_half=H_s, rho=rho_s, eta_s=es_s, eta_p=ep_s, lam=lam_s, method="bcf_hookean", n_fields=nf_s, seed=21)

rel_err_wk = float(np.linalg.norm(u_c_scratch - wk_s["u_centerline"]) / np.linalg.norm(wk_s["u_centerline"]))
rel_err_lib = float(np.linalg.norm(u_c_scratch - lib_bcf["u_centerline_hist"]) / np.linalg.norm(lib_bcf["u_centerline_hist"]))
print(f"This solver against Waters-King solution, relative L2 error : {rel_err_wk:.4f}")
print(f"This solver against the package relative L2 error  : {rel_err_lib:.4e}")

assert rel_err_wk < 0.08
assert rel_err_lib < 1e-12

fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.plot(t_arr, wk_s["u_centerline"], "k-", lw=2.3, label="Waters and King (1970) exact analytical")
ax.plot(t_arr[::16], lib_bcf["u_centerline_hist"][::16], "s", ms=5.0, color="#4d3399", label="Package solver")
ax.plot(t_arr[::16], u_c_scratch[::16], "o", ms=3.4, color="#b82531", label="This solver")
ax.set_xlabel(r"Time $t$ [s]")
ax.set_ylabel(r"Centreline velocity $u(0, t)$")
ax.set_title(r"Centreline velocity")
ax.legend(fontsize=8.2)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** Two choices make the method work. The fields are generated in pairs $(\mathbf{Q} _ k, -\mathbf{Q} _ k)$, which removes the odd moments of the ensemble exactly, and each field receives one random increment $d\mathbf{W} _ k(t)$ for all cells, so that the noise has no spatial derivative. The solver reproduces the result of the package to $1.1\times10^{-14}$, and with 400 fields it differs from the Waters–King solution by 5.2 % in the $L_2$ norm. No constitutive equation is used.''',
    },
    {
        "num": r'''13''',
        "slug": r'''13_devss_g_two_dimensional_solver''',
        "title": r'''13. DEVSS-G stabilization and a coupled two-dimensional log-conformation solver''',
        "hook": r'''The log-conformation formulation of Lecture 2 keeps the conformation tensor positive definite in a given velocity field. When the polymer stress is coupled to the momentum equation, a second difficulty appears if the solvent contributes little to the viscosity ($\beta_s = \eta_s/\eta_0 \to 0$): the viscous term $\beta_s \nabla^2\mathbf{u}$, which makes the momentum equation elliptic in the velocity, becomes small, and an iteration that treats the polymer stress explicitly stops converging.

The DEVSS method of Guénette and Fortin (1995) adds a viscous term to the implicit side of the momentum equation and subtracts the same term on the explicit side; in the variant DEVSS-G of Liu, Bornside, Armstrong and Brown (1998) the subtracted term is computed from the velocity gradient. The converged solution is unchanged and the iteration is stabilized. This lecture treats the building blocks of two-dimensional viscoelastic solvers — a cosine-transform Neumann Poisson solver (used both to recover the pressure field and, in Exercise 3, to carry out Chorin's velocity-projection step on a staggered grid), a closed-form $2\times 2$ log-conformation step, and DEVSS-G — and applies the package's streamfunction–biharmonic capacitance solver to creeping and low-$\mathrm{Re}$ cavity flow.''',
        "objectives": [
            r'''Explain why the coupled iteration fails as $\beta_s = \eta_s/\eta_0 \to 0$.''',
            r'''Derive the DEVSS-G terms, with the effective viscosity ratio $\beta _ {\mathrm{eff}} = \beta_s + \alpha _ {\mathrm{devss}}(1-\beta_s)$, and show that they cancel in a converged solution.''',
            r'''Check the cosine-transform Neumann Poisson solver (and Exercise 3's staggered-grid projection step) together with the two-dimensional log-conformation step against exact solutions.''',
            r'''Compute cavity flow at small solvent viscosity ratios using the streamfunction–biharmonic capacitance solver, with $\det\mathbf{C} = \exp(\operatorname{tr}\boldsymbol{\Psi}) > 0$ everywhere.''',
        ],
        "sec1_md": r'''## 1. The Neumann Poisson solver, pressure recovery and projection

With lengths scaled by $L$, velocities by $U$ and stresses with the total viscosity $\eta_0 = \eta_s + \eta_p$, the quasi-steady momentum balance ($\partial\mathbf{u}/\partial t = \mathbf{0}$, appropriate at small $\mathrm{Re}$ while the conformation tensor evolves towards steady state) of two-dimensional viscoelastic flow is

$$
\mathrm{Re}\,\mathbf{u}\cdot\nabla\mathbf{u} = -\nabla p + \beta_s \nabla^2\mathbf{u} + \nabla\cdot\boldsymbol{\tau}_p, \qquad \nabla\cdot\mathbf{u} = 0
$$

with the polymer stress $\boldsymbol{\tau} _ p = \frac{1-\beta_s}{\mathrm{Wi}}(\mathbf{C} - \mathbf{I})$. Both to recover the pressure $p(x,y)$ from the divergence of the momentum equation (as `solve_2d_viscoelastic_cavity` does at the end of its streamfunction iteration) and to project a tentative velocity field onto divergence-free fields on a staggered grid (Chorin, 1968; implemented in Exercise 3), one solves a Poisson problem $-\nabla_h^2 p = f$ with Neumann conditions on a cell-centred grid. The problem has a solution only if $f$ has zero mean, and the solution is fixed by requiring that $p$ has zero mean as well.

The function `viscoelastic_fvm_2d._dct2_poisson_neumann_2d` uses the discrete cosine transform. The cosine modes correspond to an even reflection of the cell values across the four walls, and they are the eigenvectors of the five-point Laplacian with Neumann conditions, with the eigenvalues

$$
\lambda_{k_x, k_y} = \frac{4}{h_x^2}\sin^2\!\left(\frac{\pi k_x}{2 N_x}\right) + \frac{4}{h_y^2}\sin^2\!\left(\frac{\pi k_y}{2 N_y}\right), \qquad (k_x, k_y) \neq (0, 0)
$$

In a primitive-variable projection method (Exercise 3), a tentative velocity field $\mathbf{u}^{\ast}$ is made divergence free by subtracting $\nabla_h \phi$, where $-\nabla_h^2 \phi = -\nabla_h\cdot\mathbf{u}^{\ast}$. The cost of the cosine-transform inversion is of order $N_x N_y \log(N_x N_y)$ operations.''',
        "demo1_code": r'''heading("Demonstration 1: the cosine-transform Neumann Poisson solver")

# 1. Verify exact discrete 5-point Neumann Laplacian inversion to machine precision (~1e-14):
nx_p, ny_p = 32, 32
hx_p, hy_p = 1.0 / nx_p, 1.0 / ny_p
xp = (np.arange(nx_p) + 0.5) * hx_p
yp = (np.arange(ny_p) + 0.5) * hy_p
Xp, Yp = np.meshgrid(xp, yp, indexing="ij")

rhs_raw = np.cos(math.pi * Xp) * np.cos(2.0 * math.pi * Yp) + 0.4 * np.cos(3.0 * math.pi * Xp)
rhs_zm = rhs_raw - float(np.mean(rhs_raw))
p_sol = viscoelastic_fvm_2d._dct2_poisson_neumann_2d(rhs_zm, hx_p, hy_p)

# Apply discrete 5-point zero-flux Neumann Laplacian (ghost cells equal boundary cells -> mode='edge'):
p_pad = np.pad(p_sol, 1, mode="edge")
neg_lap_p = -(
    (p_pad[2:, 1:-1] - 2.0 * p_pad[1:-1, 1:-1] + p_pad[:-2, 1:-1]) / (hx_p**2)
    + (p_pad[1:-1, 2:] - 2.0 * p_pad[1:-1, 1:-1] + p_pad[1:-1, :-2]) / (hy_p**2)
)
alg_err = float(np.max(np.abs(neg_lap_p - rhs_zm)))

# 2. Second-order O(h^2) grid convergence against exact smooth eigenmode p_ex = cos(pi*x)*cos(2*pi*y):
errs_h2 = []
grids = [16, 32, 64]
for ng in grids:
    hg = 1.0 / ng
    xg = (np.arange(ng) + 0.5) * hg
    Xg, Yg = np.meshgrid(xg, xg, indexing="ij")
    p_true = np.cos(math.pi * Xg) * np.cos(2.0 * math.pi * Yg)
    f_true = (5.0 * (math.pi**2)) * p_true
    p_num = viscoelastic_fvm_2d._dct2_poisson_neumann_2d(f_true, hg, hg)
    errs_h2.append(float(np.max(np.abs(p_num - p_true))))

rate_p = math.log(errs_h2[-2] / errs_h2[-1]) / math.log(2.0)
print(f"Discrete 5-point Neumann Poisson residual ||-Lap_h(p) - rhs||_inf : {alg_err:.3e}")
print(f"Grid errors (N=16, 32, 64): {[round(float(e), 6) for e in errs_h2]} -> observed order = {rate_p:.3f}")

assert alg_err < 1e-11
assert abs(float(np.mean(p_sol))) < 1e-14
assert 1.95 < rate_p < 2.05

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
im = ax1.imshow(p_sol.T, extent=[0, 1, 0, 1], origin="lower", cmap="josey2024", aspect="equal")
fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label=r"Zero-mean pressure $p(x, y)$")
ax1.set_xlabel(r"$x$")
ax1.set_ylabel(r"$y$")
ax1.set_title(r"Solution of the Neumann problem")

ax2.loglog(grids, errs_h2, "o-", color="#4d66b3", lw=2.2, ms=6, label=rf"$L_\infty$ error (order = {rate_p:.2f})")
ax2.loglog(grids, [errs_h2[0] * (grids[0] / g) ** 2 for g in grids], "k--", lw=1.5, label=r"Reference slope $\mathcal{O}(h^2)$")
ax2.set_xlabel(r"Grid resolution $N$ ($h = 1/N$)")
ax2.set_ylabel(r"Max norm error $\Vert p_h - p_{\mathrm{exact}}\Vert_\infty$")
ax2.set_title(r"Error against grid size")
ax2.legend(fontsize=8.2)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. The log-conformation step in two dimensions

In a two-dimensional flow the logarithm $\boldsymbol{\Psi}(x,y,t) = \log\mathbf{C}(x,y,t)$ has three independent components, $\Psi _ {xx}$, $\Psi _ {yy}$ and $\Psi _ {xy}$. A call of `np.linalg.eigh` in a Python loop over all cells would be slow. The function `viscoelastic_fvm_2d._log_step_2d_field` uses instead the closed-form eigenvalues and eigenvectors of a symmetric $2\times 2$ matrix, for all cells at once:

$$
\psi_{1,2} = \frac{\Psi_{xx} + \Psi_{yy}}{2} \pm \sqrt{\left(\frac{\Psi_{xx} - \Psi_{yy}}{2}\right)^2 + \Psi_{xy}^2}, \qquad \theta = \frac{1}{2}\operatorname{atan2}\!\left(2\Psi_{xy},\, \Psi_{xx} - \Psi_{yy}\right)
$$

1. The eigenvalues of $\mathbf{C}$ are $\lambda _ {1,2} = e^{\psi _ {1,2}} > 0$, so that $\det\mathbf{C} = \lambda_1\lambda_2 = \exp(\Psi _ {xx} + \Psi _ {yy}) > 0$ in every cell.
2. The velocity gradient $\mathbf{L} = \nabla\mathbf{u}$ is transformed to the principal axes, $\tilde{\mathbf{M}} = \mathbf{R}^\top\mathbf{L}\mathbf{R}$. The off-diagonal term of the commutator of Lecture 2, $[\tilde{\boldsymbol{\Omega}}, \operatorname{diag}(\psi_1, \psi_2)] _ {12} = \frac{\lambda_2 \tilde{m} _ {12} + \lambda_1 \tilde{m} _ {21}}{\lambda_2 - \lambda_1}(\psi_2 - \psi_1)$, is replaced by its limit $\tilde{m} _ {12} + \tilde{m} _ {21}$ when the two eigenvalues are nearly equal.
3. The advection term $(\mathbf{u}\cdot\nabla)\boldsymbol{\Psi}$ is discretized with first-order upwind differences, which do not produce undershoots.''',
        "demo2_code": r'''heading("Demonstration 2: the two-dimensional log-conformation step in plane Poiseuille flow")

nx_ch, ny_ch = 14, 30
hx_c, hy_c = 1.0 / nx_ch, 2.0 / ny_ch  # y in [-1, 1]
yc = -1.0 + (np.arange(ny_ch) + 0.5) * hy_c
u_pois = np.broadcast_to((1.0 - yc**2)[None, :], (nx_ch, ny_ch))  # U_max = 1 -> du/dy = -2*y
v_pois = np.zeros_like(u_pois)
L_xx = np.zeros_like(u_pois)
L_xy = np.broadcast_to((-2.0 * yc)[None, :], (nx_ch, ny_ch))
L_yx = np.zeros_like(u_pois)
L_yy = np.zeros_like(u_pois)

wi_ch, beta_ch = 1.25, 0.30
Psi_xx = np.zeros_like(u_pois)
Psi_yy = np.zeros_like(u_pois)
Psi_xy = np.zeros_like(u_pois)

for _ in range(450):
    Psi_xx, Psi_yy, Psi_xy, C_xx, C_yy, C_xy = viscoelastic_fvm_2d._log_step_2d_field(
        Psi_xx, Psi_yy, Psi_xy, u_pois, v_pois, L_xx, L_xy, L_yx, L_yy, hx_c, hy_c, dt=0.02, wi=wi_ch, periodic_x=True
    )

# One final reconstruction at updated Psi:
_, _, _, C_xx, C_yy, C_xy = viscoelastic_fvm_2d._log_step_2d_field(
    Psi_xx, Psi_yy, Psi_xy, u_pois, v_pois, L_xx, L_xy, L_yx, L_yy, hx_c, hy_c, dt=0.0, wi=wi_ch, periodic_x=True
)
g_mod = (1.0 - beta_ch) / wi_ch
tau_xy_2d = g_mod * C_xy[0, :]
n1_2d = g_mod * (C_xx[0, :] - C_yy[0, :])
det_c_2d = np.exp(Psi_xx + Psi_yy)

# Exact analytical Oldroyd-B steady state in shear gdot(y) = -2*y:
# C_xx = 1 + 2*(wi*gdot)^2, C_yy = 1, C_xy = wi*gdot -> det(C) = 1 + (wi*gdot)^2 > 1.
tau_xy_ex = (1.0 - beta_ch) * (-2.0 * yc)
n1_ex = 2.0 * (1.0 - beta_ch) * wi_ch * ((-2.0 * yc) ** 2)

err_txy = float(np.max(np.abs(tau_xy_2d - tau_xy_ex)))
err_n1_2d = float(np.max(np.abs(n1_2d - n1_ex)))
print(f"2-D log-conformation Poiseuille max |tau_xy - exact| : {err_txy:.3e}")
print(f"2-D log-conformation Poiseuille max |N1 - exact|     : {err_n1_2d:.3e}")
print(f"Minimum conformation determinant min det(C)          : {np.min(det_c_2d):.6f} (> 0)")

assert err_txy < 2e-3
assert err_n1_2d < 5e-2
assert float(np.min(det_c_2d)) >= 1.0 - 1e-6

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))
ax1.plot(yc, tau_xy_ex, "k--", lw=1.8, label=r"Exact antisymmetric $\tau_{xy}(y)$")
ax1.plot(yc, tau_xy_2d, "o", ms=4.5, color="#4d66b3", label=r"2-D log-$\boldsymbol{\Psi}$ $\tau_{xy}(x_0, y)$")
ax1.plot(yc, n1_ex, color="#5b6570", ls=":", lw=2.0, label=r"Exact quadratic $N_1(y)$")
ax1.plot(yc, n1_2d, "^", ms=4.5, color="#b82531", label=r"2-D log-$\boldsymbol{\Psi}$ $N_1(x_0, y)$")
ax1.set_xlabel(r"Transverse coordinate $y / H$")
ax1.set_ylabel("Dimensionless polymer stress")
ax1.set_title(r"Polymer stresses")
ax1.legend(fontsize=8.0)

ax2.plot(yc, 1.0 + (wi_ch * (-2.0 * yc)) ** 2, "k--", lw=1.8, label=r"Exact Oldroyd-B, $\det\mathbf{C} = 1 + (\mathrm{Wi}\,\dot{\gamma})^2$")
ax2.plot(yc, det_c_2d[0, :], "s", ms=4.5, color="#4d3399", label=r"Reconstructed $\exp(\Psi_{xx} + \Psi_{yy})$")
ax2.set_xlabel(r"Transverse coordinate $y / H$")
ax2.set_ylabel(r"Conformation determinant $\det\mathbf{C}$")
ax2.set_title(r"Determinant of $\mathbf{C}$")
ax2.legend(fontsize=8.1)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. DEVSS-G stabilization as $\beta_s \to 0$

The polymer stress is now coupled to the momentum equation. In the simplest iteration the velocity is obtained from $-\beta_s \nabla^2\mathbf{u}^{k+1} + \nabla p^{k+1} = \nabla\cdot\boldsymbol{\tau} _ p^k$, with the polymer stress of the previous iterate. When $\beta_s \ll 1$ the divergence of the polymer stress is divided by a small number, and an error of the stress is amplified by the factor $(1-\beta_s)/\beta_s \gg 1$ in each iteration.

The discrete elastic-viscous split stress method (DEVSS, Guénette and Fortin, 1995; extended to DEVSS-G with a continuous projected velocity gradient $\mathbf{G}$ by Liu, Bornside, Armstrong and Brown, 1998) subtracts the elliptic viscous term $\alpha _ {\mathrm{devss}}(1-\beta_s)\nabla^2\mathbf{u}$ from both sides of the momentum balance, treating the left-hand side implicitly and evaluating the right-hand side from the previous iterate as $-\nabla\cdot[\alpha _ {\mathrm{devss}}(1-\beta_s)(\mathbf{L} + \mathbf{L}^\top)]$:

$$
-\beta_{\mathrm{eff}}\nabla^2\mathbf{u} + \nabla p = \nabla\cdot\Big[\boldsymbol{\tau}_p - \alpha_{\mathrm{devss}}(1-\beta_s)\left(\mathbf{L} + \mathbf{L}^\top\right)\Big] - \mathrm{Re}\,\mathbf{u}\cdot\nabla\mathbf{u}, \qquad \beta_{\mathrm{eff}} = \beta_s + \alpha_{\mathrm{devss}}(1-\beta_s)
$$

The function `solve_2d_viscoelastic_cavity` implements this discrete DEVSS splitting directly in stream-function form (without solving a separate finite-element projection for $\mathbf{G}$). Taking the curl of the momentum equation removes the pressure and leaves, in each iteration, a biharmonic equation $\beta _ {\mathrm{eff}}\nabla^4\psi = \nabla\times\mathbf{f}$ with conditions on $\psi$ and on its normal derivative at the walls. It is solved with the two-dimensional discrete sine transform; the condition on the normal derivative is imposed through a matrix of size $2(N_x+N_y)\times 2(N_x+N_y)$ that relates the vorticity at the walls to the velocity there (a capacitance matrix). As $\beta_s \to 0$, a value of $\alpha _ {\mathrm{devss}}$ between 0.5 and 1 keeps $\beta _ {\mathrm{eff}}$ of order 1.''',
        "demo3_code": r'''heading("Demonstration 3: DEVSS-G at a small solvent viscosity ratio")

# Low-solvent polymer melt/concentrated solution regime: beta_s = 0.01, Wi = 0.40:
alphas = [0.0, 0.35, 0.80]
devss_runs = {}
for al in alphas:
    devss_runs[al] = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(
        nx=18, ny=18, wi=0.40, beta_s=0.01, re=0.01, alpha_devss=al, n_steps=86, dt=0.019
    )
    beff = 0.01 + al * (1.0 - 0.01)
    print(
        f"alpha_devss = {al:4.2f} (beta_eff = {beff:5.3f}) | "
        f"final velocity residual = {devss_runs[al]['residual_hist'][-1]:.3e} | "
        f"detC_min = {devss_runs[al]['detC_min']:.4f}"
    )

# Without stabilization (alpha_devss = 0) at beta_s = 0.01 the iteration oscillates; with alpha_devss = 0.80 it does not
res_unstab = float(devss_runs[0.0]["residual_hist"][-1])
res_stab = float(devss_runs[0.80]["residual_hist"][-1])
gain_factor = res_unstab / max(res_stab, 1e-16)
print(f"Residual reduction from DEVSS-G stabilization (alpha = 0.80 against 0.0): {gain_factor:.1f}x")

assert res_stab < 1e-3
assert gain_factor > 100.0
assert devss_runs[0.80]["detC_min"] > 0.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
cols_d = {0.0: "#b82531", 0.35: "#e48066", 0.80: "#4d66b3"}
for al in alphas:
    lbl = rf"$\alpha = {al:.2f}$ (unstabilized)" if al == 0.0 else rf"DEVSS-G $\alpha = {al:.2f}$"
    ax1.semilogy(devss_runs[al]["residual_hist"], color=cols_d[al], lw=2.0, label=lbl)
ax1.set_xlabel(r"Coupled step $k$")
ax1.set_ylabel(r"Velocity step residual $\|\mathbf{u}^{k+1} - \mathbf{u}^k\|_2$")
ax1.set_title(r"Residual ($\beta_s = 0.01$, $\mathrm{Wi} = 0.4$)")
ax1.legend(fontsize=8.0)

# Compare mid-cavity vertical centerline horizontal velocity u(0.5, y) across alpha_devss:
mid_i = 9
ax2.plot(devss_runs[0.0]["u"][mid_i, :], devss_runs[0.0]["y"], "x--", color="#b82531", lw=1.6, label=r"Unstabilized $\alpha = 0.0$")
ax2.plot(devss_runs[0.35]["u"][mid_i, :], devss_runs[0.35]["y"], "s-", color="#e48066", ms=4.2, lw=1.9, label=r"DEVSS-G $\alpha = 0.35$")
ax2.plot(devss_runs[0.80]["u"][mid_i, :], devss_runs[0.80]["y"], "o-", color="#4d66b3", ms=3.8, lw=2.0, label=r"DEVSS-G $\alpha = 0.80$")
ax2.set_xlabel(r"Horizontal velocity $u(0.5, y)$")
ax2.set_ylabel(r"Vertical coordinate $y / L$")
ax2.set_title(r"Velocity on the vertical midline")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. Cavity flow: stream function, pressure and stretch

With DEVSS-G in the momentum equation and the log-conformation step for the polymer, the solver returns the stream function, the velocity, the pressure, $\boldsymbol{\Psi}$ and $\mathbf{C}$:
- The velocity derived from the stream function, $u = \partial_y\psi$ and $v = -\partial_x\psi$, is divergence free in the interior, and it matches the velocity of the lid, $u _ {\mathrm{lid}}(x) = 16x^2(1-x)^2$.
- The pressure $p(x,y)$ follows from the divergence of the momentum equation, with `_dct2_poisson_neumann_2d`.
- The stretch $\operatorname{tr}\mathbf{C}(x,y)$ is largest in the sheared layer under the lid and is carried towards the downstream corner. The determinant $\det\mathbf{C}(x,y) = \exp(\Psi _ {xx} + \Psi _ {yy})$ is positive in every cell.''',
        "demo4_code": r'''heading("Demonstration 4: cavity flow at Wi = 0.90")

cav2d = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(
    nx=25, ny=25, wi=0.90, beta_s=0.30, re=0.03, alpha_devss=0.60, n_steps=200, dt=0.007
)
det_field = np.exp(cav2d["Psi_xx"] + cav2d["Psi_yy"])
vx_c, vy_c = cav2d["vortex_center"]

print(f"Primary vortex centre (x_c, y_c)     : ({vx_c:.4f}, {vy_c:.4f})")
print(f"Stream function min psi_min           : {np.min(cav2d['streamfunction']):.5f}")
print(f"Peak conformation trace max tr(C)    : {np.max(cav2d['trC']):.3f}")
print(f"Conformation determinant range       : [{np.min(det_field):.4f}, {np.max(det_field):.4f}]")

assert cav2d["detC_min"] > 0.5
assert float(np.max(cav2d["trC"])) > 3.0
assert float(np.min(cav2d["streamfunction"])) < -0.02

Xc, Yc = np.meshgrid(cav2d["x"], cav2d["y"], indexing="xy")
fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))
axes = axes.ravel()

im0 = axes[0].contourf(Xc, Yc, cav2d["streamfunction"].T, levels=14, cmap="josey2024_r")
axes[0].contour(Xc, Yc, cav2d["streamfunction"].T, levels=10, colors="black", linewidths=0.6, alpha=0.5)
axes[0].plot(vx_c, vy_c, "ro", ms=6, label=f"Vortex centre ({vx_c:.2f}, {vy_c:.2f})")
fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
axes[0].set_title(r"Stream function")
axes[0].set_xlabel(r"$x / L$"); axes[0].set_ylabel(r"$y / L$"); axes[0].legend(fontsize=7.8, loc="lower left")

im1 = axes[1].imshow(cav2d["trC"].T, extent=[0, 1, 0, 1], origin="lower", cmap="josey2024", aspect="equal")
fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
axes[1].set_title(r"Trace of $\mathbf{C}$")
axes[1].set_xlabel(r"$x / L$"); axes[1].set_ylabel(r"$y / L$")

im2 = axes[2].imshow(cav2d["p"].T, extent=[0, 1, 0, 1], origin="lower", cmap="josey2024", aspect="equal")
fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
axes[2].set_title(r"Pressure")
axes[2].set_xlabel(r"$x / L$"); axes[2].set_ylabel(r"$y / L$")

# Fourth panel: the residual of the coupled iteration
axes[3].semilogy(np.arange(1, len(cav2d["residual_hist"]) + 1), cav2d["residual_hist"], color="#4d66b3", lw=1.8)
axes[3].set_xlabel(r"Coupled step $k$")
axes[3].set_ylabel("Residual of the velocity update")
axes[3].set_title(r"Change of the velocity per step")
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm: the $2\times 2$ log-conformation step

The cell below prints the source of `viscoelastic_fvm_2d._log_step_2d_field` and compares its closed-form decomposition with the general functions `tensors_kinematics.log_conformation_decompose` and `exp_conformation`, applied cell by cell, on a grid on which the deformation varies in space.

### Check against the package

A symmetric $2\times 2$ matrix

$$\boldsymbol{\Psi} = \begin{pmatrix}\Psi_{xx} & \Psi_{xy}\\ \Psi_{xy} & \Psi_{yy}\end{pmatrix}$$

has the eigenvalues $\frac{1}{2}(\Psi _ {xx}+\Psi _ {yy}) \pm \sqrt{(\frac{\Psi _ {xx}-\Psi _ {yy}}{2})^2 + \Psi _ {xy}^2}$, and its principal axes are at the angle $\theta = \frac{1}{2}\operatorname{atan2}(2\Psi _ {xy}, \Psi _ {xx}-\Psi _ {yy})$. The grid of the check includes the point $\boldsymbol{\Psi} = \mathbf{0}$, where the two eigenvalues are equal. The two implementations agree to rounding error ($< 10^{-12}$).''',
        "inside_code": r'''heading("Inside the algorithm: the 2 x 2 log-conformation step against a cell-by-cell reference")
print(show_source(viscoelastic_fvm_2d._log_step_2d_field))

rng_k = np.random.default_rng(7)
nx_k, ny_k = 6, 6
Psi_xx_k = rng_k.uniform(-0.6, 0.9, size=(nx_k, ny_k))
Psi_yy_k = rng_k.uniform(-0.6, 0.9, size=(nx_k, ny_k))
Psi_xy_k = rng_k.uniform(-0.5, 0.5, size=(nx_k, ny_k))
# Force cell (0, 0) to exact isotropic equilibrium Psi == 0 to verify zero-gap branch:
Psi_xx_k[0, 0] = Psi_yy_k[0, 0] = Psi_xy_k[0, 0] = 0.0

L_xx_k = rng_k.uniform(-0.8, 0.8, size=(nx_k, ny_k))
L_yy_k = -L_xx_k
L_xy_k = rng_k.uniform(-1.5, 1.5, size=(nx_k, ny_k))
L_yx_k = rng_k.uniform(-0.5, 0.5, size=(nx_k, ny_k))
zero_u = np.zeros((nx_k, ny_k))
dt_k, wi_k = 0.01, 0.8

# Vectorized 2-D field step (with u = v = 0 to isolate local kinematic + Oldroyd-B log source):
Pxx_v, Pyy_v, Pxy_v, Cxx_v, Cyy_v, Cxy_v = viscoelastic_fvm_2d._log_step_2d_field(
    Psi_xx_k, Psi_yy_k, Psi_xy_k, zero_u, zero_u, L_xx_k, L_xy_k, L_yx_k, L_yy_k, 0.1, 0.1, dt_k, wi=wi_k
)

# Cell-by-cell reference using tensors_kinematics.exp_conformation & log_conformation_decompose:
Pxx_ref = np.zeros_like(Psi_xx_k)
Pyy_ref = np.zeros_like(Psi_yy_k)
Pxy_ref = np.zeros_like(Psi_xy_k)
for i in range(nx_k):
    for j in range(ny_k):
        Psi_ij = np.array([[Psi_xx_k[i, j], Psi_xy_k[i, j]], [Psi_xy_k[i, j], Psi_yy_k[i, j]]])
        L_ij = np.array([[L_xx_k[i, j], L_xy_k[i, j]], [L_yx_k[i, j], L_yy_k[i, j]]])
        C_ij = tensors_kinematics.exp_conformation(Psi_ij)
        dec = tensors_kinematics.log_conformation_decompose(C_ij, L_ij)
        ev, R = dec["eigenvalues"], dec["eigenvectors"]
        # Oldroyd-B relaxation -(C - I)/wi mapped to Psi space via -(I - C^-1)/wi,
        # preconditioned in the eigenbasis by the exact Rosenbrock-1 Frechet Jacobian (I - dt * J_rel)^-1:
        psi_ev = np.log(ev)
        rel_psi = -(np.eye(2) - np.linalg.inv(C_ij)) / wi_k
        rhs_eig = R.T @ (dec["dPsi_dt_kinematic"] + rel_psi) @ R
        r1, r2 = 1.0 / (ev[0] * wi_k), 1.0 / (ev[1] * wi_k)
        dpsi = psi_ev[1] - psi_ev[0]
        r12 = (r1 - r2) / dpsi if abs(dpsi) > 1e-6 else 0.5 * (r1 + r2)
        denom = np.array([[1.0 + dt_k * r1, 1.0 + dt_k * r12], [1.0 + dt_k * r12, 1.0 + dt_k * r2]])
        Psi_next = Psi_ij + R @ (dt_k * rhs_eig / denom) @ R.T
        Pxx_ref[i, j], Pyy_ref[i, j], Pxy_ref[i, j] = Psi_next[0, 0], Psi_next[1, 1], Psi_next[0, 1]

max_log_err = float(max(np.max(np.abs(Pxx_v - Pxx_ref)), np.max(np.abs(Pyy_v - Pyy_ref)), np.max(np.abs(Pxy_v - Pxy_ref))))
print(f"Max discrepancy between vectorized 2-D kernel and cell-wise eigh reference: {max_log_err:.3e}")
assert np.allclose(Pxx_v, Pxx_ref, atol=1e-12)
assert np.allclose(Pyy_v, Pyy_ref, atol=1e-12)
assert np.allclose(Pxy_v, Pxy_ref, atol=1e-12)''',
        "check_code": r'''heading("Self-check for the exercises")
assert alg_err < 1e-11
assert err_n1_2d < 5e-2
assert gain_factor > 100.0
assert cav2d["detC_min"] > 0.5
assert max_log_err < 1e-12
print("All checks passed.")''',
        "ex1_problem": r'''Check that the DEVSS-G terms do not change the steady solution. Run `solve_2d_viscoelastic_cavity` with `nx=21, ny=21, wi=0.55, beta_s=0.30, re=0.02, n_steps=200` for $\alpha _ {\mathrm{devss}} \in \lbrace 0.25, 0.55, 0.95 \rbrace$, and compare the velocity fields and the position of the vortex centre.''',
        "ex1_code": r'''heading("Exercise 1: the steady solution for three values of alpha_devss")

al_vals = [0.25, 0.55, 0.95]
runs_inv = {
    al: viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(
        nx=21, ny=21, wi=0.55, beta_s=0.30, re=0.02, alpha_devss=al, n_steps=200, dt=0.007
    )
    for al in al_vals
}

u_ref = runs_inv[0.55]["u"]
vc_ref = runs_inv[0.55]["vortex_center"]
for al in al_vals:
    du_rms = float(np.sqrt(np.mean((runs_inv[al]["u"] - u_ref) ** 2)))
    vc = runs_inv[al]["vortex_center"]
    dvc = abs(vc[0] - vc_ref[0])
    print(f"alpha_devss = {al:.2f} | vortex = ({vc[0]:.4f}, {vc[1]:.4f}) | |dx_c| = {dvc:.3e} | RMSE(u - u_0.55) = {du_rms:.3e}")
    assert dvc < 2e-3
    assert du_rms < 5e-3

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))
for al, mk, col in zip(al_vals, ["o", "s", "^"], ["#4d66b3", "#4d3399", "#b82531"]):
    ax1.plot(runs_inv[al]["u"][10, :], runs_inv[al]["y"], marker=mk, ms=4.2, lw=1.8, color=col, label=rf"$\alpha$ = {al:.2f}")
    ax2.plot(runs_inv[al]["x"], runs_inv[al]["trC"][:, -2], marker=mk, ms=4.2, lw=1.8, color=col, label=rf"$\alpha$ = {al:.2f}")
ax1.set_xlabel(r"Midline velocity $u(0.5, y)$"); ax1.set_ylabel(r"$y / L$")
ax1.set_title(r"Velocity on the vertical midline"); ax1.legend(fontsize=8.2)
ax2.set_xlabel(r"$x / L$"); ax2.set_ylabel(r"Trace $\mathrm{tr}\,\mathbf{C}$ under the lid")
ax2.set_title(r"Trace of $\mathbf{C}$ under the lid"); ax2.legend(fontsize=8.2)
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** DEVSS-G adds $\alpha(1-\beta_s)\nabla^4\psi$ to the implicit side of the stream-function equation and the exact same discrete biharmonic operator applied to $\psi^k$ to the explicit side. At convergence the two cancel identically to machine precision. Across the three values of $\alpha$ after 200 steps, the vortex centre agrees to $4\times 10^{-5}$ and the velocity fields differ by only $2\times 10^{-5}$ in the root-mean-square sense (solely from the small remaining transient over 200 steps). In this respect DEVSS-G differs from an added artificial viscosity, which alters the steady solution.''',
        "ex2_problem": r'''Reduce the solvent viscosity ratio, $\beta_s \in \lbrace 0.50, 0.10, 0.01 \rbrace$, at $\mathrm{Wi} = 0.40$ on a grid of $18 \times 18$ cells (`dt=0.019`), and compare the final residual of the velocity without stabilization (`alpha_devss=0.0`) and with DEVSS-G (`alpha_devss=0.80`).''',
        "ex2_code": r'''heading("Exercise 2: convergence without stabilization as beta_s decreases")

betas_audit = [0.50, 0.10, 0.01]
res_no_devss, res_with_devss = [], []

for bs in betas_audit:
    r0 = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=18, ny=18, wi=0.40, beta_s=bs, re=0.01, alpha_devss=0.0, n_steps=86, dt=0.019)
    r1 = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=18, ny=18, wi=0.40, beta_s=bs, re=0.01, alpha_devss=0.80, n_steps=86, dt=0.019)
    res_no_devss.append(float(r0["residual_hist"][-1]))
    res_with_devss.append(float(r1["residual_hist"][-1]))
    print(f"beta_s = {bs:5.3f} | unstabilized res = {res_no_devss[-1]:.3e} | DEVSS-G (0.80) res = {res_with_devss[-1]:.3e} | detC_min = {r1['detC_min']:.4f}")
    assert r1["detC_min"] > 0.0

assert res_no_devss[-1] > 100.0 * res_with_devss[-1]
assert res_with_devss[-1] < 1e-3

fig, ax = plt.subplots(figsize=(7.2, 4.0))
x_pos = np.arange(len(betas_audit))
ax.bar(x_pos - 0.17, res_no_devss, width=0.34, color="#b82531", label=r"Unstabilized ($\alpha$ = 0.0)")
ax.bar(x_pos + 0.17, res_with_devss, width=0.34, color="#4d66b3", label=r"DEVSS-G stabilized ($\alpha$ = 0.80)")
ax.set_yscale("log")
ax.set_xticks(x_pos, [rf"$\beta_s$ = {b:.2f}" for b in betas_audit])
ax.set_ylabel(r"Final velocity residual $\|u^{k+1} - u^k\|_2$")
ax.set_title(r"Final residual against solvent viscosity ratio")
ax.legend(fontsize=8.3)
plt.show()''',
        "ex2_explain": r'''**Explanation.** For $\beta_s = 0.50$ and $0.10$ both calculations reach a residual around $2.4\text{--}3.2\times 10^{-5}$. At $\beta_s = 0.01$ the calculation without stabilization oscillates and fails to converge (its residual after 86 steps is $6.5\times 10^{-2}$ and growing), while with DEVSS-G the residual is $1.3\times 10^{-4}$, a factor of nearly 490 smaller. The conformation tensor stays positive definite in all cases (the smallest determinant is 1.0002). The log-conformation formulation keeps the tensor admissible; a second measure, here DEVSS-G, is needed to keep the momentum equation well conditioned when the solvent viscosity is small.''',
        "ex3_problem": r'''Write a projection step on a staggered grid ($u$ on vertical faces, $v$ on horizontal faces, the potential $\phi$ at cell centres) with your own Poisson solver based on the discrete cosine transform for Neumann conditions. Check that the divergence after the projection is at the level of rounding error, and compare the Poisson solver with `viscoelastic_fvm_2d._dct2_poisson_neumann_2d`.''',
        "ex3_code": r'''heading("Exercise 3: a cosine-transform Poisson solver and the projection step")

def dct2_neumann_scratch(rhs: np.ndarray, hx: float, hy: float) -> np.ndarray:
    nx, ny = rhs.shape
    f0 = rhs - float(np.mean(rhs))

    def dct1d(a: np.ndarray) -> np.ndarray:
        n = a.shape[0]
        ext = np.concatenate([a, a[::-1, :]], axis=0)
        k = np.arange(n, dtype=float)[:, None]
        return (np.fft.fft(ext, axis=0)[:n, :] * np.exp(-1j * math.pi * k / (2.0 * n))).real

    def idct1d(c: np.ndarray) -> np.ndarray:
        n = c.shape[0]
        k = np.arange(n, dtype=float)[:, None]
        sp = np.zeros((2 * n, c.shape[1]), dtype=complex)
        sp[:n, :] = c * np.exp(1j * math.pi * k / (2.0 * n))
        sp[n + 1 :, :] = np.conj(sp[1:n, :][::-1, :])
        return np.fft.ifft(sp, axis=0)[:n, :].real

    hat = dct1d(dct1d(f0).T).T
    kx = np.arange(nx, dtype=float)[:, None]
    ky = np.arange(ny, dtype=float)[None, :]
    lam = (4.0 / hx**2) * (np.sin(math.pi * kx / (2.0 * nx)) ** 2) + (4.0 / hy**2) * (np.sin(math.pi * ky / (2.0 * ny)) ** 2)
    lam[0, 0] = 1.0
    p_hat = hat / lam
    p_hat[0, 0] = 0.0
    out = idct1d(idct1d(p_hat.T).T)
    return out - float(np.mean(out))

nx_m, ny_m = 32, 32
hm = 1.0 / nx_m
xf = np.linspace(0.0, 1.0, nx_m + 1)
xc = (np.arange(nx_m) + 0.5) * hm

# Tentative velocity u* on (nx+1, ny) vertical faces, v* on (nx, ny+1) horizontal faces (zero normal wall flux):
Xu, Yu = np.meshgrid(xf, xc, indexing="ij")
Xv, Yv = np.meshgrid(xc, xf, indexing="ij")
u_star = np.sin(math.pi * Xu) * np.cos(math.pi * Yu) + 0.6 * np.sin(2.0 * math.pi * Xu) * np.sin(math.pi * Yu)
v_star = -np.cos(math.pi * Xv) * np.sin(math.pi * Yv) + 0.5 * np.sin(math.pi * Xv) * np.sin(2.0 * math.pi * Yv)
u_star[[0, -1], :] = 0.0
v_star[:, [0, -1]] = 0.0

div_before = (u_star[1:, :] - u_star[:-1, :]) / hm + (v_star[:, 1:] - v_star[:, :-1]) / hm
# Solve -Lap_h(phi) = -div_before -> grad(phi) cancels divergent part of (u*, v*):
phi_sc = dct2_neumann_scratch(-div_before, hm, hm)
phi_lib = viscoelastic_fvm_2d._dct2_poisson_neumann_2d(-div_before, hm, hm)

u_proj = u_star.copy()
v_proj = v_star.copy()
u_proj[1:-1, :] -= (phi_sc[1:, :] - phi_sc[:-1, :]) / hm
v_proj[:, 1:-1] -= (phi_sc[:, 1:] - phi_sc[:, :-1]) / hm
div_after = (u_proj[1:, :] - u_proj[:-1, :]) / hm + (v_proj[:, 1:] - v_proj[:, :-1]) / hm

print(f"Max divergence before Chorin projection : {np.max(np.abs(div_before)):.4f}")
print(f"Max divergence after Chorin projection  : {np.max(np.abs(div_after)):.3e}")
print(f"This solver against the package, Poisson : {np.max(np.abs(phi_sc - phi_lib)):.3e}")

assert np.allclose(phi_sc, phi_lib, atol=1e-13)
assert float(np.max(np.abs(div_after))) < 1e-12

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
im_a = ax1.imshow(div_before.T, extent=[0, 1, 0, 1], origin="lower", cmap="josey2024")
fig.colorbar(im_a, ax=ax1, fraction=0.046, pad=0.04)
ax1.set_title(r"Divergence before the projection")
ax1.set_xlabel(r"$x$"); ax1.set_ylabel(r"$y$")

u_cell = 0.5 * (u_proj[:-1, :] + u_proj[1:, :])
v_cell = 0.5 * (v_proj[:, :-1] + v_proj[:, 1:])
Xc_m, Yc_m = np.meshgrid(xc, xc, indexing="xy")
ax2.streamplot(xc, xc, u_cell.T, v_cell.T, color="#4d66b3", density=1.1)
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.set_aspect("equal")
ax2.set_title(r"Velocity after the projection")
ax2.set_xlabel(r"$x$"); ax2.set_ylabel(r"$y$")
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** On the staggered grid, the divergence of the discrete gradient $(\phi _ {i+1,j} - \phi _ {i,j})/h$ is exactly the five-point Laplacian with Neumann conditions, which the cosine transform inverts. One projection therefore removes the divergence to rounding error: it falls from 6.9 to $1.5\times10^{-13}$. The Poisson solver written here and that of the package give identical results.''',
    },
    {
        "num": r'''14''',
        "slug": r'''14_cavity_flow_pakdel_mckinley''',
        "title": r'''14. Viscoelastic cavity flow, constricted channels and the Pakdel–McKinley criterion''',
        "hook": r'''In creeping flow of a Newtonian fluid in a lid-driven cavity the main vortex is centred at $x_c / L = 0.5$, by the symmetry of Stokes flow. Inertia moves it downstream. A polymer solution at negligible Reynolds number moves it upstream, and the shift grows with the Weissenberg number. At higher Weissenberg numbers, flows with curved streamlines become unstable although inertia is negligible.

Both effects come from the tension along curved streamlines. Pakdel and McKinley (1996) combined the curvature of the streamlines and the normal stress into one dimensionless number $\mathcal{M}$, which is large where such an instability is expected. This lecture computes the shift of the vortex, shows why the lid velocity must be regularized at the corners, and evaluates $\mathcal{M}$ in a channel with wavy walls.''',
        "objectives": [
            r'''Explain why a lid that moves at a uniform velocity gives a stress singularity at the corners, and use the regularized velocity $u _ {\mathrm{lid}}(x) = 16x^2(1-x)^2$.''',
            r'''Compute the upstream shift of the vortex centre as the Weissenberg number increases (`re=0.01`).''',
            r'''Define the Pakdel–McKinley number $\mathcal{M}(x,y) = \sqrt{(\lambda\lvert\mathbf{u}\rvert/\mathcal{R})\,(\tau _ {11}/(\eta_0\dot{\gamma}))}$ and evaluate it in a channel with wavy walls.''',
            r'''Map the largest value of $\mathcal{M}$ against the amplitude $\varepsilon$ of the constriction and the Weissenberg number.''',
        ],
        "sec1_md": r'''## 1. Cavity flow and the upstream shift of the vortex

Flow in a square cavity $[0, L]^2$ driven by its lid is a standard test of viscoelastic solvers (Fattal and Kupferman, 2005; Sousa et al., 2016). If the lid moves at a uniform velocity, the shear rate of a Newtonian fluid diverges as $r^{-1}$ at the two upper corners, and the normal stress of an Oldroyd-B fluid, $N_1 \sim \dot{\gamma}^2$, diverges as $r^{-2}$. The singularity is removed by a lid velocity that vanishes smoothly at the corners:

$$
u_{\mathrm{lid}}(x) = 16 \left(\frac{x}{L}\right)^2 \left(1 - \frac{x}{L}\right)^2 U_0, \qquad u_{\mathrm{lid}}(0) = u_{\mathrm{lid}}'(0) = u_{\mathrm{lid}}(L) = u_{\mathrm{lid}}'(L) = 0, \qquad u_{\mathrm{lid}}(L/2) = U_0
$$

At a negligible Reynolds number ($\mathrm{Re} = 0.01$), consider the Weissenberg number $\mathrm{Wi} = \lambda U_0 / L$ increasing from 0 to 1.2:
- The fluid that is carried along the lid from left to right is sheared, and its polymer acquires a tension along the streamlines, $\tau _ {xx} > 0$ ($\operatorname{tr}\mathbf{C} \gg 2$).
- Near the downstream corner the streamlines turn downwards with a radius of curvature $\mathcal{R}$. A tension along a curved streamline acts as a force $\tau _ {11}/\mathcal{R}$ towards the centre of curvature, which resists the turn. The recirculation changes, and the centre of the main vortex moves upstream, to $x_c < 0.5$.''',
        "demo1_code": r'''heading("Demonstration 1: shift of the vortex centre with Weissenberg number (Re = 0.01)")

wi_sweep = [0.0, 0.4, 0.8, 1.2]
cav_sweep = {}
vx_hist, vy_hist, peak_tr = [], [], []

for wi_v in wi_sweep:
    res_c = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(
        nx=25, ny=25, wi=wi_v, beta_s=0.35, re=0.01, alpha_devss=0.55, n_steps=210, dt=0.007, regularized_lid=True
    )
    cav_sweep[wi_v] = res_c
    vx, vy = res_c["vortex_center"]
    vx_hist.append(vx)
    vy_hist.append(vy)
    peak_tr.append(float(np.max(res_c["trC"])))
    print(f"Wi = {wi_v:4.2f} | vortex centre (x_c, y_c) = ({vx:.4f}, {vy:.4f}) | max tr(C) = {peak_tr[-1]:.3f} | detC_min = {res_c['detC_min']:.4f}")

# Creeping Stokes (Wi=0) is symmetric around x_c = 0.50; elasticity shifts x_c monotonically upstream (< 0.50)
assert abs(vx_hist[0] - 0.50) < 0.015
assert vx_hist[-1] < vx_hist[1] < vx_hist[0]
assert peak_tr[-1] > 4.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
l1_v = ax1.plot(wi_sweep, vx_hist, "o-", color="#4d66b3", lw=2.3, ms=6.5, label=r"Vortex centre $x_c / L$")
l0_v = [ax1.axhline(0.50, color="k", ls=":", lw=1.2, label=r"Creeping Stokes symmetry $x_c / L = 0.50$")]
ax1_r = ax1.twinx()
l2_v = ax1_r.plot(wi_sweep, peak_tr, "s--", color="#b82531", lw=2.0, ms=5.5, label=r"Peak lid stretch $\max\mathrm{tr}\,\mathbf{C}$")
ax1_r.set_ylabel(r"Peak conformation trace $\max\mathrm{tr}\,\mathbf{C}$", color="#b82531")
ax1_r.tick_params(axis="y", colors="#b82531")
ax1.set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
ax1.set_ylabel(r"Primary vortex horizontal position $x_c / L$")
ax1.set_title(r"Vortex position and largest stretch")
l_all_v = l1_v + l0_v + l2_v
ax1.legend(l_all_v, [ln.get_label() for ln in l_all_v], fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

Xg, Yg = np.meshgrid(cav_sweep[1.2]["x"], cav_sweep[1.2]["y"], indexing="xy")
ax2.contour(Xg, Yg, cav_sweep[0.0]["streamfunction"].T, levels=8, colors="#5b6570", linestyles="--", linewidths=1.1)
ax2.contour(Xg, Yg, cav_sweep[1.2]["streamfunction"].T, levels=8, colors="#4d66b3", linewidths=1.5)
ax2.plot(vx_hist[0], vy_hist[0], "k+", ms=10, mew=2.0, label=rf"Stokes $\mathrm{{Wi}}=0$ ({vx_hist[0]:.3f}, {vy_hist[0]:.3f})")
ax2.plot(vx_hist[-1], vy_hist[-1], "ro", ms=7.0, label=rf"Elastic $\mathrm{{Wi}}=1.2$ ({vx_hist[-1]:.3f}, {vy_hist[-1]:.3f})")
ax2.set_aspect("equal")
ax2.set_xlabel(r"$x / L$")
ax2.set_ylabel(r"$y / L$")
ax2.set_title(r"Streamlines at $\mathrm{Wi} = 0$ and 1.2")
ax2.legend(fontsize=8.0, loc="lower left")
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. Regularization of the lid velocity

Consider the choice `regularized_lid=False`, that is $u _ {\mathrm{lid}}(x) = 1$ up to the side walls $x = 0$ and $x = L$. At the two upper corners the velocity changes from 1 on the lid to 0 on the side wall within one grid spacing $h_y$, so that $\partial_y u \sim 1/h_y$: the velocity gradient there grows without limit as the grid is refined.

The demonstration compares the stretch $\operatorname{tr}\mathbf{C}(x, y _ {\mathrm{top}})$ in the row of cells under the lid for the regularized lid velocity $16x^2(1-x)^2$ and for the uniform one, at the same $\mathrm{Wi} = 0.85$.''',
        "demo2_code": r'''heading("Demonstration 2: regularized and uniform lid velocity")

cav_reg = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(
    nx=21, ny=21, wi=0.85, beta_s=0.35, re=0.01, alpha_devss=0.55, n_steps=150, dt=0.007, regularized_lid=True
)
cav_raw = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(
    nx=21, ny=21, wi=0.85, beta_s=0.35, re=0.01, alpha_devss=0.55, n_steps=150, dt=0.007, regularized_lid=False
)

corner_tr_reg = float(max(cav_reg["trC"][0, -1], cav_reg["trC"][-1, -1]))
corner_tr_raw = float(max(cav_raw["trC"][0, -1], cav_raw["trC"][-1, -1]))
print(f"Regularized lid top-corner tr(C)   : {corner_tr_reg:.3f} (bounded)")
print(f"Unregularized lid top-corner tr(C) : {corner_tr_raw:.3f} (grows as the grid is refined)")

assert corner_tr_reg < 7.0
assert corner_tr_raw > 15.0 * corner_tr_reg

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
x_c = cav_reg["x"]
ax1.plot(x_c, 16.0 * (x_c**2) * ((1.0 - x_c) ** 2), color="#4d66b3", lw=2.3, label=r"Regularized $u_{\mathrm{lid}} = 16 x^2 (1-x)^2$")
ax1.plot(x_c, np.ones_like(x_c), "--", color="#b82531", lw=2.0, label=r"Unregularized discontinuous $u_{\mathrm{lid}} = 1$")
ax1.set_xlabel(r"$x / L$")
ax1.set_ylabel(r"Prescribed lid velocity $u_{\mathrm{lid}}(x)$")
ax1.set_title(r"Lid velocity")
ax1.legend(fontsize=8.1)

ax2.plot(x_c, cav_raw["trC"][:, -1], "s-", ms=4.0, color="#b82531", lw=1.9, label=r"Unregularized top-row $\mathrm{tr}\,\mathbf{C}$ (corner spikes)")
ax2.plot(x_c, cav_reg["trC"][:, -1], "o-", ms=4.0, color="#4d66b3", lw=2.2, label=r"Regularized top-row $\mathrm{tr}\,\mathbf{C}$ (smooth interior peak)")
ax2.set_xlabel(r"$x / L$")
ax2.set_ylabel(r"Trace $\mathrm{tr}\,\mathbf{C}$ in the top row of cells")
ax2.set_title(r"Trace of $\mathbf{C}$ under the lid ($\mathrm{Wi} = 0.85$)")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. Channels with wavy walls and the Pakdel–McKinley criterion

Viscoelastic flows become unstable at negligible Reynolds number in contractions, in channels with wavy walls, in Taylor–Couette cells and in cone-and-plate rheometers. Pakdel and McKinley (1996) described these elastic instabilities with one criterion. It compares the distance $\ell_e = \lambda \lvert\mathbf{u}\rvert$ that the fluid travels in one relaxation time with the radius of curvature $\mathcal{R}$ of the streamline, and the tension $\tau _ {11}$ along the streamline with the viscous shear stress $\eta_0 \dot{\gamma}$:

$$
\mathcal{M}(x,y) = \sqrt{\frac{\lambda \lvert\mathbf{u}(x,y)\rvert}{\mathcal{R}(x,y)} \, \frac{\tau_{11}(x,y)}{\eta_0 \dot{\gamma}(x,y)}} \geq \mathcal{M}_{\mathrm{crit}}
$$

In `viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel` the fluid flows through a periodic channel of half-height $H(x) = 1 - \varepsilon\cos x$ for $0 \le x \le 2\pi$: the channel is narrowest at $x = 0$ and $2\pi$ and widest at $x = \pi$. The field $\mathcal{M}(x,y)$ has the following features:
- On the centreline, $y = 0$, the streamline is straight ($\mathcal{R} \to \infty$), and $\mathcal{M}$ is zero although the fluid is stretched there.
- At the walls, $\lvert y\rvert = H(x)$, the velocity is zero, and so is $\mathcal{M}$.
- The largest values are found between the centreline and the wall near the narrowest section, where the velocity, the curvature of the streamlines and the normal stress $N_1$ are all large.''',
        "demo3_code": r'''heading("Demonstration 3: normal stress and Pakdel-McKinley number in a channel with wavy walls")

wavy = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(
    nx=36, ny=23, constriction_eps=0.34, wi=1.50, beta_s=0.30, n_steps=190, dt=0.006
)
flux_axial = np.mean(wavy["u"], axis=1) * (2.0 * wavy["H_wall"])

print(f"Axial volumetric flux range [min, max] : [{np.min(flux_axial):.4f}, {np.max(flux_axial):.4f}] (incompressible)")
print(f"Peak conformation trace max tr(C)      : {np.max(wavy['trC_field']):.3f}")
print(f"Peak first normal stress max N1        : {np.max(wavy['N1_field']):.3f}")
print(f"Largest Pakdel-McKinley M(x, y)           : {np.max(wavy['pakdel_M_field']):.3f} (centreline M = {np.max(wavy['pakdel_M_field'][:, 11]):.3f})")

assert wavy["detC_min"] > 0.0
assert float(np.max(flux_axial) - np.min(flux_axial)) < 0.04
assert float(np.max(wavy["pakdel_M_field"])) > 0.25
assert float(np.max(wavy["pakdel_M_field"][:, 11])) == 0.0

# Extend plotted grid smoothly to the physical walls y = +/- H(x) so pcolormesh meets the walls with zero gap:
x_1d = wavy["x_grid"][:, 0]
H_w = wavy["H_wall"]
x_ext = np.column_stack([x_1d, wavy["x_grid"], x_1d])
y_ext = np.column_stack([-H_w, wavy["y_grid"], H_w])
n1_ext = np.column_stack([wavy["N1_field"][:, 0], wavy["N1_field"], wavy["N1_field"][:, -1]])
pm_ext = np.column_stack([np.zeros_like(H_w), wavy["pakdel_M_field"], np.zeros_like(H_w)])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
ax1.grid(False); ax2.grid(False)

pcm1 = ax1.pcolormesh(x_ext, y_ext, n1_ext, cmap="josey2024", shading="gouraud")
ax1.plot(x_1d, H_w, "k-", lw=2.0)
ax1.plot(x_1d, -H_w, "k-", lw=2.0)
fig.colorbar(pcm1, ax=ax1, fraction=0.046, pad=0.04, label=r"First normal stress $N_1(x, y)$")
ax1.set_xlabel(r"Axial coordinate $x$ (narrowest at $0$ and $2\pi$)")
ax1.set_ylabel(r"Transverse coordinate $y$")
ax1.set_title(r"First normal stress difference")

pcm2 = ax2.pcolormesh(x_ext, y_ext, pm_ext, cmap="josey2024", shading="gouraud")
ax2.plot(x_1d, H_w, "k-", lw=2.0)
ax2.plot(x_1d, -H_w, "k-", lw=2.0)
fig.colorbar(pcm2, ax=ax2, fraction=0.046, pad=0.04, label=r"Pakdel–McKinley $\mathcal{M}(x, y)$")
ax2.set_xlabel(r"Axial coordinate $x$")
ax2.set_ylabel(r"Transverse coordinate $y$")
ax2.set_title(r"Pakdel–McKinley number")
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. A map in the plane $(\varepsilon, \mathrm{Wi})$

In the design of an extrusion die the amplitude of the constriction, $\varepsilon$, is weighed against the speed of the line, which sets $\mathrm{Wi}$. The demonstration computes the largest value $\mathcal{M} _ {\max}(\varepsilon, \mathrm{Wi}) = \max _ {x,y}\mathcal{M}(x,y)$ for $\varepsilon = 0$, 0.15, 0.30 and 0.45 and $\mathrm{Wi} = 0.4$, 0.9, 1.5 and 2.2. A smaller amplitude allows a larger Weissenberg number at the same $\mathcal{M} _ {\max}$.''',
        "demo4_code": r'''heading("Demonstration 4: largest Pakdel-McKinley number against amplitude and Weissenberg number")

eps_grid = [0.0, 0.15, 0.30, 0.45]
wi_map = [0.4, 0.9, 1.5, 2.2]
M_peak_mat = np.zeros((len(eps_grid), len(wi_map)))

for i, ep_v in enumerate(eps_grid):
    for j, wi_v in enumerate(wi_map):
        w_ij = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(
            nx=28, ny=16, constriction_eps=ep_v, wi=wi_v, beta_s=0.30, n_steps=140, dt=0.006
        )
        M_peak_mat[i, j] = float(np.max(w_ij["pakdel_M_field"]))
    print(f"eps = {ep_v:4.2f} | peak M across Wi {wi_map}: {[round(float(x), 3) for x in M_peak_mat[i]]}")

# Straight channel (eps = 0) has exact zero curvature M == 0, while M grows monotonically with both eps and Wi
assert np.all(M_peak_mat[0, :] == 0.0)
assert M_peak_mat[-1, -1] > 0.45
assert np.all(np.diff(M_peak_mat[-1, :]) > 0.0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
for i, (ep_v, col) in enumerate(zip(eps_grid, ["#5b6570", "#4d3399", "#e48066", "#b82531"])):
    lbl = r"Straight channel ($\varepsilon = 0$)" if ep_v == 0.0 else rf"Wavy walls ($\varepsilon = {ep_v:.2f}$)"
    ax1.plot(wi_map, M_peak_mat[i], "o-", lw=2.2, color=col, label=lbl)
ax1.axhline(0.38, color="k", ls="--", lw=1.3, label="Assumed limit")
ax1.set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
ax1.set_ylabel(r"Peak Pakdel–McKinley number $\max\mathcal{M}(x, y)$")
ax1.set_title(r"Largest $\mathcal{M}$ against $\mathrm{Wi}$")
ax1.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

im = ax2.imshow(M_peak_mat, origin="lower", cmap="josey2024", aspect="auto")
ax2.set_xticks(range(len(wi_map)), [f"{w:.1f}" for w in wi_map])
ax2.set_yticks(range(len(eps_grid)), [f"{e:.2f}" for e in eps_grid])
for i in range(len(eps_grid)):
    for j in range(len(wi_map)):
        ax2.text(j, i, f"{M_peak_mat[i, j]:.2f}", ha="center", va="center", color="white" if M_peak_mat[i, j] < 0.38 else "black", fontsize=8.5, fontweight="bold")
fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label=r"Largest $\mathcal{M}$")
ax2.set_xlabel(r"Weissenberg number $\mathrm{Wi}$")
ax2.set_ylabel(r"Constriction amplitude $\varepsilon$")
ax2.set_title(r"Largest $\mathcal{M}$ over amplitude and $\mathrm{Wi}$")
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm: the Pakdel–McKinley number in Taylor–Couette flow

The cell below prints the source of `shear_banding_instabilities.pakdel_mckinley_criterion` and checks it against the formula for an Oldroyd-B fluid in a viscometric flow with curved streamlines.

### Check against the package

In steady shear of an Oldroyd-B fluid along streamlines of radius $\mathcal{R}$ in a gap of width $d$, the shear rate is $\dot{\gamma} = U/d$ and the tension is $\tau _ {11} = 2\eta_p\lambda\dot{\gamma}^2 = 2(1-\beta_s)\eta_0\lambda\dot{\gamma}^2$. Substituting these into the definition gives

$$
\mathcal{M} = \sqrt{\frac{\lambda U}{\mathcal{R}} \, \frac{2(1-\beta_s)\eta_0 \lambda \dot{\gamma}^2}{\eta_0 \dot{\gamma}}} = \mathrm{Wi}\,\sqrt{2(1-\beta_s)\frac{d}{\mathcal{R}}}, \qquad \mathrm{Wi} = \frac{\lambda U}{d}
$$

This is the scaling of the elastic instability of Taylor–Couette flow (Larson, Shaqfeh and Muller, 1990). The function reproduces the formula to rounding error ($< 10^{-14}$).''',
        "inside_code": r'''heading("Inside the algorithm: the Pakdel-McKinley number in Taylor-Couette flow")
print(show_source(shear_banding_instabilities.pakdel_mckinley_criterion))

# Verify exact identity M == Wi * sqrt(2 * (1 - beta_s) * (d / R)) for Oldroyd-B Taylor-Couette flow:
d_gap, R_cyl, beta_tc = 0.04, 0.80, 0.25
eta0_tc, lam_tc = 2.0, 0.60
U_wall = np.linspace(0.5, 12.0, 25)
gdot_tc = U_wall / d_gap
wi_tc = lam_tc * gdot_tc
tau11_tc = 2.0 * (1.0 - beta_tc) * eta0_tc * lam_tc * (gdot_tc**2)

pm_lib = shear_banding_instabilities.pakdel_mckinley_criterion(
    speed=U_wall, radius_of_curvature=R_cyl, lam=lam_tc, tau_11=tau11_tc, eta0_shear_rate=eta0_tc * gdot_tc, m_crit=5.92
)
M_exact_tc = wi_tc * math.sqrt(2.0 * (1.0 - beta_tc) * (d_gap / R_cyl))
max_err_pm = float(np.max(np.abs(pm_lib["M_pakdel"] - M_exact_tc)))
wi_crit_tc = 5.92 / math.sqrt(2.0 * (1.0 - beta_tc) * (d_gap / R_cyl))

print(f"Max discrepancy against exact Larson-Shaqfeh-Muller formula : {max_err_pm:.3e}")
print(f"Predicted critical Weissenberg number at M_crit = 5.92  : Wi_crit = {wi_crit_tc:.3f}")
assert np.allclose(pm_lib["M_pakdel"], M_exact_tc, atol=1e-14)
assert bool(pm_lib["exceeds_critical"][-1])''',
        "check_code": r'''heading("Self-check for the exercises")
assert vx_hist[-1] < vx_hist[0] - 0.015
assert corner_tr_raw > 15.0 * corner_tr_reg
assert float(np.max(wavy["pakdel_M_field"])) > 0.25
assert max_err_pm < 1e-14
print("All checks passed.")''',
        "ex1_problem": r'''For flow of an Oldroyd-B fluid with curved streamlines in a gap of width $d$ and radius of curvature $\mathcal{R}$, derive the critical Weissenberg number $\mathrm{Wi} _ {\mathrm{crit}}(d/\mathcal{R}, \beta_s) = \mathcal{M} _ {\mathrm{crit}} / \sqrt{2(1-\beta_s)(d/\mathcal{R})}$ from the Pakdel–McKinley criterion with $\mathcal{M} _ {\mathrm{crit}} = 5.92$. Evaluate it for $d/\mathcal{R}$ between 0.02 and 0.40 for the assumed parameters `BOGER_PIB` ($\beta_s = 1.2/3.0 = 0.40$) and for a dilute solution ($\beta_s = 0.85$), and check each value with `pakdel_mckinley_criterion`.''',
        "ex1_code": r'''heading("Exercise 1: critical Weissenberg number against curvature and viscosity ratio")

curv_ratios = np.linspace(0.02, 0.40, 40)
boger_db = constants_benchmarks.BENCHMARK_FLUIDS_DB["BOGER_PIB"]
beta_boger = boger_db["eta_s_Pas"] / (boger_db["eta_s_Pas"] + boger_db["eta_p_Pas"])
beta_dil = 0.85
m_c = 5.92

wi_crit_boger = m_c / np.sqrt(2.0 * (1.0 - beta_boger) * curv_ratios)
wi_crit_dil = m_c / np.sqrt(2.0 * (1.0 - beta_dil) * curv_ratios)

# Verify exact threshold M == 5.92 when Wi == Wi_crit_boger via pakdel_mckinley_criterion:
d_val = 1.0
R_vals = d_val / curv_ratios
U_crit = wi_crit_boger * d_val / boger_db["lam_s"]
gdot_c = U_crit / d_val
eta0_b = boger_db["eta_s_Pas"] + boger_db["eta_p_Pas"]
tau11_c = 2.0 * boger_db["eta_p_Pas"] * boger_db["lam_s"] * (gdot_c**2)
pm_verify = shear_banding_instabilities.pakdel_mckinley_criterion(U_crit, R_vals, boger_db["lam_s"], tau11_c, eta0_b * gdot_c, m_crit=m_c)

print(f"BOGER_PIB beta_s = {beta_boger:.2f} | Wi_crit at d/R=0.10 : {m_c/math.sqrt(2*(1-beta_boger)*0.10):.3f}")
print(f"Dilute    beta_s = {beta_dil:.2f} | Wi_crit at d/R=0.10 : {m_c/math.sqrt(2*(1-beta_dil)*0.10):.3f}")
print(f"Max verification residual |M(Wi_crit) - M_crit| : {np.max(np.abs(pm_verify['M_pakdel'] - m_c)):.3e}")

assert np.allclose(pm_verify["M_pakdel"], m_c, atol=1e-12)
assert np.all(wi_crit_dil > 1.9 * wi_crit_boger)

fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.plot(curv_ratios, wi_crit_boger, color="#b82531", lw=2.3, label=rf"Boger fluid ($\beta_s$ = {beta_boger:.2f})")
ax.plot(curv_ratios, wi_crit_dil, color="#4d66b3", lw=2.3, label=rf"Dilute polymer solution ($\beta_s$ = {beta_dil:.2f})")
ax.fill_between(curv_ratios, wi_crit_boger, 60.0, color="#b82531", alpha=0.12, label="Unstable region of the Boger fluid")
ax.set_ylim(0, 45)
ax.set_xlabel(r"Dimensionless streamline curvature ratio $d / \mathcal{R}$")
ax.set_ylabel(r"Critical Weissenberg number $\mathrm{Wi}_{\mathrm{crit}}$")
ax.set_title(r"Critical Weissenberg number against curvature")
ax.legend(fontsize=8.1)
plt.show()''',
        "ex1_explain": r'''**Explanation.** The critical Weissenberg number is proportional to $[(1-\beta_s)(d/\mathcal{R})]^{-1/2}$: a stronger curvature or a larger polymer contribution to the viscosity lowers it, and in a straight channel ($d/\mathcal{R} \to 0$) it is infinite. At $d/\mathcal{R} = 0.10$ it is 17.1 for $\beta_s = 0.40$ and 34.2 for $\beta_s = 0.85$, a factor of 2, as the ratio $\sqrt{0.60/0.15}$ requires. The function `pakdel_mckinley_criterion` returns $\mathcal{M} _ {\mathrm{crit}}$ at each of these points to $2\times10^{-15}$.''',
        "ex2_problem": r'''(1) Run `solve_2d_viscoelastic_cavity` at $\mathrm{Wi}=0.75$ on grids of $N \in \lbrace 16, 22, 28 \rbrace$ cells in each direction with `regularized_lid=False` and with `True`, and compare the trace of the conformation tensor at the corner of the lid. (2) Compare the largest Pakdel–McKinley number $\mathcal{M}$ in `solve_2d_wavy_contraction_channel` for a straight channel ($\varepsilon = 0.0$) and for $\varepsilon = 0.38$ at $\mathrm{Wi}=1.6$.''',
        "ex2_code": r'''heading("Exercise 2: corner stretch with and without a regularized lid, and the effect of a constriction")

meshes = [16, 22, 28]
corner_raw_n, corner_reg_n = [], []
for nm in meshes:
    c_raw = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=nm, ny=nm, wi=0.75, beta_s=0.40, re=0.01, n_steps=140, dt=0.006, regularized_lid=False)
    c_reg = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=nm, ny=nm, wi=0.75, beta_s=0.40, re=0.01, n_steps=140, dt=0.006, regularized_lid=True)
    corner_raw_n.append(float(max(c_raw["trC"][0, -1], c_raw["trC"][-1, -1])))
    corner_reg_n.append(float(max(c_reg["trC"][0, -1], c_reg["trC"][-1, -1])))

w_straight = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=32, ny=18, constriction_eps=0.0, wi=1.6, beta_s=0.30, n_steps=160)
w_curved = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=32, ny=18, constriction_eps=0.38, wi=1.6, beta_s=0.30, n_steps=160)
m_straight = float(np.max(w_straight["pakdel_M_field"]))
m_curved = float(np.max(w_curved["pakdel_M_field"]))

print(f"Unregularized corner tr(C) across N={meshes} : {[round(float(v), 2) for v in corner_raw_n]} (diverges with mesh)")
print(f"Regularized   corner tr(C) across N={meshes} : {[round(float(v), 3) for v in corner_reg_n]} (bounded)")
print(f"Straight slit M_max = {m_straight:.4f} (exact 0) against constricted eps=0.38 M_max = {m_curved:.4f}")

assert corner_raw_n[-1] > corner_raw_n[0]
assert corner_reg_n[-1] < 6.5 and corner_raw_n[-1] > 15.0 * corner_reg_n[-1]
assert m_straight == 0.0 and m_curved > 0.35

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
ax1.plot(meshes, corner_raw_n, "s-", color="#b82531", lw=2.2, label=r"Unregularized $u_{\mathrm{lid}} = 1$ (singular)")
ax1.plot(meshes, corner_reg_n, "o-", color="#4d66b3", lw=2.2, label=r"Regularized $16 x^2(1-x)^2$ (convergent)")
ax1.set_xlabel(r"Cells in each direction $N$")
ax1.set_ylabel(r"Top-corner conformation trace $\mathrm{tr}\,\mathbf{C}$")
ax1.set_title(r"Corner stretch against grid size")
ax1.legend(fontsize=8.0)

ax2.bar(["Straight slit\n" r"($\varepsilon = 0.00$)", "Curved contraction\n" r"($\varepsilon = 0.38$)"], [m_straight, m_curved], color=["#5b6570", "#b82531"], width=0.48)
ax2.set_ylabel(r"Largest Pakdel–McKinley $\mathcal{M}_{\max}$")
ax2.set_title(r"Largest $\mathcal{M}$ in two channels")
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** With a lid that moves at a uniform velocity, the velocity is discontinuous at the corners, and the trace of the conformation tensor there grows without limit as the grid is refined (67, 122 and 192 on the three grids). With the regularized lid it stays bounded (4.3, 4.0 and 3.7). A convergence study of viscoelastic cavity flow is meaningful only with a regularized lid. In the channel, the largest Pakdel–McKinley number is 0 without the constriction and 0.477 with it: the criterion vanishes identically on straight streamlines ($\mathcal{R} \to \infty$) and requires streamline curvature.''',
        "ex3_problem": r'''Write in NumPy a function that locates the minimum of the stream function between grid points by fitting a parabola in each direction, and a function for the vorticity $\omega = -\nabla_h^2 \psi$. Compare the position of the vortex centre with that returned by `solve_2d_viscoelastic_cavity` for $\mathrm{Wi} \in \lbrace 0.0, 0.35, 0.75, 1.15 \rbrace$.''',
        "ex3_code": r'''heading("Exercise 3: vortex centre between grid points, and the vorticity")

def locate_vortex_and_vorticity_scratch(x: np.ndarray, y: np.ndarray, psi: np.ndarray) -> tuple[float, float, np.ndarray]:
    hx, hy = float(x[1] - x[0]), float(y[1] - y[0])
    nx, ny = psi.shape
    i0, j0 = np.unravel_index(int(np.argmin(psi)), psi.shape)
    xc, yc = float(x[i0]), float(y[j0])
    if 1 <= i0 <= nx - 2:
        d2x = psi[i0 + 1, j0] - 2.0 * psi[i0, j0] + psi[i0 - 1, j0]
        if d2x > 1e-12:
            xc -= 0.5 * hx * float(psi[i0 + 1, j0] - psi[i0 - 1, j0]) / float(d2x)
    if 1 <= j0 <= ny - 2:
        d2y = psi[i0, j0 + 1] - 2.0 * psi[i0, j0] + psi[i0, j0 - 1]
        if d2y > 1e-12:
            yc -= 0.5 * hy * float(psi[i0, j0 + 1] - psi[i0, j0 - 1]) / float(d2y)

    p_pad = np.pad(psi, 1, mode="constant", constant_values=0.0)
    omega = -(
        (p_pad[2:, 1:-1] - 2.0 * p_pad[1:-1, 1:-1] + p_pad[:-2, 1:-1]) / (hx**2)
        + (p_pad[1:-1, 2:] - 2.0 * p_pad[1:-1, 1:-1] + p_pad[1:-1, :-2]) / (hy**2)
    )
    return xc, yc, omega

wis_ex3 = [0.0, 0.35, 0.75, 1.15]
xc_sc, yc_sc = [], []
omega_hi = None
for w_v in wis_ex3:
    res = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=23, ny=23, wi=w_v, beta_s=0.35, re=0.01, n_steps=190, dt=0.007)
    xs, ys, om = locate_vortex_and_vorticity_scratch(res["x"], res["y"], res["streamfunction"])
    xc_sc.append(xs); yc_sc.append(ys)
    omega_hi = (res["x"], res["y"], om)
    err_vc = math.hypot(xs - res["vortex_center"][0], ys - res["vortex_center"][1])
    print(f"Wi = {w_v:4.2f} | vortex centre = ({xs:.5f}, {ys:.5f}) | difference from the package = {err_vc:.2e}")
    assert err_vc < 1e-12

assert xc_sc[-1] < xc_sc[0] - 0.015

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9))
ax1.plot(xc_sc, yc_sc, "o-", color="#4d66b3", lw=2.2, ms=6.5)
for w_v, xv, yv in zip(wis_ex3, xc_sc, yc_sc):
    ax1.annotate(rf"$\mathrm{{Wi}} = {w_v}$", (xv, yv), textcoords="offset points", xytext=(8, -2) if xv < max(xc_sc) else (-42, 6), fontsize=8.2)
ax1.set_xlabel(r"Vortex centre $x_c / L$")
ax1.set_ylabel(r"Vortex centre $y_c / L$")
ax1.set_title(r"Vortex centre for four values of $\mathrm{Wi}$")

im = ax2.imshow(omega_hi[2].T, extent=[0, 1, 0, 1], origin="lower", cmap="josey2024", vmin=-8, vmax=8, aspect="equal")
fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label=r"Vorticity $\omega = -\nabla^2\psi$")
ax2.plot(xc_sc[-1], yc_sc[-1], "ko", ms=6)
ax2.set_xlabel(r"$x / L$"); ax2.set_ylabel(r"$y / L$")
ax2.set_title(r"Vorticity at $\mathrm{Wi} = 1.15$")
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** The grid spacing is about 0.04, and between $\mathrm{Wi} = 0$ and 1.15 the vortex centre moves from (0.500, 0.779) to (0.463, 0.806), that is by 0.037 in $x$ and 0.027 in $y$. Without interpolation between grid points a shift smaller than one cell could not be followed. The function written here returns the same positions as the package.''',
    },
    {
        "num": r'''15''',
        "slug": r'''15_lees_edwards_dpd_shear_thickening''',
        "title": r'''15. Lees–Edwards shear, dissipative particle dynamics and discontinuous shear thickening''',
        "hook": r'''A simulation of a sheared fluid between walls is disturbed by the layering of particles at the walls, and a thermostat that applies a drag to the velocity of each particle damps the flow itself. Lees and Edwards (1972) removed the walls with periodic boundaries that move with the shear. In dissipative particle dynamics, in the form given by Español and Warren (1995), the thermostat acts on the relative velocities of pairs of particles, so that momentum is conserved.

The second subject is shear thickening. A dense suspension such as cornstarch in water flows easily at low stress and becomes very viscous above a characteristic stress $\tau^{\ast}$. In the model of Wyart and Cates (2014) the stress pushes particles into frictional contact, which lowers the volume fraction at which the suspension jams. Depending on the volume fraction, the viscosity rises continuously, jumps, or diverges.''',
        "objectives": [
            r'''Implement Lees–Edwards boundary conditions, which shift the position and the velocity of a particle that crosses the boundary in the gradient direction.''',
            r'''Check the relation $\sigma _ {\mathrm{DPD}}^2 = 2\gamma _ {\mathrm{DPD}} k_B T$ between the random and the dissipative forces of dissipative particle dynamics, and the conservation of momentum.''',
            r'''Compute the flow curves of the Wyart–Cates model and distinguish continuous shear thickening, discontinuous shear thickening ($d\dot{\gamma}/d\tau < 0$) and jamming.''',
            r'''Simulate a two-dimensional suspension of particles with lubrication forces and frictional contacts, with and without friction.''',
        ],
        "sec1_md": r'''## 1. Lees–Edwards boundaries and dissipative particle dynamics

Homogeneous shear, with the mean velocity $\langle v_x(y)\rangle = \dot{\gamma}(y - L/2)$, can be simulated in a periodic box of size $L \times L$ without walls. Lees and Edwards (1972) let the periodic images of the box above and below it move with the velocities $\pm \dot{\gamma} L$, so that after the time $t$ they are displaced by the strain $\gamma(t) = \dot{\gamma} t$ times $L$:

$$
c_y = \operatorname{round}\!\left(\frac{y_i - y_j}{L}\right), \qquad \Delta y_{\mathrm{LE}} = (y_i - y_j) - c_y L, \qquad \Delta x_{\mathrm{LE}} = \operatorname{wrap}_L\!\Big((x_i - x_j) - c_y (\gamma L \bmod L)\Big), \qquad \Delta v_{x,\mathrm{LE}} = (v_{x,i} - v_{x,j}) - c_y \dot{\gamma} L
$$

The work of shearing heats the fluid, and a thermostat has to remove the heat without changing the momentum. In dissipative particle dynamics, in the form given by Español and Warren (1995), all forces act between pairs of particles closer than a cut-off $r_c$ and are equal and opposite, $\mathbf{F} _ {ij} = -\mathbf{F} _ {ji}$:

$$
\mathbf{F}_{ij} = a_{\mathrm{rep}} w(r_{ij})\hat{\mathbf{e}}_{ij} - \gamma_{\mathrm{DPD}} w^2(r_{ij})(\hat{\mathbf{e}}_{ij}\cdot\mathbf{v}_{ij})\hat{\mathbf{e}}_{ij} + \frac{\sigma_{\mathrm{DPD}}}{\sqrt{\Delta t}} w(r_{ij})\zeta_{ij}\hat{\mathbf{e}}_{ij}, \qquad \zeta_{ij} = \zeta_{ji} \sim \mathcal{N}(0, 1)
$$

where $w(r) = 1 - r/r_c$. The relation $\sigma _ {\mathrm{DPD}}^2 = 2\gamma _ {\mathrm{DPD}} k_B T$ between the amplitudes of the random and the dissipative forces makes the equilibrium distribution that of the temperature $T$.''',
        "demo1_code": r'''heading("Demonstration 1: Lees-Edwards boundaries and dissipative particle dynamics in shear")

# 1. Exact check of Lees-Edwards cross-boundary displacement & velocity jump:
r_le, v_le = mesoscopic_suspensions_dpd.lees_edwards_minimum_image(
    pos_i=np.array([1.2, 6.8]), pos_j=np.array([1.2, 0.3]),
    vel_i=np.array([4.2, 0.0]), vel_j=np.array([0.0, 0.0]),
    box_L=7.0, shear_rate=0.6, strain_gamma=0.25
)
print(f"Cross-boundary LE minimum image: r_ij = {np.round(r_le, 4)}, v_ij = {np.round(v_le, 4)}")

# 2. Simulate 2-D DPD fluid under steady Lees-Edwards simple shear:
dpd_res = mesoscopic_suspensions_dpd.simulate_dpd_shear_2d(
    n_particles=72, box_L=6.2, shear_rate=0.65, a_rep=15.0, gamma_diss=4.5, kT_target=1.0, dt=0.02, n_steps=180, seed=42
)
corr_vx = float(np.corrcoef(dpd_res["y_bins"], dpd_res["velocity_profile_x"])[0, 1])

print(f"Mean kinetic temperature <kT_kin> (target 1.00) : {dpd_res['kinetic_temperature_mean']:.4f}")
print(f"Total peculiar momentum drift ||sum p_pec||     : {dpd_res['momentum_drift_norm']:.3e}")
print(f"Linear shear profile correlation r(y, vx)       : {corr_vx:.4f}")
print(f"Irving-Kirkwood DPD shear viscosity eta         : {dpd_res['shear_viscosity']:.4f}")

assert np.allclose(r_le, np.array([-1.75, -0.5]), atol=1e-12)
assert np.allclose(v_le, np.array([0.0, 0.0]), atol=1e-12)
assert dpd_res["momentum_drift_norm"] < 1e-11
assert 0.80 <= dpd_res["kinetic_temperature_mean"] <= 1.25
assert corr_vx > 0.92

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
ax1.plot(dpd_res["expected_linear_vx"], dpd_res["y_bins"], "k--", lw=1.9, label=r"Exact, $\dot{\gamma}(y - L/2)$")
ax1.plot(dpd_res["velocity_profile_x"], dpd_res["y_bins"], "o-", color="#4d66b3", lw=2.2, ms=6, label="Lees–Edwards DPD streaming velocity")
ax1.set_xlabel(r"Mean velocity $\langle v_x\rangle(y)$")
ax1.set_ylabel(r"Vertical coordinate $y$")
ax1.set_title(r"Mean velocity profile")
ax1.legend(fontsize=8.0)

# Illustrate sliding-brick image shifts across strain gamma in [0, 1):
gammas = np.linspace(0.0, 0.95, 30)
dx_shifts = [mesoscopic_suspensions_dpd.lees_edwards_minimum_image([1.0, 6.9], [1.0, 0.1], [0.0, 0.0], [0.0, 0.0], 7.0, 0.65, float(g))[0][0] for g in gammas]
ax2.plot(gammas, dx_shifts, "s-", color="#4d3399", ms=4.2, lw=2.0)
ax2.axhline(0.0, color="k", ls=":", lw=1.1)
ax2.set_xlabel(r"Shear strain $\gamma = \dot{\gamma}t$")
ax2.set_ylabel("Minimum-image horizontal shift $r_{ij,x}$")
ax2.set_title(r"Horizontal separation of a pair across the boundary")
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. The thermostat and the viscosity

The friction coefficient $\gamma _ {\mathrm{DPD}}$ and the noise amplitude $\sigma _ {\mathrm{DPD}} = \sqrt{2\gamma _ {\mathrm{DPD}} k_B T}$ affect two quantities differently:
- The kinetic temperature, $k_B T _ {\mathrm{kin}} = \frac{1}{2(N-1)}\sum_i m \lVert \mathbf{v} _ i - \dot{\gamma}(y_i - L/2)\hat{\mathbf{e}} _ x\rVert^2$, computed from the velocities relative to the mean flow, stays at the target value whatever $\gamma _ {\mathrm{DPD}}$.
- The viscosity, computed from the stress with the Irving–Kirkwood expression, combines a kinetic contribution ($\propto \rho k_B T/\gamma _ {\mathrm{DPD}}$) and a dissipative contribution ($\propto \rho^2\gamma _ {\mathrm{DPD}}$); in the dense regime simulated below, the dissipative term dominates and the viscosity increases monotonically with $\gamma _ {\mathrm{DPD}}$. The total momentum relative to the mean flow stays below $10^{-11}$ for all parameter values.''',
        "demo2_code": r'''heading("Demonstration 2: temperature and viscosity of the dissipative particle dynamics fluid")

gam_vals = [2.0, 10.0, 25.0]
kt_meas, visc_meas, drift_meas = [], [], []
for gd in gam_vals:
    r_g = mesoscopic_suspensions_dpd.simulate_dpd_shear_2d(
        n_particles=120, box_L=4.8, shear_rate=0.80, a_rep=15.0, gamma_diss=gd, kT_target=1.20, dt=0.01, n_steps=350, seed=17
    )
    kt_meas.append(r_g["kinetic_temperature_mean"])
    visc_meas.append(r_g["shear_viscosity"])
    drift_meas.append(r_g["momentum_drift_norm"])
    print(f"gamma_diss = {gd:4.1f} | <kT_kin> = {kt_meas[-1]:.4f} (target 1.20) | eta = {visc_meas[-1]:.4f} | mom_drift = {drift_meas[-1]:.2e}")

assert all(d < 1e-11 for d in drift_meas)
assert all(0.95 <= kt <= 1.45 for kt in kt_meas)
assert visc_meas[0] < visc_meas[1] < visc_meas[2]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax1.plot(gam_vals, kt_meas, "o-", color="#4d66b3", lw=2.2, ms=6.5, label="Measured from peculiar velocities")
ax1.axhline(1.20, color="#b82531", ls="--", lw=1.8, label=r"Target $k_BT = 1.20$ ($\sigma^2 = 2\gamma k_BT$)")
ax1.set_ylim(0.7, 1.6)
ax1.set_xlabel(r"Dissipative coupling $\gamma_{\mathrm{DPD}}$")
ax1.set_ylabel("Kinetic temperature $k_B T$")
ax1.set_title(r"Kinetic temperature")
ax1.legend(fontsize=8.1)

ax2.bar([rf"$\gamma$ = {g}" for g in gam_vals], visc_meas, color=["#99cce6", "#4d66b3", "#4d3399"], width=0.50)
ax2.set_ylabel(r"Irving-Kirkwood shear viscosity $\eta$")
ax2.set_title(r"Shear viscosity")
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. The Wyart–Cates model of shear thickening

In a dense suspension, with a volume fraction $\phi$ above about 0.45 (as in the assumed parameter set `BENCHMARK_FLUIDS_DB["SILICA_DST"]`), a short-range repulsion between the particles keeps them apart at low stress; $\tau^{\ast}$ is the stress needed to overcome it. At low stress the particles are lubricated, and the viscosity diverges only at the jamming fraction of frictionless particles, $\phi_0 \approx 0.64$. When the stress exceeds $\tau^{\ast}$, particles come into frictional contact, and the jamming fraction decreases towards that of frictional particles, $\phi_m \approx 0.55$ (Wyart and Cates, 2014):

$$
f(\tau) = \exp\!\left(-\frac{\tau^{\ast}}{\tau}\right), \qquad \phi_J(\tau) = f(\tau)\phi_m + \big[1 - f(\tau)\big]\phi_0, \qquad \eta(\phi, \tau) = \eta_f \left(1 - \frac{\phi}{\phi_J(\tau)}\right)^{-2}
$$

The flow curve $\dot{\gamma}(\tau) = \tau / \eta(\phi, \tau)$ has three forms, depending on $\phi$:
1. Continuous shear thickening, at moderate $\phi$: $d\dot{\gamma}/d\tau > 0$ everywhere, and the viscosity rises smoothly from a low to a high plateau.
2. Discontinuous shear thickening, for $\phi _ {\mathrm{DST}} < \phi < \phi_m$: the curve $\dot{\gamma}(\tau)$ is S-shaped, with $d\dot{\gamma}/d\tau < 0$ over a range of stress, and the stress jumps when the shear rate is controlled.
3. Shear jamming, for $\phi_m \leq \phi < \phi_0$: the suspension flows at low stress, and at a finite stress the jamming fraction $\phi_J(\tau)$ falls to $\phi$; the viscosity diverges and the flow stops.''',
        "demo3_code": r'''heading("Demonstration 3: Wyart-Cates flow curves: continuous thickening, discontinuous thickening and jamming")

dst_db = constants_benchmarks.BENCHMARK_FLUIDS_DB["SILICA_DST"]
taus = np.logspace(-0.5, 3.0, 180)
phi_cases = [0.46, 0.51, dst_db["phi"], 0.565]  # 0.54 == SILICA_DST
wc_runs = {}

for ph in phi_cases:
    wc_runs[ph] = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(
        taus, phi=ph, phi_0=dst_db["phi_0_frictionless"], phi_m=dst_db["phi_m_frictional"],
        tau_star=dst_db["tau_star_Pa"], eta_f=dst_db["eta_f_Pas"]
    )
    finite_eta = wc_runs[ph]["viscosity"][np.isfinite(wc_runs[ph]["viscosity"])]
    jam_str = "shear jamming (eta = inf)" if not np.all(np.isfinite(wc_runs[ph]["viscosity"])) else f"max eta = {np.max(finite_eta):.2f} Pa*s"
    print(f"phi = {ph:.3f} | S-shaped DST = {str(wc_runs[ph]['is_s_shaped_dst']):5s} | {jam_str}")

assert not wc_runs[0.46]["is_s_shaped_dst"]
assert wc_runs[dst_db["phi"]]["is_s_shaped_dst"]
assert math.isinf(float(wc_runs[0.565]["viscosity"][-1]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
cols_w = ["#4d3399", "#4d99bf", "#e48066", "#991a26"]
for ph, col in zip(phi_cases, cols_w):
    gd = wc_runs[ph]["shear_rate"]
    et = wc_runs[ph]["viscosity"]
    mask = np.isfinite(et) & (gd > 1e-3)
    tag = "CST" if ph < 0.52 else ("S-curve DST" if ph < 0.55 else "Shear jamming")
    ax1.loglog(gd[mask], taus[mask], color=col, lw=2.3, label=rf"$\phi$ = {ph:.3f} ({tag})")
    ax2.loglog(gd[mask], et[mask], color=col, lw=2.3, label=rf"$\phi$ = {ph:.3f}")

ax1.axhline(dst_db["tau_star_Pa"], color="k", ls=":", lw=1.3, label=rf"Stress $\tau^{{\ast}}$ = {dst_db['tau_star_Pa']} Pa")
ax1.set_xlabel(r"Shear rate $\dot{\gamma}$ [1/s]")
ax1.set_ylabel(r"Shear stress $\tau$ [Pa]")
ax1.set_title(r"Shear stress against shear rate")
ax1.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

ax2.set_xlabel(r"Shear rate $\dot{\gamma}$ [1/s]")
ax2.set_ylabel(r"Apparent viscosity $\eta$ [Pa$\cdot$s]")
ax2.set_title(r"Viscosity against shear rate")
ax2.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. A particle simulation with lubrication and friction

A particle simulation can test the Wyart–Cates model without assuming a constitutive law. The function `mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d` implements, in two dimensions, the overdamped frictional-lubrication model of Seto, Mari, Morris and Denn (2013) and Mari, Seto, Morris and Denn (2014). Bidisperse discs (radii 1.0 and 1.4, preventing crystallization) are sheared in a dense 2-D box ($\phi = 0.80$, close to 2-D frictional jamming $\phi_m^{\mathrm{2D}} \approx 0.77$ and below frictionless random close packing $\phi_0^{\mathrm{2D}} \approx 0.84$) with Lees–Edwards boundaries. At each step the velocities follow from an exact linear balance of Stokes drag and pairwise squeeze lubrication against the elastic normal repulsion $F_n = k_n (-h _ {\mathrm{gap}})$ and the Critical Load Model tangential Coulomb spring $\lvert F_t\rvert \leq \mu F_n$ activated when $F_n > F _ {\mathrm{rep},0}$, and the shear viscosity is measured directly from the signed Irving–Kirkwood virial stress of those same pair forces.

The demonstration compares $\mu = 1.0$ with frictionless particles, $\mu = 0$, from the same initial configuration and the same random numbers, so that the viscosity rise is due strictly to stress-activated friction.''',
        "demo4_code": r'''heading("Demonstration 4: a two-dimensional suspension with and without friction")

rates_dem = np.array([0.20, 1.0, 4.5, 20.0])
susp_rough = mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d(
    rates_dem, phi=0.80, mu_friction=1.0, tau_repulsive=8.0, n_particles=28, n_steps=200, seed=10
)
susp_smooth = mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d(
    rates_dem, phi=0.80, mu_friction=0.0, tau_repulsive=8.0, n_particles=28, n_steps=200, seed=10
)

print(f"Frictional (mu = 1.0) relative viscosity : {np.round(susp_rough['viscosity_rel'], 2)} -> jump = {susp_rough['dst_jump_ratio']:.2f}x")
print(f"Smooth     (mu = 0.0) relative viscosity : {np.round(susp_smooth['viscosity_rel'], 2)} -> jump = {susp_smooth['dst_jump_ratio']:.2f}x")
print(f"Frictional contact fraction f_fric       : {np.round(susp_rough['frictional_contact_fraction'], 3)}")

assert susp_rough["dst_jump_ratio"] > 1.35
assert susp_rough["dst_jump_ratio"] > susp_smooth["dst_jump_ratio"]
assert float(susp_rough["frictional_contact_fraction"][-1]) > float(susp_rough["frictional_contact_fraction"][0])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.semilogx(rates_dem, susp_rough["viscosity_rel"], "o-", color="#b82531", lw=2.3, ms=6.5, label=rf"Rough Coulomb contacts ($\mu$ = 1.0, {susp_rough['dst_jump_ratio']:.2f}x)")
ax1.semilogx(rates_dem, susp_smooth["viscosity_rel"], "s--", color="#4d66b3", lw=2.1, ms=6.0, label=rf"Frictionless lubrication only ($\mu$ = 0.0, {susp_smooth['dst_jump_ratio']:.2f}x)")
ax1.set_xlabel(r"Dimensionless shear rate $\dot{\gamma}$")
ax1.set_ylabel(r"Relative suspension viscosity $\eta$ / $\eta_0$")
ax1.set_title(r"Relative viscosity")
ax1.legend(fontsize=8.0)

ax2.semilogx(rates_dem, susp_rough["frictional_contact_fraction"], "^-", color="#4d3399", lw=2.3, ms=6.5, label=r"Activated frictional contacts ($F_n$ > $F_{\mathrm{rep}}$)")
ax2.set_ylim(-0.05, 1.05)
ax2.set_xlabel(r"Dimensionless shear rate $\dot{\gamma}$")
ax2.set_ylabel(r"Frictional contact network fraction $f_{\mathrm{fric}}$")
ax2.set_title(r"Fraction of frictional contacts")
ax2.legend(fontsize=8.1)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm: minimum image under shear and pairwise forces

The cell below prints the source of `mesoscopic_suspensions_dpd.lees_edwards_minimum_image` and checks in NumPy that Lees–Edwards boundaries combined with symmetric random numbers $\zeta _ {ij} = \zeta _ {ji}$ give pair forces that obey Newton's third law, so that $\sum _ {i=1}^N \mathbf{F} _ i = \mathbf{0}$ also for pairs that interact across the sheared boundary.

### Check against the package

Consider two particles near the upper and the lower boundary, $y_i \approx L - 0.1$ and $y_j \approx 0.1$, which interact through the image shifted by $c_y = +1$. Exchanging $i$ and $j$ changes the sign of $c_y$, and with it the signs of the displacement and of the relative velocity: $\mathbf{r} _ {ij,\mathrm{LE}} = -\mathbf{r} _ {ji,\mathrm{LE}}$ and $\mathbf{v} _ {ij,\mathrm{LE}} = -\mathbf{v} _ {ji,\mathrm{LE}}$, to rounding error ($< 10^{-15}$).''',
        "inside_code": r'''heading("Inside the algorithm: minimum image under shear and conservation of momentum")
print(show_source(mesoscopic_suspensions_dpd.lees_edwards_minimum_image))

rng_le = np.random.default_rng(99)
n_p = 32
L_box, gdot_le, strain_le = 5.0, 1.2, 0.37
pos_le = rng_le.uniform(0.0, L_box, size=(n_p, 2))
vel_le = rng_le.normal(0.0, 1.0, size=(n_p, 2))

# Vectorized standalone Lees-Edwards minimum image for all N x N pairs:
dp = pos_le[:, None, :] - pos_le[None, :, :]
dv = vel_le[:, None, :] - vel_le[None, :, :]
cy = np.round(dp[:, :, 1] / L_box)
dp[:, :, 1] -= cy * L_box
dp[:, :, 0] -= cy * ((strain_le * L_box) % L_box)
dp[:, :, 0] -= np.round(dp[:, :, 0] / L_box) * L_box
dv[:, :, 0] -= cy * gdot_le * L_box

# Cross-check pair (0, 1) against library function and check skew-symmetry dp_ij == -dp_ji:
r01, v01 = mesoscopic_suspensions_dpd.lees_edwards_minimum_image(pos_le[0], pos_le[1], vel_le[0], vel_le[1], L_box, gdot_le, strain_le)
r10, v10 = mesoscopic_suspensions_dpd.lees_edwards_minimum_image(pos_le[1], pos_le[0], vel_le[1], vel_le[0], L_box, gdot_le, strain_le)

dist = np.linalg.norm(dp, axis=2)
mask = (dist > 1e-12) & (dist < 1.2)
ehat = np.where(mask[:, :, None], dp / np.maximum(dist[:, :, None], 1e-12), 0.0)
w = np.where(mask, 1.0 - dist / 1.2, 0.0)
z = np.triu(rng_le.normal(0.0, 1.0, size=(n_p, n_p)), 1)
zeta = z + z.T
F_pair = (15.0 * w[:, :, None] - 4.5 * (w**2)[:, :, None] * np.sum(ehat * dv, axis=2, keepdims=True) + 3.0 * w[:, :, None] * zeta[:, :, None]) * ehat
net_force_norm = float(np.linalg.norm(np.sum(F_pair, axis=(0, 1))))

print(f"Pairwise skew-symmetry ||r_01 + r_10|| + ||v_01 + v_10|| : {np.linalg.norm(r01 + r10) + np.linalg.norm(v01 + v10):.3e}")
print(f"Total net DPD force norm ||sum_i F_i|| across LE box     : {net_force_norm:.3e}")
assert np.allclose(dp[0, 1], r01, atol=1e-14)
assert np.allclose(r01, -r10, atol=1e-14)
assert net_force_norm < 1e-13''',
        "check_code": r'''heading("Self-check for the exercises")
assert dpd_res["momentum_drift_norm"] < 1e-11
assert wc_runs[dst_db["phi"]]["is_s_shaped_dst"]
assert susp_rough["dst_jump_ratio"] > susp_smooth["dst_jump_ratio"]
assert net_force_norm < 1e-13
print("All checks passed.")''',
        "ex1_problem": r'''In the Wyart–Cates model with $\phi_0 = 0.64$ and $\phi_m = 0.55$, find the volume fraction $\phi _ {\mathrm{DST}}$ above which the flow curve is S-shaped (discontinuous shear thickening) and below which the thickening is continuous. Compute the minimum over the stress of $d\ln\dot{\gamma}/d\ln\tau$ for $\phi \in [0.46, 0.548]$ from the analytical derivative, and check the change of sign with `wyart_cates_dst_flow_curve`.''',
        "ex1_code": r'''heading("Exercise 1: the onset volume fraction of discontinuous shear thickening")

phi0, phim = 0.64, 0.55
# Dimensionless stress s = tau / tau*: f(s) = exp(-1/s), df/ds = f(s)/s^2, dphi_J/ds = (phim - phi0)*df/ds < 0
# gdot ~ s * (1 - phi/phi_J)^2 -> d(ln gdot)/d(ln s) = 1 + 2 * s * (phi / (phi_J * (phi_J - phi))) * dphi_J/ds
s_dense = np.logspace(-1.2, 2.0, 4000)
f_s = np.exp(-1.0 / s_dense)
phi_j = f_s * phim + (1.0 - f_s) * phi0
dphij_dlns = (phim - phi0) * f_s / s_dense  # s * df/ds = exp(-1/s) / s

phis_scan = np.linspace(0.46, 0.548, 260)
min_dln_rate = np.array([
    float(np.min(1.0 + 2.0 * ph * dphij_dlns / (phi_j * (phi_j - ph))))
    for ph in phis_scan
])
phi_dst_crit = float(np.interp(0.0, min_dln_rate[::-1], phis_scan[::-1]))

wc_below = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(s_dense * 18.0, phi=phi_dst_crit - 0.004, phi_0=phi0, phi_m=phim)
wc_above = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(s_dense * 18.0, phi=phi_dst_crit + 0.004, phi_0=phi0, phi_m=phim)

print(f"Exact analytical Wyart-Cates DST onset volume fraction : phi_DST = {phi_dst_crit:.5f}")
print(f"Below onset (phi = {phi_dst_crit-0.004:.4f}) -> is_s_shaped_dst = {wc_below['is_s_shaped_dst']}")
print(f"Above onset (phi = {phi_dst_crit+0.004:.4f}) -> is_s_shaped_dst = {wc_above['is_s_shaped_dst']}")

assert 0.533 < phi_dst_crit < 0.537
assert (not wc_below["is_s_shaped_dst"]) and wc_above["is_s_shaped_dst"]

fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.plot(phis_scan, min_dln_rate, color="#4d66b3", lw=2.4, label=r"Smallest slope over $\tau$")
ax.axhline(0.0, color="#b82531", ls="--", lw=1.6, label=r"DST fold bifurcation ($d\dot{\gamma}/d\tau = 0$)")
ax.axvline(phi_dst_crit, color="#4d3399", ls=":", lw=1.8, label=rf"Exact onset $\phi_{{\mathrm{{DST}}}} = {phi_dst_crit:.4f}$")
ax.set_xlabel(r"Particle volume fraction $\phi$")
ax.set_ylabel(r"Minimum log slope $\min\,d(\ln\dot{\gamma})/d(\ln\tau)$")
ax.set_title(r"Smallest slope $d\ln\dot\gamma/d\ln\tau$ against volume fraction")
ax.legend(fontsize=8.1)
plt.show()''',
        "ex1_explain": r'''**Explanation.** As the stress rises above $\tau^{\ast}$ and frictional contacts form, the jamming fraction $\phi_J(\tau)$ decreases towards $\phi_m$ and the viscosity rises. The slope $d\ln\dot{\gamma}/d\ln\tau$ first reaches zero at $\phi _ {\mathrm{DST}} = 0.5351$. For volume fractions between this value and $\phi_m = 0.55$ the shear rate decreases with stress over a range of stresses, and the flow curve is S-shaped. The test `is_s_shaped_dst` of the package is false at $\phi = 0.5311$ and true at 0.5391.''',
        "ex2_problem": r'''Run `simulate_dpd_shear_2d` with `n_particles=72, box_L=6.2, shear_rate=0.85, gamma_diss=5.0, n_steps=190`, once with the pairwise thermostat of dissipative particle dynamics and once with `unshifted_langevin_bug=True`, which applies a drag proportional to the velocity of each particle in the laboratory frame. Compare the conservation of momentum and the deviation of the velocity profile from the imposed linear profile.''',
        "ex2_code": r'''heading("Exercise 2: a drag on particle velocities in the laboratory frame against the pairwise thermostat")

dpd_true = mesoscopic_suspensions_dpd.simulate_dpd_shear_2d(
    n_particles=72, box_L=6.2, shear_rate=0.85, gamma_diss=5.0, n_steps=190, unshifted_langevin_bug=False, seed=23
)
dpd_lang = mesoscopic_suspensions_dpd.simulate_dpd_shear_2d(
    n_particles=72, box_L=6.2, shear_rate=0.85, gamma_diss=5.0, n_steps=190, unshifted_langevin_bug=True, seed=23
)

rmse_vx_true = float(np.sqrt(np.mean((dpd_true["velocity_profile_x"] - dpd_true["expected_linear_vx"]) ** 2)))
rmse_vx_lang = float(np.sqrt(np.mean((dpd_lang["velocity_profile_x"] - dpd_lang["expected_linear_vx"]) ** 2)))

print(f"Pairwise thermostat : momentum_drift = {dpd_true['momentum_drift_norm']:.3e} | vx RMSE = {rmse_vx_true:.4f}")
print(f"Drag on velocities  : momentum_drift = {dpd_lang['momentum_drift_norm']:.3e} | vx RMSE = {rmse_vx_lang:.4f}")

assert dpd_true["momentum_drift_norm"] < 1e-11
assert dpd_lang["momentum_drift_norm"] > 1.0
assert rmse_vx_lang > 2.0 * rmse_vx_true

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax1.plot(dpd_true["expected_linear_vx"], dpd_true["y_bins"], "k--", lw=1.8, label="Exact linear shear profile")
ax1.plot(dpd_true["velocity_profile_x"], dpd_true["y_bins"], "o-", color="#4d66b3", lw=2.2, label="Galilean-invariant pairwise DPD")
ax1.plot(dpd_lang["velocity_profile_x"], dpd_lang["y_bins"], "x-", color="#b82531", lw=2.1, label=r"Drag on particle velocities, $-\gamma\mathbf{v}_i$")
ax1.set_xlabel(r"Mean velocity $\langle v_x\rangle(y)$")
ax1.set_ylabel(r"$y$")
ax1.set_title(r"Mean velocity profile")
ax1.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)

ax2.bar(["Pairwise DPD\n(conserved)", "Drag on particle\nvelocities"], [max(dpd_true["momentum_drift_norm"], 1e-15), dpd_lang["momentum_drift_norm"]], color=["#4d3399", "#b82531"], width=0.46)
ax2.set_yscale("log")
ax2.set_ylabel("Drift of the total momentum")
ax2.set_title(r"Drift of the total momentum")
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** A drag $-\gamma \mathbf{v} _ i$ on each particle acts on the mean flow as well as on the thermal motion: it removes momentum (the drift is 9.3, against $3\times10^{-14}$ with the pairwise thermostat) and distorts the velocity profile (a root-mean-square deviation of 1.40 against 0.20). The pairwise drag $-\gamma w^2(\hat{\mathbf{e}} _ {ij}\cdot\mathbf{v} _ {ij})\hat{\mathbf{e}} _ {ij}$ depends on relative velocities alone, so it conserves momentum and is unchanged by a uniform translation of the system. A thermostat that subtracts an assumed linear profile before applying the drag is also wrong when the real profile is not linear, as in shear banding.''',
        "ex3_problem": r'''Write a function in NumPy that follows the Wyart–Cates flow curve at $\phi = 0.543$ ($\phi_0=0.64, \phi_m=0.55, \tau^{\ast}=18\text{ Pa}, \eta_f=0.01\text{ Pa}\cdot\text{s}$) while the shear rate is increased and then decreased, and compute the jump of the viscosity and the area of the hysteresis loop.''',
        "ex3_code": r'''heading("Exercise 3: hysteresis of the Wyart-Cates flow curve under controlled shear rate")


def wyart_cates_controlled_rate_sweep(
    phi: float = 0.543, phi_0: float = 0.64, phi_m: float = 0.55, tau_star: float = 18.0, eta_f: float = 0.01
) -> dict:
    """Follow the Wyart-Cates S-curve under ascending and descending controlled shear rate."""
    tau_dense = np.logspace(-0.4, 3.2, 3000)
    wc_ref = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(
        tau_dense, phi=phi, phi_0=phi_0, phi_m=phi_m, tau_star=tau_star, eta_f=eta_f
    )
    gd_s = wc_ref["shear_rate"]
    dg = np.diff(gd_s)
    idx_fold_lo = int(np.where(dg < 0.0)[0][0])
    idx_fold_hi = int(np.where(dg < 0.0)[0][-1] + 1)
    gd_up_crit = float(gd_s[idx_fold_lo])
    gd_dn_crit = float(gd_s[idx_fold_hi])

    gdot_sweep = np.geomspace(float(gd_s[10]), float(gd_s[-50]), 240)
    tau_up = np.where(
        gdot_sweep <= gd_up_crit,
        np.interp(gdot_sweep, gd_s[: idx_fold_lo + 1], tau_dense[: idx_fold_lo + 1]),
        np.interp(gdot_sweep, gd_s[idx_fold_hi:], tau_dense[idx_fold_hi:]),
    )
    tau_dn = np.where(
        gdot_sweep >= gd_dn_crit,
        np.interp(gdot_sweep, gd_s[idx_fold_hi:], tau_dense[idx_fold_hi:]),
        np.interp(gdot_sweep, gd_s[: idx_fold_lo + 1], tau_dense[: idx_fold_lo + 1]),
    )
    tau_upper_at_jump = float(np.interp(gd_up_crit, gd_s[idx_fold_hi:], tau_dense[idx_fold_hi:]))
    jump_factor = tau_upper_at_jump / float(tau_dense[idx_fold_lo])
    loop_area_pa_s = float(trapezoid(np.maximum(tau_dn - tau_up, 0.0), gdot_sweep))
    return {
        "tau_dense": tau_dense,
        "gd_s": gd_s,
        "gdot_sweep": gdot_sweep,
        "tau_up": tau_up,
        "tau_dn": tau_dn,
        "eta_up": tau_up / gdot_sweep,
        "eta_dn": tau_dn / gdot_sweep,
        "gd_dn_crit": gd_dn_crit,
        "gd_up_crit": gd_up_crit,
        "jump_factor": jump_factor,
        "loop_area_pa_s": loop_area_pa_s,
    }


sw = wyart_cates_controlled_rate_sweep()
tau_dense, gd_s, gdot_sweep = sw["tau_dense"], sw["gd_s"], sw["gdot_sweep"]
tau_up_branch, tau_dn_branch = sw["tau_up"], sw["tau_dn"]
eta_up_br, eta_dn_br = sw["eta_up"], sw["eta_dn"]
gd_dn_crit, gd_up_crit, jump_factor = sw["gd_dn_crit"], sw["gd_up_crit"], sw["jump_factor"]

print(f"Spinodal rate window [dot_gamma_down, dot_gamma_up] : [{gd_dn_crit:.2f}, {gd_up_crit:.2f}] 1/s")
print(f"Discontinuous viscosity jump factor at dot_gamma_up : {jump_factor:.2f}x")
print(f"Hysteresis loop area int (tau_down - tau_up) dgdot  : {sw['loop_area_pa_s']:.1f} Pa/s")

assert gd_up_crit > gd_dn_crit
assert jump_factor > 5.0
assert sw["loop_area_pa_s"] > 500.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.loglog(gd_s, tau_dense, "k:", lw=1.6, label="Stress-controlled S-curve (unstable middle)")
ax1.loglog(gdot_sweep, tau_up_branch, "-", color="#b82531", lw=2.3, label="Ascending rate sweep (upward DST jump)")
ax1.loglog(gdot_sweep, tau_dn_branch, "--", color="#4d66b3", lw=2.2, label="Descending rate sweep (hysteresis return)")
ax1.set_xlabel(r"Controlled shear rate $\dot{\gamma}$ [1/s]")
ax1.set_ylabel(r"Measured shear stress $\tau$ [Pa]")
ax1.set_title(r"Stress against rate")
ax1.legend(fontsize=7.8)

ax2.loglog(gdot_sweep, eta_up_br, "-", color="#b82531", lw=2.3, label=f"Up-sweep viscosity ({jump_factor:.1f}x discontinuous jump)")
ax2.loglog(gdot_sweep, eta_dn_br, "--", color="#4d66b3", lw=2.2, label="Down-sweep viscosity")
ax2.set_xlabel(r"Controlled shear rate $\dot{\gamma}$ [1/s]")
ax2.set_ylabel(r"Apparent viscosity $\eta$ [Pa$\cdot$s]")
ax2.set_title(r"Viscosity against rate ($\phi = 0.543$)")
ax2.legend(fontsize=7.9)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** The flow curve is S-shaped between the shear rates 13.97 and $20.05\ \mathrm{s}^{-1}$. When the rate is increased beyond the upper value the stress jumps to the upper branch, and the viscosity rises by a factor of 35; when the rate is decreased the stress stays on the upper branch down to the lower value, so that the two sweeps enclose a loop. Compare Lecture 8: there the stress decreases with rate over a range of rates and the fluid separates into bands at one stress, while here the rate decreases with stress, and a jump occurs when the rate is controlled.''',
    },
    {
        "num": r'''16''',
        "slug": r'''16_microrheology_stress_models''',
        "title": r'''16. Passive microrheology and a frame-invariant, thermodynamically consistent stress model''',
        "hook": r'''The moduli $G'(\omega)$ and $G''(\omega)$ of a sample of a few microlitres cannot be measured in a rheometer. Mason and Weitz (1995) showed that they can be obtained from the thermal motion of a small probe particle: the mean-square displacement of the probe is related to the modulus of the medium by a generalized Stokes–Einstein relation. The first half of this lecture simulates a probe in a viscoelastic medium and recovers the moduli.

The second half concerns stress models fitted to data. A neural network that maps the components of $\mathbf{C}$ to the components of the stress can fit its training data closely and still fail when the axes are rotated, because nothing in it expresses frame indifference. A model built on a tensor basis, as the derivative of a free energy with non-negative weights, is frame indifferent and has non-negative dissipation by construction. The data used in this lecture are synthetic.''',
        "objectives": [
            r'''Simulate a probe particle in a medium with several Maxwell modes, with one auxiliary variable for each mode.''',
            r'''Obtain $G'(\omega)$ and $G''(\omega)$ from the mean-square displacement $\langle\Delta x^2(t)\rangle$ with the local power-law form of the generalized Stokes–Einstein relation (Mason, 2000), and check $G''/G' = \tan(\pi\alpha/2)$ for a power law.''',
            r'''Write a stress model $\boldsymbol{\tau} _ p(\mathbf{C}) = 2\mathbf{C}\,\partial\psi/\partial\mathbf{C}$ on a tensor basis, with weights $w_k \geq 0$.''',
            r'''Compare this model with a network that maps components to components (`fit_naive_component_mlp`) under a rotation of the axes.''',
        ],
        "sec1_md": r'''## 1. A probe particle in a viscoelastic medium

A spherical probe of radius $a$, without inertia, moves in a medium that consists of a solvent of viscosity $\eta_s$ and $M$ Maxwell modes $(G_m, \tau_m)$. Its position obeys a generalized Langevin equation with a memory kernel. The equation is equivalent to a system of $M + 1$ equations without memory, in which each mode is a spring of stiffness $k_m = 6\pi a G_m$ whose other end $y_m$ moves against the friction $\zeta_m = k_m \tau_m$ (`microrheology_rheoml.simulate_gle_thermal_probe`):

$$
\zeta_s \frac{dx}{dt} = -\sum_{m=1}^{M} k_m (x - y_m) + \sqrt{2\zeta_s k_B T}\,\xi_0(t), \qquad \zeta_m \frac{dy_m}{dt} = k_m (x - y_m) + \sqrt{2\zeta_m k_B T}\,\xi_m(t)
$$

The system is linear. After a symmetrizing transformation with the friction matrix $\mathbf{K} = \operatorname{diag}(\zeta_s, \zeta_1, \dots, \zeta_M)$ its normal modes give the exact mean-square displacement $\langle \Delta x^2(t)\rangle$ and an exact update over a time step of any size, so that five decades of time can be covered. The mean-square displacement has three regimes, described by the local exponent $\alpha = d\ln\langle \Delta x^2\rangle/d\ln t$:
- Short times, $t \ll \eta_s / G_0$: diffusion in the solvent, $\langle\Delta x^2\rangle \approx 2(k_B T/\zeta_s)t$ and $\alpha \to 1$.
- Intermediate times, $\eta_s/G_0 \ll t \ll \tau _ {\max}$: the elastic modes hold the probe, the mean-square displacement has a plateau, and $\alpha \ll 1$.
- Long times, $t \gg \tau _ {\max}$: diffusion with the coefficient $D_\infty = k_B T / [6\pi a (\eta_s + \sum_m G_m\tau_m)]$, set by the zero-shear viscosity, and $\alpha \to 1$.''',
        "demo1_code": r'''heading("Demonstration 1: mean-square displacement of a probe over five decades of time")

t_lag = np.concatenate([[0.0], np.geomspace(1.0e-4, 10.0, 65)])
modes_gel = [(3.2, 0.18), (0.8, 1.50)]  # Two-mode viscoelastic network [Pa, s]
gle = microrheology_rheoml.simulate_gle_thermal_probe(
    modes_gel, t_lag, probe_radius_a=0.5e-6, kT=4.11e-21, eta_s=3.0e-3, n_probes=1200, seed=42
)

rel_err_msd = float(np.mean(np.abs(gle["msd_simulated"][1:] - gle["msd_exact"][1:]) / gle["msd_exact"][1:]))
alpha_curve = np.gradient(np.log(gle["msd_exact"][1:]), np.log(gle["t"][1:]))

print(f"Ensemble against exact normal-mode MSD mean relative error : {rel_err_msd:.4f}")
print(f"Minimum subdiffusive caging slope min d(ln MSD)/d(ln t): {np.min(alpha_curve):.4f}")
print(f"Terminal logarithmic slope at t = 10 s                 : {alpha_curve[-1]:.4f}")

assert rel_err_msd < 0.08
assert float(np.min(alpha_curve)) < 0.22
assert alpha_curve[-1] > 0.85

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.loglog(gle["t"][1:], gle["msd_exact"][1:] * 1e12, "k-", lw=2.3, label="Exact (generalized Langevin equation)")
ax1.loglog(gle["t"][1::3], gle["msd_simulated"][1::3] * 1e12, "o", ms=4.5, color="#4d66b3", label="Simulated probes (N = 1200)")
ax1.set_xlabel(r"Lag time $t$ [s]")
ax1.set_ylabel(r"Mean-square displacement $\langle\Delta x^2\rangle$ [$\mu$m$^2$]")
ax1.set_title(r"Mean-square displacement")
ax1.legend(fontsize=8.1)

ax2.semilogx(gle["t"][1:], alpha_curve, color="#b82531", lw=2.3, label=r"Logarithmic slope $\alpha(t) = d\ln\langle\Delta x^2\rangle / d\ln t$")
ax2.axhline(1.0, color="k", ls=":", lw=1.2, label=r"Viscous diffusion limit ($\alpha = 1$)")
ax2.axhline(0.0, color="#5b6570", ls="--", lw=1.2, label=r"Elastic solid ($\alpha = 0$)")
ax2.set_xlabel(r"Lag time $t$ [s]")
ax2.set_ylabel(r"Subdiffusive exponent $\alpha(t)$")
ax2.set_title(r"Its logarithmic slope")
ax2.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. Moduli from the mean-square displacement

The moduli follow from the Laplace transform of the mean-square displacement, which is difficult to compute from noisy data. Mason (2000) approximated the $d$-dimensional mean-square displacement $\langle\Delta r^2(t)\rangle$ (equal to $\langle\Delta x^2(t)\rangle$ for $d = 1$) around the time $t = 1/\omega$ by a power law, $\langle\Delta r^2(t)\rangle \sim t^{\alpha(\omega)}$ with $\alpha(\omega) = \left.\frac{d\ln\langle\Delta r^2(t)\rangle}{d\ln t}\right| _ {t=1/\omega}$ between 0 and 1. This gives algebraic formulas for the moduli, in $d = 1$, 2 or 3 tracked dimensions:

$$
\lvert G^{\ast}(\omega)\rvert = \frac{d\,k_B T}{3\pi a \langle\Delta r^2(1/\omega)\rangle \Gamma\!\big(1 + \alpha(\omega)\big)}, \qquad G'(\omega) = \lvert G^{\ast}(\omega)\rvert\cos\!\left(\frac{\pi\alpha(\omega)}{2}\right), \qquad G''(\omega) = \lvert G^{\ast}(\omega)\rvert\sin\!\left(\frac{\pi\alpha(\omega)}{2}\right)
$$

The formulas give $\tan\delta(\omega) = G''(\omega)/G'(\omega) = \tan(\pi\alpha(\omega)/2)$. Where $\alpha \to 0$ (the plateau), $G' \gg G''$ and the medium responds as an elastic solid; where $\alpha \to 1$ (diffusion), $G'' \gg G'$ and it responds as a viscous liquid.''',
        "demo2_code": r'''heading("Demonstration 2: moduli from the generalized Stokes-Einstein relation against the exact moduli")

gser_ex = microrheology_rheoml.mason_gser_moduli(gle["t"][1:], gle["msd_exact"][1:], probe_radius_a=0.5e-6, kT=4.11e-21, dim=1)
gser_sim = microrheology_rheoml.mason_gser_moduli(gle["t"][1:], gle["msd_simulated"][1:], probe_radius_a=0.5e-6, kT=4.11e-21, dim=1)

om = gser_ex["omega"]
gp_mech = sum(g * ((om * tau) ** 2) / (1.0 + (om * tau) ** 2) for g, tau in modes_gel)
gpp_mech = 3.0e-3 * om + sum(g * (om * tau) / (1.0 + (om * tau) ** 2) for g, tau in modes_gel)

plat_mask = (om > 12.0) & (om < 80.0)
plat_rel_err = float(np.mean(np.abs(gser_ex["G_prime"][plat_mask] - gp_mech[plat_mask]) / gp_mech[plat_mask]))

print(f"Local Kramers-Kronig |G''/G' - tan(pi*alpha/2)| error : {gser_ex['kramers_kronig_tan_err']:.3e}")
print(f"Plateau storage modulus G'(omega) mean error against exact : {plat_rel_err:.4f}")
print(f"Terminal regime liquid check G''(0.2) > G'(0.2)       : {gser_ex['G_double_prime'][3]:.3f} > {gser_ex['G_prime'][3]:.3f} Pa")

assert gser_ex["kramers_kronig_tan_err"] < 1e-13
assert plat_rel_err < 0.12
assert bool(np.all(gser_ex["G_prime"][plat_mask] > gser_ex["G_double_prime"][plat_mask]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.loglog(om, gp_mech, "k-", lw=2.1, label=r"Exact mechanical $G'$($\omega$)")
ax1.loglog(om, gpp_mech, "k--", lw=1.9, label=r"Exact mechanical $G''$($\omega$)")
ax1.loglog(om[::2], gser_ex["G_prime"][::2], "o", ms=4.5, color="#4d66b3", label=r"Mason GSER $G'$($\omega$) [exact MSD]")
ax1.loglog(om[::2], gser_ex["G_double_prime"][::2], "s", ms=4.2, color="#b82531", label=r"Mason GSER $G''$($\omega$) [exact MSD]")
ax1.set_xlabel(r"Angular frequency $\omega = 1/t$ [rad/s]")
ax1.set_ylabel("Viscoelastic moduli $G'$, $G''$ [Pa]")
ax1.set_title(r"Moduli from the exact displacement")
ax1.legend(fontsize=7.8)

ax2.loglog(om, gp_mech, "k-", lw=1.8, alpha=0.7, label=r"Exact $G'$($\omega$)")
ax2.loglog(gser_sim["omega"][::2], gser_sim["G_prime"][::2], "^", ms=4.5, color="#4d3399", label="Finite ensemble, GSER $G'$")
ax2.loglog(gser_sim["omega"][::2], gser_sim["G_double_prime"][::2], "v", ms=4.5, color="#e48066", label="Finite ensemble, GSER $G''$")
ax2.set_xlabel(r"Angular frequency $\omega$ [rad/s]")
ax2.set_ylabel("Recovered moduli [Pa]")
ax2.set_title(r"Moduli from the simulated displacement")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. A stress model on a tensor basis with non-negative weights

Suppose that simulations of the microstructure provide pairs $\lbrace (\mathbf{C}^{(n)}, \boldsymbol{\tau} _ p^{(n)}) \rbrace _ {n=1}^N$ of the conformation tensor and the polymer stress. A function $\boldsymbol{\tau} _ p(\mathbf{C})$ fitted to them should satisfy three conditions, for every positive definite $\mathbf{C}$ and every rotation $\mathbf{Q}$:

1. Zero stress at equilibrium and symmetry: $\boldsymbol{\tau} _ p(\mathbf{I}) = \mathbf{0}$ and $\boldsymbol{\tau} _ p^\top = \boldsymbol{\tau} _ p$.
2. Frame indifference: $\boldsymbol{\tau} _ p(\mathbf{Q}\mathbf{C}\mathbf{Q}^\top) = \mathbf{Q}\boldsymbol{\tau} _ p(\mathbf{C})\mathbf{Q}^\top$.
3. Non-negative dissipation (Grmela and Öttinger, 1997). If the stress is derived from a free energy that is a sum of convex functions of the invariants with non-negative weights, $\psi(I_1, I_2, \det\mathbf{C}) = \sum _ {k=1}^K w_k \phi_k(\mathbf{C})$ with $w_k \geq 0$, through

$$
\boldsymbol{\tau}_p(\mathbf{C}) = 2\,\mathbf{C}\frac{\partial \psi}{\partial \mathbf{C}} = w_1(\mathbf{C}-\mathbf{I}) + w_2(\operatorname{tr}\mathbf{C}-d)\mathbf{C} + w_3(\mathbf{C}^2-\mathbf{C}) + w_4(\operatorname{tr}\mathbf{C}-d)^3\mathbf{C}, \qquad w_k \geq 0
$$

then the dissipation, which is proportional to $\operatorname{tr}\!\big(\boldsymbol{\tau} _ p(\mathbf{I} - \mathbf{C}^{-1})\big)$, is non-negative for every positive definite $\mathbf{C}$.''',
        "demo3_code": r'''heading("Demonstration 3: fit of a tensor-basis stress model to synthetic data")

rng_tc = np.random.default_rng(77)
n_samples = 64
C_data = np.zeros((n_samples, 3, 3))
tau_data = np.zeros((n_samples, 3, 3))
true_w = np.array([2.40, 0.35, 0.18, 0.04])

# Generate training data restricted to small angles near laboratory shear axes (+/- 6 deg) with slight measurement noise:
for i in range(n_samples):
    ev = np.array([rng_tc.uniform(1.1, 4.2), rng_tc.uniform(0.42, 0.95), rng_tc.uniform(0.65, 1.15)])
    th = rng_tc.uniform(-0.10, 0.10)
    Qr = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    Ci = (Qr * ev[None, :]) @ Qr.T
    s1 = float(np.trace(Ci)) - 3.0
    noise = rng_tc.normal(0.0, 0.015, size=(3, 3))
    noise = 0.5 * (noise + noise.T)
    C_data[i] = Ci
    tau_data[i] = (
        true_w[0] * (Ci - np.eye(3))
        + true_w[1] * s1 * Ci
        + true_w[2] * (Ci @ Ci - Ci)
        + true_w[3] * (s1**3) * Ci
        + noise
    )

tc_fit = microrheology_rheoml.fit_thermodynamic_tensor_rheoml(C_data, tau_data)
print(f"True basis weights w_true    : {true_w}")
print(f"Learned NNLS weights w_hat   : {np.round(tc_fit['weights'], 4)}")
print(f"Training R^2 score           : {tc_fit['r2_score']:.6f}")
print(f"SO(3) equivariance error     : {tc_fit['rotation_equivariance_err']:.3e}")
print(f"Min Clausius-Duhem rate >= 0 : {tc_fit['min_dissipation_rate']:.4f} (admissible = {tc_fit['is_thermodynamically_admissible']})")

assert tc_fit["r2_score"] > 0.999
assert tc_fit["is_thermodynamically_admissible"]
assert np.linalg.norm(tc_fit["weights"] - true_w) < 0.05

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
ax1.scatter(tau_data.ravel(), tc_fit["predicted_tau"].ravel(), s=16, alpha=0.65, color="#4d66b3", label=rf"Tensor-basis model ($R^2 = {tc_fit['r2_score']:.5f}$)")
lims = [float(np.min(tau_data)), float(np.max(tau_data))]
ax1.plot(lims, lims, "k--", lw=1.6, label=r"$y = x$")
ax1.set_xlabel(r"Ground-truth noisy stress components $\tau_{ij}$ [Pa]")
ax1.set_ylabel("Tensor-basis model predicted stress components [Pa]")
ax1.set_title(r"Fitted against given stress components")
ax1.legend(fontsize=8.2)

x_idx = np.arange(4)
ax2.bar(x_idx - 0.17, true_w, width=0.34, color="#4d3399", label="Ground-truth potential weights")
ax2.bar(x_idx + 0.17, tc_fit["weights"], width=0.34, color="#4d66b3", label=r"Fitted weights ($w_k \geq 0$)")
ax2.set_xticks(x_idx, [r"$\mathbf{C}-\mathbf{I}$", r"$(I_1-3)\mathbf{C}$", r"$\mathbf{C}^2-\mathbf{C}$", r"$(I_1-3)^3\mathbf{C}$"])
ax2.set_ylabel("Potential coefficient $w_k$ [Pa]")
ax2.set_title(r"Weights of the four basis tensors")
ax2.legend(fontsize=8.1)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. Rotation of the axes: tensor-basis model against component-wise network

The function `fit_thermodynamic_tensor_rheoml` is now compared with a network that maps the nine components $C _ {ij}$ to the nine components $\tau _ {ij}$ (`fit_naive_component_mlp`). Both are fitted to the same synthetic data `C_data, tau_data`, in which the principal axes of $\mathbf{C}$ are close to the coordinate axes, and both have a small error on these data. The demonstration then rotates the principal axes by an angle $\theta$ between $0^\circ$ and $180^\circ$, as happens to a fluid element along a curved streamline, and measures how far each model departs from $\boldsymbol{\tau} _ p(\mathbf{Q}\mathbf{C}\mathbf{Q}^\top) = \mathbf{Q}\boldsymbol{\tau} _ p(\mathbf{C})\mathbf{Q}^\top$.''',
        "demo4_code": r'''heading("Demonstration 4: rotation of the axes from 0 to 180 degrees")

mlp_fn = microrheology_rheoml.fit_naive_component_mlp(C_data, tau_data, hidden_dim=24, seed=77)
pred_mlp_train = mlp_fn(C_data)
r2_mlp_train = 1.0 - float(np.sum((tau_data - pred_mlp_train) ** 2) / np.sum((tau_data - np.mean(tau_data)) ** 2))

C_probe = np.diag([3.9, 0.48, 0.85])
angles_deg = np.linspace(0.0, 180.0, 46)
eq_err_tc, eq_err_mlp = [], []
for deg in angles_deg:
    rad = math.radians(float(deg))
    Qr = np.array([[math.cos(rad), -math.sin(rad), 0.0], [math.sin(rad), math.cos(rad), 0.0], [0.0, 0.0, 1.0]])
    C_rot = Qr @ C_probe @ Qr.T
    eq_err_tc.append(float(np.linalg.norm(tc_fit["predict_fn"](C_rot) - Qr @ tc_fit["predict_fn"](C_probe) @ Qr.T, ord="fro")) + 1e-16)
    eq_err_mlp.append(float(np.linalg.norm(mlp_fn(C_rot) - Qr @ mlp_fn(C_probe) @ Qr.T, ord="fro")) + 1e-16)

idx_42 = int(np.argmin(np.abs(angles_deg - 42.0)))
print(f"Component-wise network in-frame training R^2          : {r2_mlp_train:.5f} (data aligned with the axes)")
print(f"Equivariance error at ~42 deg: MLP = {eq_err_mlp[idx_42]:.4f} Pa against tensor-basis model = {eq_err_tc[idx_42]:.2e} Pa")

assert r2_mlp_train > 0.99
assert eq_err_mlp[idx_42] > 0.25
assert max(eq_err_tc) < 1e-12

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.semilogy(angles_deg, eq_err_mlp, color="#b82531", lw=2.3, label="Component-wise network")
ax1.semilogy(angles_deg, eq_err_tc, color="#4d66b3", lw=2.3, label="Tensor-basis model (below $10^{-14}$)")
ax1.axvline(42.0, color="k", ls=":", lw=1.3, label="Rotation by 42 degrees")
ax1.set_xlabel(r"Observer rotation angle $\theta$ [degrees]")
ax1.set_ylabel("Departure from frame indifference [Pa]")
ax1.set_title(r"Error of rotational equivariance")
ax1.legend(fontsize=7.9)

# Unseen uniaxial elongation stretch lambda_ext in [1.0, 2.2] oriented at 42 degrees
lams_ext = np.linspace(1.0, 2.1, 30)
rad42 = math.radians(42.0)
Q42 = np.array([[math.cos(rad42), -math.sin(rad42), 0.0], [math.sin(rad42), math.cos(rad42), 0.0], [0.0, 0.0, 1.0]])
n1_true_42, n1_tc_42, n1_mlp_42 = [], [], []
for le in lams_ext:
    C_u = np.diag([le**2, 1.0 / le, 1.0 / le])
    s1 = float(np.trace(C_u)) - 3.0
    tau_u_true = true_w[0] * (C_u - np.eye(3)) + true_w[1] * s1 * C_u + true_w[2] * (C_u @ C_u - C_u) + true_w[3] * (s1**3) * C_u
    C_u42 = Q42 @ C_u @ Q42.T
    tau_tc_u = Q42.T @ tc_fit["predict_fn"](C_u42) @ Q42
    tau_mlp_u = Q42.T @ mlp_fn(C_u42) @ Q42
    n1_true_42.append(float(tau_u_true[0, 0] - tau_u_true[1, 1]))
    n1_tc_42.append(float(tau_tc_u[0, 0] - tau_tc_u[1, 1]))
    n1_mlp_42.append(float(tau_mlp_u[0, 0] - tau_mlp_u[1, 1]))

ax2.plot(lams_ext, n1_true_42, "k-", lw=2.3, label="Exact rotated uniaxial tension")
ax2.plot(lams_ext[::2], n1_tc_42[::2], "o", ms=5.0, color="#4d66b3", label="Tensor-basis model prediction at 42 degrees")
ax2.plot(lams_ext, n1_mlp_42, "--", color="#b82531", lw=2.1, label="Component-wise network prediction at 42 degrees")
ax2.set_xlabel(r"Uniaxial stretch ratio $\lambda_E$")
ax2.set_ylabel(r"Principal tensile stress difference $\tau_{11}$ - $\tau_{22}$ [Pa]")
ax2.set_title(r"Uniaxial extension rotated by 42°")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm: Mason's relation for a power-law medium

The cell below prints the source of `microrheology_rheoml.mason_gser_moduli` and checks it on a medium with a power-law mean-square displacement, for which Mason's relation is exact.

### Check against the package

In a medium at the gel point the mean-square displacement of a probe is a power law at all times, $\langle\Delta x^2(t)\rangle = A t^\alpha$ with $0 < \alpha < 1$, and the moduli are known in closed form:

$$
G'(\omega) = \frac{k_B T}{3\pi a A\,\Gamma(1+\alpha)}\omega^\alpha \cos\!\left(\frac{\pi\alpha}{2}\right), \qquad G''(\omega) = \frac{k_B T}{3\pi a A\,\Gamma(1+\alpha)}\omega^\alpha \sin\!\left(\frac{\pi\alpha}{2}\right)
$$

Because $\ln\langle\Delta x^2(t)\rangle = \ln A + \alpha\ln t$ is linear in $\ln t$, the local power-law approximation is exact for such a medium, and the function reproduces these moduli to rounding error ($< 10^{-14}$).''',
        "inside_code": r'''heading("Inside the algorithm: Mason's relation for a power-law medium")
print(show_source(microrheology_rheoml.mason_gser_moduli))

alpha_gel = 0.62
A_gel = 2.5e-13
a_p, kT_p = 0.5e-6, 4.11e-21
t_pow = np.geomspace(1e-3, 1e1, 41)
msd_pow = A_gel * (t_pow**alpha_gel)

gser_gel = microrheology_rheoml.mason_gser_moduli(t_pow, msd_pow, probe_radius_a=a_p, kT=kT_p, dim=1)
om_g = gser_gel["omega"]
pref = kT_p / (3.0 * math.pi * a_p * A_gel * math.gamma(1.0 + alpha_gel))
gp_exact_gel = pref * (om_g**alpha_gel) * math.cos(0.5 * math.pi * alpha_gel)
gpp_exact_gel = pref * (om_g**alpha_gel) * math.sin(0.5 * math.pi * alpha_gel)

err_gp_gel = float(np.max(np.abs(gser_gel["G_prime"] - gp_exact_gel)))
err_gpp_gel = float(np.max(np.abs(gser_gel["G_double_prime"] - gpp_exact_gel)))
print(f"Critical gel (alpha = {alpha_gel}) |G'_GSER - G'_exact|_inf   : {err_gp_gel:.3e} Pa")
print(f"Critical gel (alpha = {alpha_gel}) |G''_GSER - G''_exact|_inf : {err_gpp_gel:.3e} Pa")

assert np.allclose(gser_gel["G_prime"], gp_exact_gel, rtol=1e-13, atol=1e-14)
assert np.allclose(gser_gel["G_double_prime"], gpp_exact_gel, rtol=1e-13, atol=1e-14)''',
        "check_code": r'''heading("Self-check for the exercises")
assert rel_err_msd < 0.08
assert gser_ex["kramers_kronig_tan_err"] < 1e-13
assert tc_fit["is_thermodynamically_admissible"]
assert eq_err_mlp[idx_42] > 0.25 and max(eq_err_tc) < 1e-12
assert err_gp_gel < 1e-12
print("All checks passed.")''',
        "ex1_problem": r'''A probe of radius $a = 0.5\,\mu\text{m}$ at $k_B T = 4.11\times 10^{-21}\text{ J}$ moves in one dimension in a medium with one Maxwell mode and a solvent ($G_0 = 4.0\text{ Pa}, \tau_1 = 0.25\text{ s}, \eta_s = 2\times 10^{-3}\text{ Pa}\cdot\text{s}$). Derive the plateau of the mean-square displacement at intermediate times, $\langle\Delta x^2\rangle _ {\mathrm{plat}} = k_B T / (3\pi a G_0)$, and its slope at long times, $2 D_\infty = 2 k_B T / [6\pi a (\eta_s + G_0\tau_1)]$, and compare both with `simulate_gle_thermal_probe`.''',
        "ex1_code": r'''heading("Exercise 1: plateau and long-time slope of the mean-square displacement")

a_j, kT_j, es_j = 0.5e-6, 4.11e-21, 2.0e-3
G0_j, tau1_j = 4.0, 0.25
t_j = np.concatenate([[0.0], np.geomspace(1e-4, 25.0, 120)])
gle_j = microrheology_rheoml.simulate_gle_thermal_probe([(G0_j, tau1_j)], t_j, probe_radius_a=a_j, kT=kT_j, eta_s=es_j, n_probes=1500, seed=11)

# Equipartition: at t >> zeta_s/k_1 and t << tau_1, bath dashpot y_1 is frozen at initial thermal spread N(0, kT/k_1)
# AND x equilibrates to y_1 with thermal variance kT/k_1 -> <x^2>_plat = 2 * (kT / k_1) = kT / (3 * pi * a * G_0)
msd_plat_exact = kT_j / (3.0 * math.pi * a_j * G0_j)
D_inf_exact = kT_j / (6.0 * math.pi * a_j * (es_j + G0_j * tau1_j))

idx_plat = int(np.argmin(np.abs(gle_j["t"] - 0.012)))
slope_long = float((gle_j["msd_exact"][-1] - gle_j["msd_exact"][-10]) / (gle_j["t"][-1] - gle_j["t"][-10]))

print(f"Analytical 1-D caging plateau kT/(3*pi*a*G0) : {msd_plat_exact*1e12:.5f} um^2 against GLE(12 ms) = {gle_j['msd_exact'][idx_plat]*1e12:.5f} um^2")
print(f"Analytical terminal slope 2*D_inf            : {2*D_inf_exact*1e12:.5f} um^2/s against GLE(25 s) = {slope_long*1e12:.5f} um^2/s")

assert math.isclose(gle_j["msd_exact"][idx_plat], msd_plat_exact, rel_tol=0.08)
assert math.isclose(slope_long, 2.0 * D_inf_exact, rel_tol=1e-3)

fig, ax = plt.subplots(figsize=(7.4, 4.1))
ax.loglog(gle_j["t"][1:], gle_j["msd_exact"][1:] * 1e12, "k-", lw=2.3, label="Exact (generalized Langevin equation)")
ax.loglog(gle_j["t"][1::3], gle_j["msd_simulated"][1::3] * 1e12, "o", ms=4.2, color="#4d66b3", label="Simulated Brownian probes")
ax.axhline(msd_plat_exact * 1e12, color="#b82531", ls="--", lw=1.8, label=r"Plateau $k_BT/(3\pi a G_0)$")
ax.loglog(gle_j["t"][40:], 2.0 * D_inf_exact * gle_j["t"][40:] * 1e12, ":", color="#4d3399", lw=2.2, label=r"Long-time diffusion $2D_\infty t$")
ax.set_xlabel(r"Lag time $t$ [s]")
ax.set_ylabel(r"Mean-square displacement $\langle\Delta x^2\rangle$ [$\mu$m$^2$]")
ax.set_title(r"Mean-square displacement in a single-mode medium")
ax.legend(fontsize=8.0)
plt.show()''',
        "ex1_explain": r'''**Explanation.** The Maxwell mode acts on the probe as a spring of stiffness $k_1 = 6\pi a G_0$ attached to a point $y_1$ that itself relaxes. At intermediate times the probe has equilibrated in the spring and the attachment point has not yet moved, so that $x \approx y_1(0) + \delta x$ with $\langle\delta x^2\rangle = k_B T/k_1$. The simulation starts with $x(0)=0$ and with $y_1(0)$ drawn from its equilibrium distribution of variance $k_B T/k_1$; the plateau is therefore $2 k_B T / k_1 = k_B T / (3\pi a G_0)$, which is also the value given by the generalized Stokes–Einstein relation in one dimension. The simulation gives $2.3\times10^{-4}\ \mu\mathrm{m}^2$ at 12 ms against $2.2\times10^{-4}\ \mu\mathrm{m}^2$, and a long-time slope of $8.7\times10^{-4}\ \mu\mathrm{m}^2/\mathrm{s}$, equal to the formula to the two digits printed.''',
        "ex2_problem": r'''(1) Compare the error of `fit_naive_component_mlp` and of `fit_thermodynamic_tensor_rheoml` on test data in the frame of the training data and in a frame rotated by $42^\circ$. (2) Fit the weights of the tensor basis by ordinary least squares (`np.linalg.lstsq`, without the condition $w_k \geq 0$) to noisy synthetic data at small stretch, and evaluate the dissipation in uniaxial stretch, $\mathbf{C} = \operatorname{diag}(\lambda^2, 1/\lambda, 1/\lambda)$, for $\lambda$ between 1.1 and 3.2. Compare with the fit with non-negative weights.''',
        "ex2_code": r'''heading("Exercise 2: a rotated frame, and a fit without the constraint of non-negative weights")

# Part A: Self-contained axis-aligned training set -> 42-deg rotation failure of naive MLP vs TC-RheoML:
rng_ex2 = np.random.default_rng(77)
C_ex2 = np.zeros((56, 3, 3))
tau_ex2 = np.zeros((56, 3, 3))
for idx_s in range(56):
    ev_s = np.array([rng_ex2.uniform(1.1, 4.2), rng_ex2.uniform(0.42, 0.95), rng_ex2.uniform(0.65, 1.15)])
    th_s = rng_ex2.uniform(-0.10, 0.10)
    Qr_s = np.array([[math.cos(th_s), -math.sin(th_s), 0.0], [math.sin(th_s), math.cos(th_s), 0.0], [0.0, 0.0, 1.0]])
    Ci_s = (Qr_s * ev_s[None, :]) @ Qr_s.T
    C_ex2[idx_s] = Ci_s
    tau_ex2[idx_s] = 2.40 * (Ci_s - np.eye(3)) + 0.35 * (float(np.trace(Ci_s)) - 3.0) * Ci_s + 0.18 * (Ci_s @ Ci_s - Ci_s)

tc_ex2 = microrheology_rheoml.fit_thermodynamic_tensor_rheoml(C_ex2, tau_ex2)
mlp_ex2 = microrheology_rheoml.fit_naive_component_mlp(C_ex2, tau_ex2, hidden_dim=24, seed=77)

rad42 = math.radians(42.0)
Q42 = np.array([[math.cos(rad42), -math.sin(rad42), 0.0], [math.sin(rad42), math.cos(rad42), 0.0], [0.0, 0.0, 1.0]])
C_rot42 = np.einsum("ij,njk,lk->nil", Q42, C_ex2, Q42)
tau_rot42 = np.einsum("ij,njk,lk->nil", Q42, tau_ex2, Q42)

rmse_mlp_0 = float(np.sqrt(np.mean((mlp_ex2(C_ex2) - tau_ex2) ** 2)))
rmse_mlp_42 = float(np.sqrt(np.mean((mlp_ex2(C_rot42) - tau_rot42) ** 2)))
rmse_tc_42 = float(np.sqrt(np.mean((tc_ex2["predict_fn"](C_rot42) - tau_rot42) ** 2)))

# Part B: Unconstrained OLS on noisy small-stretch Neo-Hookean data -> negative cubic weight w_4 < 0
rng_n = np.random.default_rng(5)
C_small = np.array([np.diag([1.0 + 0.25 * k, 0.92, 0.95]) for k in range(1, 9)])
tau_noisy = 2.0 * (C_small - np.eye(3)[None, :, :])
# Perturb largest training sample downward so unconstrained polynomial fit bends downward (w_4 < 0):
tau_noisy[-1] -= 0.45 * C_small[-1]
_, T_st = microrheology_rheoml._basis_potentials_and_stresses(C_small)
X_ols = np.transpose(T_st, (0, 2, 3, 1)).reshape(-1, 4)
w_ols, *_ = np.linalg.lstsq(X_ols, tau_noisy.reshape(-1), rcond=None)
tc_safe = microrheology_rheoml.fit_thermodynamic_tensor_rheoml(C_small, tau_noisy)

lams_hi = np.linspace(1.1, 3.2, 40)
diss_ols, diss_nnls = [], []
for lv in lams_hi:
    Ch = np.diag([lv**2, 1.0 / lv, 1.0 / lv])
    _, Ts_h = microrheology_rheoml._basis_potentials_and_stresses(Ch[None, :, :])
    tau_o = np.tensordot(Ts_h[0], w_ols, axes=([0], [0]))
    tau_n = tc_safe["predict_fn"](Ch)
    cinv = np.linalg.inv(Ch)
    diss_ols.append(float(np.sum(tau_o * (np.eye(3) - cinv))))
    diss_nnls.append(float(np.sum(tau_n * (np.eye(3) - cinv))))

print(f"Component-wise network RMSE: 0 deg = {rmse_mlp_0:.4f} Pa -> 42 deg = {rmse_mlp_42:.4f} Pa ({rmse_mlp_42/rmse_mlp_0:.1f}x jump)")
print(f"Tensor-basis model     RMSE: 42 deg = {rmse_tc_42:.4f} Pa (invariant)")
print(f"Unconstrained OLS weights : {np.round(w_ols, 3)} -> min dissipation = {min(diss_ols):.2f} (negative)")
print(f"Tensor-basis model NNLS weights    : {np.round(tc_safe['weights'], 3)} -> min dissipation = {min(diss_nnls):.2f} (non-negative)")

assert rmse_mlp_42 > 15.0 * rmse_mlp_0
assert min(diss_ols) < -1.0
assert min(diss_nnls) >= 0.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
ax1.bar(["Network,\nnot rotated", "Network,\nrotated 42 degrees", "Tensor-basis model,\nrotated 42 degrees"], [rmse_mlp_0, rmse_mlp_42, rmse_tc_42], color=["#99cce6", "#b82531", "#4d66b3"], width=0.48)
ax1.set_ylabel("Stress prediction RMSE [Pa]")
ax1.set_title(r"Error before and after rotation")

ax2.plot(lams_hi, diss_ols, "--", color="#b82531", lw=2.2, label="Unconstrained least squares (negative dissipation)")
ax2.plot(lams_hi, diss_nnls, "-", color="#4d3399", lw=2.3, label=r"Tensor-basis model, $w_k \geq 0$")
ax2.axhline(0.0, color="k", ls=":", lw=1.3)
ax2.set_xlabel(r"Extrapolated uniaxial stretch $\lambda_E$")
ax2.set_ylabel(r"Dissipation measure $\mathrm{tr}[\tau_p(\mathbf{I}-\mathbf{C}^{-1})]$")
ax2.set_title(r"Dissipation in extrapolation")
ax2.legend(fontsize=7.9)
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The network that maps components to components has an error of 0.005 Pa in the frame of its training data and 1.50 Pa after a rotation by $42^\circ$, 310 times larger: nothing in it expresses that the stress must rotate with the conformation tensor. The tensor-basis model has this property by construction, and its error does not change. The unconstrained fit returns the weights (1.628, 0.190, 0.160, $-0.119$); the negative weight of the highest term has no visible effect at small stretch and makes the dissipation negative at large stretch, down to $-412$ at $\lambda = 3.2$. The fit with non-negative weights returns (1.794, 0, 0, 0), and its dissipation stays positive (the smallest value is 0.10). A stress model with negative dissipation inside a flow solver adds energy to the flow.''',
        "ex3_problem": r'''Combine the log-conformation equation with a fitted stress model. Generate training data with `entangled_tubes.solve_fenep_fenecr(..., b_ext=28.0, variant="fenep")` at the shear rates $\dot{\gamma} \in \lbrace 1.0, 2.5 \rbrace$, fit the tensor-basis model for $\boldsymbol{\tau} _ p(\mathbf{C})$, then integrate $d\boldsymbol{\Psi}/dt$ at the shear rate $\dot{\gamma} = 3.4$, which is outside the training data, with the relaxation term $-(\boldsymbol{\tau} _ p(\mathbf{C})/G_0)/\lambda$, and compare with the FENE-P model.''',
        "ex3_code": r'''heading("Exercise 3: the log-conformation equation with a fitted stress model")

t_tr = np.linspace(0.0, 5.0, 121)
snaps_C, snaps_tau = [], []
for g_tr in [1.0, 2.5]:
    L_g = np.array([[0.0, g_tr, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    fp_tr = entangled_tubes.solve_fenep_fenecr(lambda _t, L=L_g: L, t_tr, lam=1.0, eta_p=2.0, b_ext=28.0, variant="fenep")
    snaps_C.append(fp_tr["C"][1::3])
    snaps_tau.append(fp_tr["tau_p"][1::3])

C_tr_all = np.concatenate(snaps_C, axis=0)
tau_tr_all = np.concatenate(snaps_tau, axis=0)
tc_fenep = microrheology_rheoml.fit_thermodynamic_tensor_rheoml(C_tr_all, tau_tr_all)

# Integrate unseen startup shear at gdot_test = 3.4 in Log-Conformation space using learned TC-RheoML stress
g_test = 3.4
L_test_m = np.array([[0.0, g_test, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
fp_truth = entangled_tubes.solve_fenep_fenecr(lambda _t: L_test_m, t_tr, lam=1.0, eta_p=2.0, b_ext=28.0, variant="fenep")

G0_est = float(np.sum(tc_fenep["weights"][:1]))  # Leading Neo-Hookean modulus ~ G0
G0_true = 2.0  # eta_p / lam

def rhs_hybrid_psi(Psi_m: np.ndarray) -> np.ndarray:
    C_m = tensors_kinematics.exp_conformation(Psi_m)
    dec = tensors_kinematics.log_conformation_decompose(C_m, L_test_m)
    tau_pred = tc_fenep["predict_fn"](C_m)
    # In FENE-P, dC/dt_rel = -(tau_p / G0) / lam
    rel_C = -tau_pred / G0_true
    ev, R = dec["eigenvalues"], dec["eigenvectors"]
    rel_psi = R @ ((1.0 / ev)[:, None] * (R.T @ rel_C @ R)) @ R.T
    out = dec["dPsi_dt_kinematic"] + 0.5 * (rel_psi + rel_psi.T)
    return 0.5 * (out + out.T)

Psi_cur = np.zeros((3, 3))
tau_hyb = np.zeros((t_tr.size, 3, 3))
for k in range(t_tr.size - 1):
    dt = float(t_tr[k + 1] - t_tr[k])
    k1 = rhs_hybrid_psi(Psi_cur)
    k2 = rhs_hybrid_psi(Psi_cur + 0.5 * dt * k1)
    Psi_cur = Psi_cur + dt * k2
    tau_hyb[k + 1] = tc_fenep["predict_fn"](tensors_kinematics.exp_conformation(Psi_cur))

rel_err_txy = float(np.linalg.norm(tau_hyb[:, 0, 1] - fp_truth["tau_p"][:, 0, 1]) / np.linalg.norm(fp_truth["tau_p"][:, 0, 1]))
rel_err_n1 = float(np.linalg.norm((tau_hyb[:, 0, 0] - tau_hyb[:, 1, 1]) - (fp_truth["tau_p"][:, 0, 0] - fp_truth["tau_p"][:, 1, 1])) / np.linalg.norm(fp_truth["tau_p"][:, 0, 0] - fp_truth["tau_p"][:, 1, 1]))

print(f"Tensor-basis model fit R^2 on FENE-P training trajectories : {tc_fenep['r2_score']:.5f}")
print(f"Unseen Wi = {g_test} start-up of shear stress rel L2 err  : {rel_err_txy:.4f}")
print(f"Unseen Wi = {g_test} startup N1(t) rel L2 err         : {rel_err_n1:.4f}")

assert tc_fenep["r2_score"] > 0.995
assert rel_err_txy < 0.08
assert rel_err_n1 < 0.10

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
ax1.plot(t_tr, fp_truth["tau_p"][:, 0, 1], "k-", lw=2.3, label=r"Exact FENE-P (unseen $\mathrm{Wi} = 3.4$)")
ax1.plot(t_tr[::3], tau_hyb[::3, 0, 1], "o", ms=4.5, color="#4d66b3", label="Log-conformation with tensor-basis model")
ax1.set_xlabel(r"Time $t$ [s]"); ax1.set_ylabel(r"Shear stress $\tau_{xy}(t)$ [Pa]")
ax1.set_title(r"Shear stress")
ax1.legend(fontsize=8.0)

ax2.plot(t_tr, fp_truth["tau_p"][:, 0, 0] - fp_truth["tau_p"][:, 1, 1], "k-", lw=2.3, label=r"Exact FENE-P $N_1(t)$")
ax2.plot(t_tr[::3], tau_hyb[::3, 0, 0] - tau_hyb[::3, 1, 1], "s", ms=4.5, color="#b82531", label="Log-conformation with tensor-basis model")
ax2.set_xlabel(r"Time $t$ [s]"); ax2.set_ylabel(r"First normal stress $N_1(t)$ [Pa]")
ax2.set_title(r"First normal stress difference")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** The kinematic part of the equation, $[\boldsymbol{\Omega},\boldsymbol{\Psi}] + 2\mathbf{B}$, is known exactly and is not fitted; only the function $\boldsymbol{\tau} _ p(\mathbf{C})$ is. The conformation tensor then stays positive definite, and the model frame indifferent, whatever the fit. The fit reproduces the training data ($R^2 = 1.00000$), and at the shear rate 3.4 the predicted start-up differs from the FENE-P model by 0.29 % in the shear stress and by 0.48 % in $N_1$ (relative $L_2$ norm). The test is a favourable one: the data come from a model whose stress is a function of $\mathbf{C}$ alone, and the new rate is 36 % above the largest rate of the training data.''',
    },
    {
        "num": r'''17''',
        "slug": r'''17_project_contraction_slit_screening''',
        "title": r'''17. Project: screening a contraction and slit-die design across scales''',
        "hook": r'''This project applies the methods of the book to one screening calculation. A polymer fluid is fed through a square duct into a slit with wavy walls, and the question is which operating conditions avoid five problems: a wrong description of the polymer at the molecular level; a feed duct that is blocked or has stagnant corners, if the fluid has a yield stress; shear banding or shear thickening in the slit; a velocity overshoot at start-up; and an elastic instability at the constriction.

The calculation has four stages and uses all nine modules of the package. All material parameters and all limits (for example the admissible value of the Pakdel–McKinley number) are assumed. The result illustrates how the methods fit together; it is not a design.''',
        "objectives": [
            r'''Stage 1: characterize the model polymer with Brownian dynamics (`brownian_chains`), a closure (`entangled_tubes`), the free energy (`tensors_kinematics`), microrheology and a fitted stress model (`microrheology_rheoml`).''',
            r'''Stage 2: check the feed duct for flow with the augmented Lagrangian method (`viscoplastic_admm`), and the fluid for shear banding (`shear_banding_instabilities`) and discontinuous shear thickening (`mesoscopic_suspensions_dpd`).''',
            r'''Stage 3: compute the start-up of flow in the slit and the flow through the constriction (`constants_benchmarks`, `viscoelastic_fvm_2d`).''',
            r'''Stage 4: map the pressure drop $\Delta P(\varepsilon, \mathrm{Wi})$ and the largest Pakdel–McKinley number $\mathcal{M} _ {\max}(\varepsilon, \mathrm{Wi})$, and select the conditions within the assumed limits.''',
        ],
        "sec1_md": r'''## 1. Stage 1: the model polymer

The first stage describes the model polymer with four of the methods of the book and checks that they agree with one another.

| Method | Module | What it provides |
| :--- | :--- | :--- |
| Probe microrheology (Lecture 16) | `microrheology_rheoml` | $G'(\omega)$, $G''(\omega)$ and the longest relaxation time $\lambda$ |
| Brownian dynamics of FENE dumbbells with a control variate (Lectures 3 and 4) | `brownian_chains` | the mean-square extension $\langle Q^2\rangle < b$ and the stress |
| FENE-P and Rolie-Poly models in the log-conformation form (Lectures 2, 6 and 7) | `entangled_tubes`, `tensors_kinematics` | $\det\mathbf{C} > 0$ and the free energy $\psi(\mathbf{C}) \geq 0$ |
| Tensor-basis stress model (Lecture 16) | `microrheology_rheoml` | a frame-indifferent function $\boldsymbol{\tau} _ p(\mathbf{C})$ with weights $w_k \geq 0$ |

The demonstration below applies these methods to the model polymer ($b = 36$).''',
        "demo1_code": r'''heading("Stage 1: the model polymer")

# 1. Passive thermal microrheology check of relaxation time lam = 0.45 s (matching BOGER_PIB timescale):
boger_p = constants_benchmarks.BENCHMARK_FLUIDS_DB["BOGER_PIB"]
t_probe = np.concatenate([[0.0], np.geomspace(1e-3, 6.0, 45)])
gle_cap = microrheology_rheoml.simulate_gle_thermal_probe(
    [(boger_p["eta_p_Pas"] / boger_p["lam_s"], boger_p["lam_s"])], t_probe, eta_s=0.02, n_probes=900, seed=12
)
gser_cap = microrheology_rheoml.mason_gser_moduli(gle_cap["t"][1:], gle_cap["msd_exact"][1:])

# 2. Semi-implicit FENE Brownian Dynamics against FENE-P Log-Conformation startup at Wi = 2.0 (b = 36):
t_cap = np.linspace(0.0, 4.0, 51)
L_sh_cap = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
bd_cap = brownian_chains.simulate_dumbbell_bd(lambda _t: L_sh_cap, t_cap, model="fene", b_ext=36.0, n_trajectories=700, control_variate=True, seed=7)
fp_cap = entangled_tubes.solve_fenep_fenecr(lambda _t: L_sh_cap, t_cap, lam=1.0, eta_p=1.0, b_ext=36.0, variant="fenep")
rp_cap = entangled_tubes.solve_rolie_poly(lambda _t: L_sh_cap, t_cap, G0=1.0, tau_d=1.0, tau_R=0.25, beta_ccr=0.5)

# 3. Verify SPD thermodynamics & calibrate frame-invariant TC-RheoML surrogate on FENE-P states:
spd_cap = tensors_kinematics.check_spd_conformation(fp_cap["C"][-1], G0=1.0)
tc_cap = microrheology_rheoml.fit_thermodynamic_tensor_rheoml(fp_cap["C"][2:], fp_cap["tau_p"][2:])

print(f"FENE BD overstretches = {bd_cap['overstretched_count']} | VRF = {bd_cap['variance_reduction_factor']:.1f}x | steady tau_xy = {bd_cap['tau_xy'][-1]:.3f}")
print(f"FENE-P SPD verified = {spd_cap['is_spd']} (psi = {spd_cap['free_energy_hookean']:.3f}) | steady tau_xy = {fp_cap['tau_p'][-1, 0, 1]:.3f}")
print(f"Tensor-basis model R^2 = {tc_cap['r2_score']:.5f} | SO(3) err = {tc_cap['rotation_equivariance_err']:.2e}")

assert bd_cap["overstretched_count"] == 0
assert spd_cap["is_spd"] and spd_cap["free_energy_hookean"] > 0.0
assert tc_cap["is_thermodynamically_admissible"] and tc_cap["r2_score"] > 0.995
assert gser_cap["kramers_kronig_tan_err"] < 1e-13

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.loglog(gser_cap["omega"], gser_cap["G_prime"], "o-", ms=3.5, color="#4d66b3", lw=2.0, label=r"GSER storage $G'(\omega)$")
ax1.loglog(gser_cap["omega"], gser_cap["G_double_prime"], "s--", ms=3.5, color="#b82531", lw=1.9, label=r"GSER loss $G''(\omega)$")
ax1.axvline(1.0 / boger_p["lam_s"], color="k", ls=":", lw=1.4, label=rf"Relaxation $1/\lambda = {1/boger_p['lam_s']:.2f}$ rad/s")
ax1.set_xlabel(r"Frequency $\omega$ [rad/s]"); ax1.set_ylabel("Moduli [Pa]")
ax1.set_title(r"Moduli from a simulated probe")
ax1.legend(fontsize=7.9)

ax2.plot(t_cap, bd_cap["tau_xy"], color="#4d3399", lw=2.1, label=r"FENE Brownian dynamics ($b=36$)")
ax2.plot(t_cap, fp_cap["tau_p"][:, 0, 1], "--", color="#4d66b3", lw=2.1, label=r"FENE-P closure (log-$\boldsymbol{\Psi}$)")
ax2.plot(t_cap[::3], tc_cap["predict_fn"](fp_cap["C"][::3])[:, 0, 1], "o", ms=4.2, color="#b82531", label="Fitted tensor-basis model")
ax2.plot(t_cap, rp_cap["tau_xy"], ":", color="#802e80", lw=2.0, label="Entangled Rolie-Poly reference")
ax2.set_xlabel(r"Dimensionless time $t / \lambda$"); ax2.set_ylabel(r"Dimensionless shear stress $\tau_{xy}$")
ax2.set_title(r"Shear stress in start-up")
ax2.legend(fontsize=7.8)
label_panels(fig)
plt.show()''',
        "post1_sec2_md": r'''## 2. Stage 2: the feed duct, shear banding and shear thickening

If the fluid has a yield stress (parameter set `CARBOPOL_EVP`) or contains a high volume fraction of particles (`SILICA_DST`), three things can go wrong before it reaches the slit. The parameter values of both sets are assumed.

1. The feed duct (`viscoplastic_admm`). In a square duct $[-H, H]^2$ under the pressure gradient $G_p = -\partial p/\partial z$ the flow stops when the Bingham number $\mathrm{Bn} = \tau_y/(G_p H)$ exceeds $\mathrm{Bn} _ {\mathrm{crit}} = 2/(2 + \sqrt{\pi}) \approx 0.5302$ (Mosolov and Miasnikov, 1965). Below this value the fluid in the four corners is at rest.
2. Shear banding (`shear_banding_instabilities`). The flow curve of the Johnson–Segalman model with $\xi > 0$ is non-monotonic if $\beta_s < 1/8$.
3. Shear thickening (`mesoscopic_suspensions_dpd`). The wall stress $\tau_w$ has to stay below the stress $\tau^{\ast}$, or the volume fraction below $\phi _ {\mathrm{DST}}$, to avoid discontinuous shear thickening.''',
        "demo2_code": r'''heading("Stage 2: the feed duct, shear banding and shear thickening")

# 1. Sweep Bingham number Bn in 2-D square feed duct via spectral Glowinski-Dean ADMM:
bn_list = [0.0, 0.10, 0.20, 0.28, 0.36, 0.43, 0.49, 0.535, 0.58]
q_duct, uy_frac = [], []
duct_mid = None
for bn_v in bn_list:
    d_res = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=26, ny=26, H_half=1.0, dpdz_neg=1.0, tau_y=bn_v, eta_p=1.0, r_aug=0.35 if bn_v < 0.5 else 2.2, max_iter=230)
    q_duct.append(d_res["flow_rate"])
    uy_frac.append(d_res["unyielded_area_fraction"])
    if bn_v == 0.28:
        duct_mid = d_res
    print(f"Feed-duct Bn = {bn_v:5.3f} (Bn_crit = {d_res['mosolov_bn_crit']:.4f}) | flux Q = {d_res['flow_rate']:.4f} | unyielded = {d_res['unyielded_area_fraction']:.1%}")

# 2. Check constitutive shear-banding stability (beta_s = 0.30 > 0.125 safe vs beta_s = 0.05 banding) & filler DST:
g_rates = np.linspace(0.1, 6.0, 80)
js_safe = shear_banding_instabilities.steady_johnson_segalman_curve(g_rates, G0=1.0, lam=1.0, eta_s=0.30, xi_slip=0.2)
js_band = shear_banding_instabilities.steady_johnson_segalman_curve(g_rates, G0=1.0, lam=1.0, eta_s=0.05, xi_slip=0.2)
wc_safe = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(np.logspace(-0.3, 2.3, 80), phi=0.45, phi_0=0.64, phi_m=0.55, tau_star=18.0)
wc_risk = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(np.logspace(-0.3, 2.3, 80), phi=0.542, phi_0=0.64, phi_m=0.55, tau_star=18.0)

print(f"Shear-banding spinodal check : beta_s=0.30 non_mono={js_safe['is_non_monotonic']} against beta_s=0.05 non_mono={js_band['is_non_monotonic']}")
print(f"Silica filler DST check      : phi=0.45 DST={wc_safe['is_s_shaped_dst']} against phi=0.542 DST={wc_risk['is_s_shaped_dst']}")

assert q_duct[0] > 0.55 and q_duct[-1] < 1e-5
assert (not js_safe["is_non_monotonic"]) and js_band["is_non_monotonic"]
assert (not wc_safe["is_s_shaped_dst"]) and wc_risk["is_s_shaped_dst"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
l1_d = ax1.plot(bn_list, q_duct, "o-", color="#4d66b3", lw=2.3, ms=6.5, label=r"Flow rate $Q(\mathrm{Bn})$")
l0_d = [ax1.axvline(constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT, color="#b82531", ls="--", lw=1.8, label=rf"Critical $\mathrm{{Bn}} = {constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT:.3f}$")]
ax1_r = ax1.twinx()
l2_d = ax1_r.plot(bn_list, uy_frac, "s:", color="#e48066", lw=2.0, label="Unyielded area fraction")
ax1_r.set_ylabel("Unyielded fraction", color="#e48066")
ax1.set_xlabel(r"Bingham number of the feed duct, $\mathrm{Bn} = \tau_y/(G_p H)$")
ax1.set_ylabel(r"Flow rate $Q$")
ax1.set_title(r"Feed duct: flow rate and unyielded fraction")
l_all_d = l1_d + l0_d + l2_d
ax1.legend(l_all_d, [ln.get_label() for ln in l_all_d], loc="center left", fontsize=7.6)

ax2.plot(g_rates, js_safe["tau_total"], "-", color="#4d3399", lw=2.3, label=r"Fluid A: $\beta_s = 0.30$ (monotonic)")
ax2.plot(g_rates, js_band["tau_total"], "--", color="#b82531", lw=2.2, label=r"Fluid B: $\beta_s = 0.05 < 1/8$ (non-monotonic)")
ax2.set_xlabel(r"Dimensionless shear rate $\mathrm{Wi}$")
ax2.set_ylabel(r"Steady total shear stress $\tau_{\mathrm{tot}}$")
ax2.set_title(r"Flow curves of two fluids")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "post2_sec3_md": r'''## 3. Stage 3: start-up and flow through the constriction

The fluid with $\beta_s = 0.30$ passes the checks of Stage 2. The third stage treats the slit (`viscoelastic_fvm_2d`):

- Start-up. The Waters–King solution (`waters_king_startup_poiseuille`) and the configuration-field solver (`solve_1d_channel_viscoelastic_startup`) give the overshoot of the centreline velocity when the flow is started suddenly.
- Flow through the constriction. The function `solve_2d_wavy_contraction_channel` gives the conformation tensor $\mathbf{C}(x,y) = \exp\boldsymbol{\Psi}(x,y)$, the normal stress difference $N_1(x,y)$ and the Pakdel–McKinley number $\mathcal{M}(x,y)$ in the slit with wavy walls. Its velocity field is prescribed, not computed.''',
        "demo3_code": r'''heading("Stage 3: start-up and flow through the constriction")

# 1. Transient slit-land startup check (El = 0.90, beta_s = 0.30):
bcf_die = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(
    ny=28, t_end=4.0, dt=0.008, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.30, eta_p=0.70, lam=0.90, method="bcf_hookean", n_fields=240, seed=15
)
wk_die = constants_benchmarks.waters_king_startup_poiseuille(
    bcf_die["y_nodes"], bcf_die["t"], dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.30, eta_p=0.70, lam=0.90
)
overshoot_pct = 100.0 * (float(np.max(wk_die["u_centerline"])) / wk_die["u_centerline_steady"] - 1.0)

# 2. 2-D Constricted die CFD comparing gentle taper (eps = 0.18) vs aggressive contraction (eps = 0.38) at Wi = 1.4:
die_gentle = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=32, ny=18, constriction_eps=0.18, wi=1.40, beta_s=0.30, n_steps=160, dt=0.006)
die_sharp = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=32, ny=18, constriction_eps=0.38, wi=1.40, beta_s=0.30, n_steps=160, dt=0.006)

print(f"Start-up overshoot of the centreline velocity (El=0.90, beta_s=0.30) : +{overshoot_pct:.2f}% above steady velocity")
print(f"Amplitude (eps = 0.18, Wi = 1.4) : max tr(C) = {np.max(die_gentle['trC_field']):.2f}, max M_PM = {np.max(die_gentle['pakdel_M_field']):.3f}")
print(f"Sharp  taper (eps = 0.38, Wi = 1.4) : max tr(C) = {np.max(die_sharp['trC_field']):.2f}, max M_PM = {np.max(die_sharp['pakdel_M_field']):.3f}")

assert overshoot_pct > 5.0
assert die_gentle["detC_min"] > 0.0 and die_sharp["detC_min"] > 0.0
assert float(np.max(die_sharp["pakdel_M_field"])) > 1.8 * float(np.max(die_gentle["pakdel_M_field"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
ax1.plot(wk_die["t"], wk_die["u_centerline"], "k-", lw=2.3, label=f"Waters-King exact (+{overshoot_pct:.1f}% overshoot)")
ax1.plot(bcf_die["t"][::16], bcf_die["u_centerline_hist"][::16], "o", ms=4.2, color="#4d66b3", label="Configuration fields")
ax1.axhline(1.0, color="#5b6570", ls=":", lw=1.3)
ax1.set_xlabel(r"Start-up time $t$ [s]"); ax1.set_ylabel(r"Centreline velocity $u(0, t) / U_\infty$")
ax1.set_title(r"Centreline velocity in start-up")
ax1.legend(fontsize=8.0)

ax2.plot(die_gentle["x_grid"][:, 0], np.max(die_gentle["pakdel_M_field"], axis=1), "o-", ms=3.8, color="#4d3399", lw=2.2, label=r"Amplitude ($\varepsilon = 0.18$)")
ax2.plot(die_sharp["x_grid"][:, 0], np.max(die_sharp["pakdel_M_field"], axis=1), "s-", ms=3.8, color="#b82531", lw=2.2, label=r"Sharp contraction ($\varepsilon = 0.38$)")
ax2.set_xlabel(r"Axial position $x$ (narrowest at $0$ and $2\pi$)")
ax2.set_ylabel(r"Largest $\mathcal{M}$ over the cross-section")
ax2.set_title(r"Largest $\mathcal{M}$ along the channel")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "post3_sec4_md": r'''## 4. Stage 4: operating conditions within the assumed limits

The last stage evaluates a grid of amplitudes $\varepsilon$ of the constriction and of Weissenberg numbers. For each point it computes the largest Pakdel–McKinley number, which must not exceed the assumed limit $\mathcal{M} _ {\mathrm{allow}} = 0.42$, and an estimate of the dimensionless pressure drop, $\Delta\hat{P} = \mathrm{Wi}\,\Lambda(\varepsilon) + 0.35\,\varepsilon\,N _ {1,\max}$. The first term is the lubrication result, with $\Lambda(\varepsilon) = (2 + \varepsilon^2)/[2(1 - \varepsilon^2)^{5/2}]$; the second is an assumed allowance for the normal stress, and its coefficient 0.35 is not derived.

Among the points within the limit, the demonstration selects the one with the largest Weissenberg number, and among those with the same Weissenberg number the one with the smallest pressure drop.''',
        "demo4_code": r'''heading("Stage 4: operating conditions within the assumed limits")

eps_cands = [0.15, 0.28, 0.42]
wi_cands = [0.6, 1.2, 1.8, 2.4]
M_allow = 0.42
records_design = []

for ep_c in eps_cands:
    # Exact lubrication hydraulic resistance factor (2 + eps^2) / (2 * (1 - eps^2)^(5/2)):
    lub_fac = (2.0 + ep_c**2) / (2.0 * ((1.0 - ep_c**2) ** 2.5))
    for wi_c in wi_cands:
        sim = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(
            nx=26, ny=14, constriction_eps=ep_c, wi=wi_c, beta_s=0.30, n_steps=130, dt=0.006
        )
        m_pk = float(np.max(sim["pakdel_M_field"]))
        n1_pk = float(np.max(sim["N1_field"]))
        # Dimensionless total die pressure drop (viscous lubrication + Couette-Bagley elastic entrance penalty):
        dp_tot = wi_c * lub_fac + 0.35 * ep_c * n1_pk
        safe_ok = (m_pk <= M_allow) and (sim["detC_min"] > 0.0)
        records_design.append((ep_c, wi_c, dp_tot, m_pk, safe_ok))

safe_designs = [r for r in records_design if r[4]]
rejected_designs = [r for r in records_design if not r[4]]
best_design = max(safe_designs, key=lambda r: (r[1], -r[2]))

print("Candidates (M_allow = 0.42):")
for ep_c, wi_c, dp_v, m_v, ok in records_design[::2]:
    print(f"  eps={ep_c:.2f}, Wi={wi_c:.1f} | dP_dim={dp_v:6.2f} | M_max={m_v:5.3f} | {'within the limit' if ok else 'outside the limit'}")
print(f"Selected operating point: eps* = {best_design[0]:.2f}, Wi* = {best_design[1]:.2f}, dP* = {best_design[2]:.2f}, M_max = {best_design[3]:.3f}")

assert len(safe_designs) >= 4 and len(rejected_designs) >= 2
assert best_design[3] <= M_allow
assert best_design[1] >= 1.5

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
for ep_c, col in zip(eps_cands, ["#4d3399", "#4d66b3", "#b82531"]):
    sub = [r for r in records_design if r[0] == ep_c]
    ax1.plot([r[2] for r in sub], [r[3] for r in sub], "o-", lw=2.0, color=col, label=rf"Amplitude $\varepsilon = {ep_c:.2f}$")
ax1.axhline(M_allow, color="k", ls="--", lw=1.6, label=rf"Assumed limit $\mathcal{{M}}_{{\mathrm{{allow}}}} = {M_allow:.2f}$")
ax1.scatter([best_design[2]], [best_design[3]], s=130, marker="*", color="#f5aa89", edgecolors="black", zorder=6, label=rf"Selected ($\varepsilon = {best_design[0]:.2f}$, $\mathrm{{Wi}} = {best_design[1]:.1f}$)")
ax1.set_xlabel("Dimensionless pressure drop")
ax1.set_ylabel(r"Largest Pakdel–McKinley index $\mathcal{M}_{\max}$")
ax1.set_title(r"Largest $\mathcal{M}$ against pressure drop")
ax1.legend(fontsize=7.7)

# Scatter feasible vs infeasible designs in (Throughput Wi, Efficiency Wi / dP) Pareto space:
for r in records_design:
    c_pt = "#4d3399" if r[4] else "#b82531"
    mk_pt = "o" if r[4] else "x"
    ax2.scatter(r[2], r[1], color=c_pt, marker=mk_pt, s=55)
ax2.scatter([best_design[2]], [best_design[1]], s=150, marker="*", color="#f5aa89", edgecolors="black", zorder=6, label="Selected point")
ax2.scatter([], [], color="#4d3399", marker="o", label=r"Admissible ($\mathcal{M}_{\max} \leq \mathcal{M}_{\mathrm{allow}}$)")
ax2.scatter([], [], color="#b82531", marker="x", label=r"Rejected (exceeds $\mathcal{M}_{\mathrm{allow}}$)")
ax2.set_xlabel("Dimensionless pressure drop")
ax2.set_ylabel(r"Weissenberg number $\mathrm{Wi}$")
ax2.set_title(r"Candidates in the plane of pressure drop and rate")
ax2.legend(fontsize=8.0)
label_panels(fig)
plt.show()''',
        "post4_inside_md": r'''## Inside the algorithm: the prescribed velocity field and the list of models and methods

The cell below prints the source of `viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel` and checks in NumPy that its velocity field, written in the coordinate $\eta(x,y) = y / H(x) \in (-1, 1)$, is divergence free, $\partial_x u + \partial_y v = 0$, that the normal stress at the wall of the constriction agrees with the formula for low $\mathrm{Wi}$, and that every function named in `RHEO_ATLAS_DB` exists.

### Check against the package

For $u(x,y) = \frac{3 Q_0}{4 H(x)}(1 - \eta^2)$ and $v(x,y) = u(x,y)\,\eta\,H'(x)$, differentiating along constant physical $y$ (using $\partial_x \eta = -\eta H'(x)/H(x)$) yields:

$$
\frac{\partial u}{\partial x} = \frac{3 Q_0 H'(x)}{4 H(x)^2}\left(3\eta^2 - 1\right), \qquad \frac{\partial v}{\partial y} = \frac{3 Q_0 H'(x)}{4 H(x)^2}\left(1 - 3\eta^2\right) = -\frac{\partial u}{\partial x}
$$

confirming exact solenoidal mass conservation $\nabla\cdot\mathbf{u} \equiv 0$ everywhere in the wavy contraction.''',
        "inside_code": r'''heading("Inside the algorithm: the prescribed velocity field and the list of models and methods")
print(show_source(viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel))

# 1. Verify solenoidal mass conservation du/dx + dv/dy == 0 by finite differences on the solver's (u, v) fields:
w_check = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=64, ny=33, constriction_eps=0.33, wi=0.04, beta_s=0.30, n_steps=400, dt=0.002)
hx_c = 2.0 * math.pi / 64.0
deta_c = 2.0 / 33.0
eta_c = (2.0 * (np.arange(33, dtype=float) + 0.5) / 33.0 - 1.0)[None, :]
H_c = w_check["H_wall"][:, None]
dH_c = (0.33 * np.sin(w_check["x_grid"][:, 0]))[:, None]
u_c, v_c = w_check["u"], w_check["v"]
du_dx_eta = (np.roll(u_c, -1, axis=0) - np.roll(u_c, 1, axis=0)) / (2.0 * hx_c)
du_deta = (u_c[:, 2:] - u_c[:, :-2]) / (2.0 * deta_c)
dv_deta = (v_c[:, 2:] - v_c[:, :-2]) / (2.0 * deta_c)
div_num = (du_dx_eta[:, 1:-1] - (eta_c[:, 1:-1] * dH_c / H_c) * du_deta) + dv_deta / H_c
div_exact = float(np.max(np.abs(div_num)))

# 2. Check low-Wi normal stress in a straight channel against exact Oldroyd-B N1 = 2*(1 - beta_s)*Wi*gdot^2:
w_low = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=24, ny=21, constriction_eps=0.0, wi=0.05, beta_s=0.30, n_steps=300, dt=0.002)
eta_l = 2.0 * (np.arange(21, dtype=float) + 0.5) / 21.0 - 1.0
n1_low_theory = 2.0 * (1.0 - 0.30) * 0.05 * ((-2.0 * eta_l) ** 2)
n1_low_rel = float(np.max(np.abs(w_low["N1_field"][0] - n1_low_theory)) / np.max(n1_low_theory))

# 3. Verify all 24 laws in constants_benchmarks.RHEO_ATLAS_DB resolve cleanly across Parts I..VI:
atlas = constants_benchmarks.RHEO_ATLAS_DB
resolved = [
    callable(getattr(getattr(computational_rheology_applied, e["module_fn"].split(".")[0]), e["module_fn"].split(".")[1]))
    for e in atlas
]
print(f"Finite-difference wavy-channel divergence max |du/dx + dv/dy|   : {div_exact:.3e}")
print(f"Low-Wi normal-stress relative error against 2(1-beta_s)Wi*gd^2  : {n1_low_rel:.3e}")
print(f"Resolved RHEO_ATLAS_DB callables across Parts I..VI             : {sum(resolved)} / {len(atlas)}")

assert div_exact < 5e-3
assert n1_low_rel < 2e-2
assert len(atlas) == 24 and all(resolved)''',
        "check_code": r'''heading("Self-check for the exercises")
assert bd_cap["overstretched_count"] == 0 and tc_cap["is_thermodynamically_admissible"]
assert q_duct[-1] < 1e-5 and (not js_safe["is_non_monotonic"])
assert best_design[3] <= M_allow and best_design[1] >= 1.5
assert len(atlas) == 24 and all(resolved)
print("All checks passed.")''',
        "ex1_problem": r'''Check the lubrication result for the pressure drop in a slit whose gap varies as $1 - \varepsilon\cos x$, relative to a straight slit, $\Lambda(\varepsilon) = \frac{1}{2\pi}\int_0^{2\pi}(1-\varepsilon\cos x)^{-3}dx = \frac{2 + \varepsilon^2}{2(1 - \varepsilon^2)^{5/2}}$, for $\varepsilon \in [0.0, 0.65]$ with the trapezoidal rule. Then compute the smallest pressure gradient at which the assumed gel `CARBOPOL_EVP` ($\tau_y = 45\text{ Pa}$) flows in a square duct of side $2H = 10\text{ mm}$, $G _ {p,\min} = \tau_y / (H\,\mathrm{Bn} _ {\mathrm{crit}})$.''',
        "ex1_code": r'''heading("Exercise 1: pressure drop of a wavy slit and the minimum pressure gradient of the feed duct")

eps_vec = np.linspace(0.0, 0.65, 28)
x_quad = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)
lam_quad = np.array([float(np.mean((1.0 - ep * np.cos(x_quad)) ** -3.0)) for ep in eps_vec])
lam_exact = (2.0 + eps_vec**2) / (2.0 * ((1.0 - eps_vec**2) ** 2.5))
quad_err = float(np.max(np.abs(lam_quad - lam_exact)))

carb = constants_benchmarks.BENCHMARK_FLUIDS_DB["CARBOPOL_EVP"]
H_runner = 5.0e-3  # 5 mm half-width (10 mm x 10 mm square runner)
bn_crit = constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT
Gp_min_pa_per_m = carb["tau_y_Pa"] / (H_runner * bn_crit)
Gp_planar_naive = carb["tau_y_Pa"] / H_runner  # Naive 1-D slit estimate misses 4-wall Mosolov factor

print(f"Max quadrature against exact (2+eps^2)/[2(1-eps^2)^(5/2)] error : {quad_err:.3e}")
print(f"Pressure amplification at eps = 0.50                        : {float((2+0.25)/(2*0.75**2.5)):.4f}x straight slit")
print(f"CARBOPOL_EVP minimum square-runner -dp/dz                   : {Gp_min_pa_per_m/1e3:.3f} kPa/m (plane-channel formula: {Gp_planar_naive/1e3:.3f} kPa/m)")

assert quad_err < 1e-13
assert Gp_min_pa_per_m > 1.85 * Gp_planar_naive

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
ax1.plot(eps_vec, lam_exact, "k-", lw=2.3, label=r"Exact $(2+\varepsilon^2)/[2(1-\varepsilon^2)^{5/2}]$")
ax1.plot(eps_vec[::2], lam_quad[::2], "o", ms=5.0, color="#4d66b3", label="Trapezoidal rule")
ax1.set_xlabel(r"Amplitude $\varepsilon$")
ax1.set_ylabel(r"Pressure-drop factor $\Delta P(\varepsilon)/\Delta P(0)$")
ax1.set_title(r"Pressure-drop factor of a wavy channel")
ax1.legend(fontsize=8.0)

ax2.bar(['Plane channel\n' r"$\tau_y/H$", 'Square duct\n' r"$\tau_y/(H\,\mathrm{Bn}_{\mathrm{crit}})$"], [Gp_planar_naive / 1e3, Gp_min_pa_per_m / 1e3], color=["#b82531", "#4d3399"], width=0.46)
ax2.set_ylabel("Smallest pressure gradient with flow [kPa/m]")
ax2.set_title(r"Pressure gradient needed to start the flow")
label_panels(fig)
plt.show()''',
        "ex1_explain": r'''**Explanation.** The trapezoidal rule, which converges very quickly for a periodic integrand, reproduces the formula to $9\times10^{-16}$. At $\varepsilon = 0.50$ the pressure drop is 2.31 times that of a straight slit of the same mean gap, because the local pressure gradient is proportional to the inverse cube of the gap. The square duct needs 17.0 kPa/m to flow, against 9.0 kPa/m from the plane-channel formula $\tau_y/H$; the ratio is $1/\mathrm{Bn} _ {\mathrm{crit}} = 1.886$.''',
        "ex2_problem": r'''A design calculation that treats the fluid as Newtonian ($\mathrm{Wi}=0, \tau_y=0$) is applied to a wavy slit with $\varepsilon = 0.42$ that is operated at $\mathrm{Wi} = 2.0$ and fed by a square duct at $\mathrm{Bn} = 0.56$. Compare its predictions with `solve_2d_wavy_contraction_channel` and with `solve_2d_duct_bingham_admm`.''',
        "ex2_code": r'''heading("Exercise 2: a Newtonian calculation for a viscoelastic fluid with a yield stress")

# Legacy Newtonian assumptions: Wi = 0 in die, tau_y = 0 in square feed runner
newt_die = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=32, ny=18, constriction_eps=0.42, wi=0.0, beta_s=0.30)
true_die = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=32, ny=18, constriction_eps=0.42, wi=2.0, beta_s=0.30, n_steps=180)

newt_duct = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=26, ny=26, H_half=1.0, dpdz_neg=1.0, tau_y=0.0, eta_p=1.0, max_iter=120)
true_duct = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=26, ny=26, H_half=1.0, dpdz_neg=1.0, tau_y=0.56, eta_p=1.0, r_aug=2.2, max_iter=260)

print(f"Largest Pakdel-McKinley number: Newtonian {np.max(newt_die['pakdel_M_field']):.3f} against viscoelastic {np.max(true_die['pakdel_M_field']):.3f}")
print(f"Largest N1                    : Newtonian {np.max(newt_die['N1_field']):.3f} against viscoelastic {np.max(true_die['N1_field']):.3f}")
print(f"Flow rate of the feed duct    : Newtonian {newt_duct['flow_rate']:.4f} against Bingham (Bn=0.56) {true_duct['flow_rate']:.2e} (no flow)")

assert float(np.max(newt_die["pakdel_M_field"])) == 0.0
assert float(np.max(true_die["pakdel_M_field"])) > 0.50
assert newt_duct["flow_rate"] > 0.55 and true_duct["flow_rate"] == 0.0 and true_duct["unyielded_area_fraction"] == 1.0

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
ax1.bar(["Newtonian\n" r"($\mathcal{M} = 0$)", "Viscoelastic\n" r"($\varepsilon = 0.42$, $\mathrm{Wi} = 2.0$)"], [float(np.max(newt_die["pakdel_M_field"])), float(np.max(true_die["pakdel_M_field"]))], color=["#99cce6", "#b82531"], width=0.46)
ax1.axhline(0.42, color="k", ls="--", lw=1.4, label=r"Assumed limit $\mathcal{M}_{\mathrm{allow}} = 0.42$")
ax1.set_ylabel(r"Largest Pakdel–McKinley $\mathcal{M}_{\max}$")
ax1.set_title(r"Largest $\mathcal{M}$ in the die")
ax1.legend(fontsize=8.0)

ax2.bar(["Newtonian\n" r"($\mathrm{Bn} = 0$)", "Bingham\n" r"($\mathrm{Bn} = 0.56$)"], [newt_duct["flow_rate"], true_duct["flow_rate"]], color=["#4d3399", "#b82531"], width=0.46)
ax2.set_ylabel(r"Flow rate of the square duct $Q$")
ax2.set_title(r"Flow rate in the feed duct")
label_panels(fig)
plt.show()''',
        "ex2_explain": r'''**Explanation.** The Newtonian calculation is wrong in two opposite ways. It predicts no normal stress and a Pakdel–McKinley number of zero in the slit, where the viscoelastic calculation gives $N_1 = 6.5$ and $\mathcal{M} _ {\max} = 0.60$. It also predicts a flow rate of 0.562 in the feed duct, where a Bingham fluid at $\mathrm{Bn} = 0.56$, above the critical value 0.530, does not flow.''',
        "ex3_problem": r'''Write `find_max_safe_throughput(eps_list, bn_feed, m_allow)` in NumPy. The function first checks with `solve_2d_duct_bingham_admm` that the feed duct flows, and then finds by bisection on $\mathrm{Wi} \in [0.15, 3.20]$, with `solve_2d_wavy_contraction_channel`, the largest Weissenberg number $\mathrm{Wi}^{\ast}(\varepsilon)$ for which $\mathcal{M} _ {\max}(\varepsilon, \mathrm{Wi}^{\ast}) \leq \mathcal{M} _ {\mathrm{allow}} = 0.28$ (an assumed limit), for $\varepsilon \in \lbrace 0.20, 0.30, 0.40 \rbrace$.''',
        "ex3_code": r'''heading("Exercise 3: the largest Weissenberg number within an assumed limit, by bisection")

def find_max_safe_throughput(eps_list: list[float], bn_feed: float = 0.28, m_allow: float = 0.28) -> dict:
    feed = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=24, ny=24, H_half=1.0, dpdz_neg=1.0, tau_y=bn_feed, eta_p=1.0, r_aug=0.35, max_iter=200)
    if feed["flow_rate"] <= 1e-4:
        raise RuntimeError("Feed runner arrested above Mosolov limit")

    wi_star, dp_star, m_at_star = [], [], []
    for ep in eps_list:
        lo, hi = 0.15, 3.20
        best_m, best_dp = 0.0, 0.0
        lub = (2.0 + ep**2) / (2.0 * ((1.0 - ep**2) ** 2.5))
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            w_res = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=26, ny=14, constriction_eps=ep, wi=mid, beta_s=0.30, n_steps=130, dt=0.006)
            m_cur = float(np.max(w_res["pakdel_M_field"]))
            if m_cur <= m_allow and w_res["detC_min"] > 0.0:
                lo = mid
                best_m = m_cur
                best_dp = mid * lub + 0.35 * ep * float(np.max(w_res["N1_field"]))
            else:
                hi = mid
        wi_star.append(lo)
        dp_star.append(best_dp)
        m_at_star.append(best_m)
    return {"feed_flux": feed["flow_rate"], "feed_unyielded": feed["unyielded_area_fraction"], "eps": eps_list, "wi_max": wi_star, "dp_at_wi_max": dp_star, "m_at_wi_max": m_at_star}

opt = find_max_safe_throughput([0.20, 0.30, 0.40], bn_feed=0.28, m_allow=0.28)
print(f"Feed duct (Bn=0.28): Q = {opt['feed_flux']:.4f}, unyielded = {opt['feed_unyielded']:.1%}")
for ep, ws, dps, ms in zip(opt["eps"], opt["wi_max"], opt["dp_at_wi_max"], opt["m_at_wi_max"]):
    print(f"  Die eps = {ep:.2f} -> largest Wi within the limit = {ws:.3f} (M_max = {ms:.3f} <= 0.28, dP = {dps:.2f})")

# A gentler constriction (smaller eps) gives a larger admissible Wi*.
assert opt["feed_flux"] > 0.15
assert opt["wi_max"][0] > opt["wi_max"][1] > opt["wi_max"][2]
assert all(m <= 0.28 + 1e-6 for m in opt["m_at_wi_max"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
ax1.plot(opt["eps"], opt["wi_max"], "o-", color="#4d66b3", lw=2.4, ms=7, label=r"Largest $\mathrm{Wi}$ within the limit, $\mathrm{Wi}^{\ast}(\varepsilon)$")
ax1.set_xlabel(r"Amplitude of the constriction $\varepsilon$")
ax1.set_ylabel(r"Largest $\mathrm{Wi}$ within the limit, $\mathrm{Wi}^{\ast}$")
ax1.set_title(r"Largest admissible $\mathrm{Wi}$")
ax1.legend(fontsize=8.1)

ax2.plot(opt["eps"], opt["dp_at_wi_max"], "s--", color="#4d3399", lw=2.2, ms=6.5, label=r"Pressure drop at $\mathrm{Wi}^{\ast}$")
ax2.set_xlabel(r"Amplitude of the constriction $\varepsilon$")
ax2.set_ylabel(r"Dimensionless pressure drop at $\mathrm{Wi}^{\ast}$")
ax2.set_title(r"Pressure drop at that rate")
ax2.legend(fontsize=8.1)
label_panels(fig)
plt.show()''',
        "ex3_takeaway": r'''**Explanation.** The feed duct at $\mathrm{Bn} = 0.28$ flows, with a flow rate of 0.185 and 22 % of its cross-section unyielded. The largest admissible Weissenberg number falls quickly with the amplitude of the constriction: it is 0.63 for $\varepsilon = 0.30$ and 0.29 for $\varepsilon = 0.40$. For $\varepsilon = 0.20$ the limit is not reached within the range searched ($\mathcal{M} _ {\max} = 0.256$ at $\mathrm{Wi} = 3.18$). The calculation uses methods from all six parts of the book. The limit of 0.28 and the material parameters are assumed, so the numbers illustrate the procedure and are not a design.''',
    },
]
