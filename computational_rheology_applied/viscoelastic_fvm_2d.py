"""Start-up of channel flow with a constitutive equation, configuration fields or independent ensembles, and a two-dimensional log-conformation solver with DEVSS-G."""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_int_param, as_real_float
from .brownian_chains import solve_fene_cubic_radial
from .shear_banding_instabilities import pakdel_mckinley_criterion
from .viscoplastic_admm import _dst1_1d, _dst1_2d, _idst1_2d


def _dct2_poisson_neumann_2d(rhs: np.ndarray, hx: float, hy: float) -> np.ndarray:
    """Solve -Lap(p) = rhs with Neumann conditions on a cell-centred grid (zero mean), with an FFT of the even extension."""
    nx, ny = rhs.shape
    rhs0 = rhs - float(np.mean(rhs))

    def _dct_axis0(a: np.ndarray) -> np.ndarray:
        n = a.shape[0]
        ext = np.concatenate([a, a[::-1, :]], axis=0)
        k = np.arange(n, dtype=float)
        phase = np.exp(-1j * math.pi * k / (2.0 * n))[:, None]
        return (np.fft.fft(ext, axis=0)[:n, :] * phase).real

    def _idct_axis0(c: np.ndarray) -> np.ndarray:
        n = c.shape[0]
        k = np.arange(n, dtype=float)
        spec = np.zeros((2 * n, c.shape[1]), dtype=complex)
        spec[:n, :] = c * np.exp(1j * math.pi * k / (2.0 * n))[:, None]
        spec[n + 1 :, :] = np.conj(spec[1:n, :][::-1, :])
        return np.fft.ifft(spec, axis=0)[:n, :].real

    # Transform both axes via transpose symmetry (works for arbitrary rectangular grids nx != ny):
    hat = _dct_axis0(_dct_axis0(rhs0).T).T
    kx = np.arange(nx, dtype=float)
    ky = np.arange(ny, dtype=float)
    eig = (4.0 / (hx**2)) * (np.sin(math.pi * kx / (2.0 * nx)) ** 2)[:, None] + (4.0 / (hy**2)) * (
        np.sin(math.pi * ky / (2.0 * ny)) ** 2
    )[None, :]
    eig[0, 0] = 1.0
    p_hat = hat / eig
    p_hat[0, 0] = 0.0
    p = _idct_axis0(_idct_axis0(p_hat.T).T)
    return p - float(np.mean(p))


def _log_step_2d_field(
    Psi_xx: np.ndarray,
    Psi_yy: np.ndarray,
    Psi_xy: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    L_xx: np.ndarray,
    L_xy: np.ndarray,
    L_yx: np.ndarray,
    L_yy: np.ndarray,
    hx: float,
    hy: float,
    dt: float,
    wi: float,
    periodic_x: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One step of the two-dimensional log-conformation equation: upwind advection, stretching and Oldroyd-B relaxation."""
    # 1. Eigendecompose symmetric 2x2 Psi analytically (psi_1 >= psi_2):
    half_tr = 0.5 * (Psi_xx + Psi_yy)
    diff = 0.5 * (Psi_xx - Psi_yy)
    r_rad = np.hypot(diff, Psi_xy)
    psi_1 = np.clip(half_tr + r_rad, -30.0, 30.0)
    psi_2 = np.clip(half_tr - r_rad, -30.0, 30.0)
    delta_psi = psi_1 - psi_2  # >= 0 everywhere

    # Orthonormal eigenvectors of Psi (and C): R = [[ct, -st], [st, ct]]
    th = 0.5 * np.arctan2(2.0 * Psi_xy, Psi_xx - Psi_yy)
    ct = np.cos(th)
    st = np.sin(th)
    ct2 = ct * ct
    st2 = st * st
    ctst = ct * st
    c2m = ct2 - st2

    # 2. Transform velocity gradient L into eigenbasis M = R^T L R:
    t00 = ct * L_xx + st * L_yx
    t01 = ct * L_xy + st * L_yy
    t10 = -st * L_xx + ct * L_yx
    t11 = -st * L_xy + ct * L_yy

    m11 = t00 * ct + t01 * st
    m12 = -t00 * st + t01 * ct
    m21 = t10 * ct + t11 * st
    m22 = -t10 * st + t11 * ct

    # Fattal-Kupferman commutator [Omega_tilde, diag(psi)]_12 = om_12 * (psi_2 - psi_1):
    # Written via exp(-delta_psi) and -expm1(-delta_psi) to avoid overflow/cancellation for large |psi_1 - psi_2|:
    em_d = np.exp(-delta_psi)
    denom_d = np.where(delta_psi > 1e-6, -np.expm1(-delta_psi), 1.0)
    om_12 = np.where(delta_psi > 1e-6, -(em_d * m12 + m21) / denom_d, 0.5 * (m12 - m21))
    comm_12 = np.where(delta_psi > 1e-6, om_12 * (-delta_psi), m12 + m21)

    # Local stretching + Oldroyd-B relaxation -(1 - exp(-psi_i)) / wi in Psi-eigenbasis:
    wi_f = max(float(wi), 1e-30)
    inv_wi = 1.0 / wi_f
    d1_src = 2.0 * m11 + np.expm1(-psi_1) * inv_wi
    d2_src = 2.0 * m22 + np.expm1(-psi_2) * inv_wi
    d12_src = comm_12

    # 3. First-order upwind advection -(u dPsi/dx + v dPsi/dy) transformed into Psi-eigenbasis:
    def _advect(f: np.ndarray) -> np.ndarray:
        if periodic_x:
            f_xm = np.roll(f, 1, axis=0)
            f_xp = np.roll(f, -1, axis=0)
        else:
            f_xm = np.vstack([f[0:1, :], f[:-1, :]])
            f_xp = np.vstack([f[1:, :], f[-1:, :]])
        f_ym = np.hstack([f[:, 0:1], f[:, :-1]])
        f_yp = np.hstack([f[:, 1:], f[:, -1:]])
        df_dx = np.where(u >= 0.0, (f - f_xm) / hx, (f_xp - f) / hx)
        df_dy = np.where(v >= 0.0, (f - f_ym) / hy, (f_yp - f) / hy)
        return -(u * df_dx + v * df_dy)

    adv_xx = _advect(Psi_xx)
    adv_yy = _advect(Psi_yy)
    adv_xy = _advect(Psi_xy)

    # Rotate advective tendency into Psi-eigenbasis R^T adv R:
    adv_1 = ct2 * adv_xx + 2.0 * ctst * adv_xy + st2 * adv_yy
    adv_2 = st2 * adv_xx - 2.0 * ctst * adv_xy + ct2 * adv_yy
    adv_12 = -ctst * (adv_xx - adv_yy) + c2m * adv_xy

    # Full RHS in Psi-eigenbasis, preconditioned by the exact local relaxation Jacobian (I - dt * J_rel)^-1.
    # Because (I - dt * J_rel)^-1 acts on the COMPLETE RHS (advection + stretching + relaxation):
    #   (a) Steady states satisfy adv + src == 0 identically (zero splitting bias);
    #   (b) Dependence on Wi is C^inf smooth across all Wi > 0 (no discontinuity at Wi = 2*dt);
    #   (c) Both small Wi -> 0+ and compressed eigenvalues (psi_2 < 0) are unconditionally damped.
    r1 = np.exp(-psi_1) * inv_wi
    r2 = np.exp(-psi_2) * inv_wi
    # Exact off-diagonal Frechet derivative of -(1 - exp(-Psi))/Wi in eigenbasis:
    r12 = np.where(
        delta_psi > 1e-6,
        r2 * (-np.expm1(-delta_psi)) / np.where(delta_psi > 1e-6, delta_psi, 1.0),
        0.5 * (r1 + r2),
    )

    step_1 = (dt * (adv_1 + d1_src)) / (1.0 + dt * r1)
    step_2 = (dt * (adv_2 + d2_src)) / (1.0 + dt * r2)
    step_12 = (dt * (adv_12 + d12_src)) / (1.0 + dt * r12)

    # Rotate increment back to Cartesian: R @ [[step_1, step_12], [step_12, step_2]] @ R^T:
    dPsi_xx = ct2 * step_1 + st2 * step_2 - 2.0 * ctst * step_12
    dPsi_yy = st2 * step_1 + ct2 * step_2 + 2.0 * ctst * step_12
    dPsi_xy = ctst * (step_1 - step_2) + c2m * step_12

    Psi_xx_new = np.clip(Psi_xx + dPsi_xx, -18.0, 18.0)
    Psi_yy_new = np.clip(Psi_yy + dPsi_yy, -18.0, 18.0)
    Psi_xy_new = np.clip(Psi_xy + dPsi_xy, -18.0, 18.0)

    # Reconstruct C_new = exp(Psi_new) so returned conformation is synchronized with Psi_new:
    half_tr_n = 0.5 * (Psi_xx_new + Psi_yy_new)
    diff_n = 0.5 * (Psi_xx_new - Psi_yy_new)
    r_rad_n = np.hypot(diff_n, Psi_xy_new)
    lam_1_n = np.exp(np.clip(half_tr_n + r_rad_n, -30.0, 30.0))
    lam_2_n = np.exp(np.clip(half_tr_n - r_rad_n, -30.0, 30.0))
    th_n = 0.5 * np.arctan2(2.0 * Psi_xy_new, Psi_xx_new - Psi_yy_new)
    ct_n = np.cos(th_n)
    st_n = np.sin(th_n)
    C_xx_new = (ct_n**2) * lam_1_n + (st_n**2) * lam_2_n
    C_yy_new = (st_n**2) * lam_1_n + (ct_n**2) * lam_2_n
    C_xy_new = ct_n * st_n * (lam_1_n - lam_2_n)
    return Psi_xx_new, Psi_yy_new, Psi_xy_new, C_xx_new, C_yy_new, C_xy_new


def solve_1d_channel_viscoelastic_startup(
    ny: int = 40,
    t_end: float = 4.0,
    dt: float = 0.004,
    dpdx_neg: float = 2.0,
    H_half: float = 1.0,
    rho: float = 1.0,
    eta_s: float = 0.2,
    eta_p: float = 0.8,
    lam: float = 0.8,
    method: str = "oldroyd_b_pde",
    n_fields: int = 240,
    b_fene: float = 50.0,
    seed: int = 42,
) -> dict:
    """Start-up of channel flow with the Oldroyd-B equation, Brownian configuration fields, or independent ensembles (CONNFFESSIT).

    In the stochastic methods, 2-D shear-plane connectors ``(Q_x, Q_y)`` are evolved in each cell.
    """
    ny = as_int_param(ny, "ny", minimum=8)
    n_fields = as_int_param(n_fields, "n_fields", minimum=2)
    seed_i = as_int_param(seed, "seed", minimum=0)
    t_end = as_real_float(t_end, "t_end")
    dt = as_real_float(dt, "dt")
    dpdx_neg = as_real_float(dpdx_neg, "dpdx_neg")
    H_half = as_real_float(H_half, "H_half")
    rho = as_real_float(rho, "rho")
    eta_s = as_real_float(eta_s, "eta_s")
    eta_p = as_real_float(eta_p, "eta_p")
    lam = as_real_float(lam, "lam")
    b_fene = as_real_float(b_fene, "b_fene")
    if dt <= 0.0 or t_end <= 0.0 or H_half <= 0.0 or rho <= 0.0 or eta_s <= 0.0 or eta_p < 0.0 or lam <= 0.0 or b_fene <= 2.0:
        raise ValueError("Invalid parameters for solve_1d_channel_viscoelastic_startup.")
    if method == "connffessit_hookean":
        method = "connfessit_hookean"
    if method not in ("oldroyd_b_pde", "bcf_hookean", "bcf_fene", "connfessit_hookean"):
        raise ValueError(
            "method must be 'oldroyd_b_pde', 'bcf_hookean', 'bcf_fene', 'connffessit_hookean', or 'connfessit_hookean'."
        )

    # Velocity u lives on interior nodes y_j (j = 1..ny-1, u=0 at walls j=0, ny); shear stress lives on ny cells
    dy = (2.0 * H_half) / float(ny)
    y_nodes = -H_half + np.arange(0, ny + 1, dtype=float) * dy
    y_cells = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    n_steps = max(2, int(round(t_end / dt)))
    t_hist = np.linspace(0.0, n_steps * dt, n_steps + 1)

    u = np.zeros(ny + 1, dtype=float)  # u[0] = u[ny] = 0
    G0 = eta_p / lam
    rng = np.random.default_rng(seed_i)

    # Stability sub-stepping for explicit shear-wave coupling (c_s = sqrt(G0/rho)) and stress relaxation (1/lam):
    n_int = ny - 1
    th_m = math.pi * np.arange(1, n_int + 1, dtype=float) / float(ny)
    sin2_m = np.sin(0.5 * th_m) ** 2
    if method == "oldroyd_b_pde":
        c_wave = math.sqrt(G0 / rho) if G0 > 0.0 else 0.0
        stiff_rate = max(1.0 / lam, 2.0 * c_wave / dy)
        n_sub = max(1, int(math.ceil(dt * stiff_rate / 0.5))) if dt * stiff_rate > 0.8 else 1
        dt_sub = dt / float(n_sub)
    else:
        n_sub = 1
        dt_sub = dt

    alpha_v = (eta_s * dt_sub) / (rho * (dy**2))
    denom_visc = 1.0 + 4.0 * alpha_v * sin2_m

    if method == "oldroyd_b_pde":
        tau_xy = np.zeros(ny, dtype=float)
        tau_yy = np.zeros(ny, dtype=float)
        tau_xx = np.zeros(ny, dtype=float)
    else:
        # Configuration ensemble Q of shape (ny, n_fields, 2) for (Qx, Qy):
        if "bcf" in method:
            # Hulsen (1997) BCF: identical initial antithetic ensemble across all spatial cells
            n_half = n_fields // 2
            if method == "bcf_fene":
                # Exact 2-D FENE Boltzmann radial law p(R) ~ R (1 - R^2/b)^(b/2) => R^2/b = 1 - U^(2/(b+2))
                # Guarantees exact zero stress (<Q_i F_j> = delta_ij) at rest for all b_fene > 2:
                u_rad = rng.uniform(1e-12, 1.0, size=(1, n_half))
                r_half = np.sqrt(b_fene * (1.0 - u_rad ** (2.0 / (b_fene + 2.0))))
                ang_half = rng.uniform(0.0, 2.0 * math.pi, size=(1, n_half))
                q_half = np.stack([r_half * np.cos(ang_half), r_half * np.sin(ang_half)], axis=2)
                q0 = np.concatenate([q_half, -q_half], axis=1)
                if q0.shape[1] < n_fields:
                    rem = n_fields - q0.shape[1]
                    u_rem = rng.uniform(1e-12, 1.0, size=(1, rem))
                    r_rem = np.sqrt(b_fene * (1.0 - u_rem ** (2.0 / (b_fene + 2.0))))
                    ang_rem = rng.uniform(0.0, 2.0 * math.pi, size=(1, rem))
                    q_rem = np.stack([r_rem * np.cos(ang_rem), r_rem * np.sin(ang_rem)], axis=2)
                    q0 = np.concatenate([q0, q_rem], axis=1)
            else:
                q_half = rng.normal(0.0, 1.0, size=(1, n_half, 2))
                q0 = np.concatenate([q_half, -q_half], axis=1)
                if q0.shape[1] < n_fields:
                    q0 = np.concatenate([q0, rng.normal(0.0, 1.0, size=(1, n_fields - q0.shape[1], 2))], axis=1)
            Q = np.repeat(q0, ny, axis=0)
        else:
            # CONNFFESSIT: independent noisy ensemble in every spatial cell
            Q = rng.normal(0.0, 1.0, size=(ny, n_fields, 2))
        tau_xy = np.zeros(ny, dtype=float)
        tau_xx = np.zeros(ny, dtype=float)
        tau_yy = np.zeros(ny, dtype=float)

    u_center_hist = np.zeros(n_steps + 1, dtype=float)
    mid_lo = ny // 2
    mid_hi = (ny + 1) // 2

    if method == "oldroyd_b_pde":
        exp_rel = math.exp(-dt_sub / lam)
        phi_rel = -math.expm1(-dt_sub / lam)

    for k in range(n_steps):
        if method == "oldroyd_b_pde":
            for _ in range(n_sub):
                div_tau_p = (tau_xy[1:] - tau_xy[:-1]) / dy
                rhs_u = u[1:-1] + (dt_sub / rho) * (dpdx_neg + div_tau_p)
                u[1:-1] = (2.0 / float(ny)) * _dst1_1d(_dst1_1d(rhs_u) / denom_visc)
                u[0] = 0.0
                u[-1] = 0.0
                gdot = (u[1:] - u[:-1]) / dy
                # Exact exponential integrator for Oldroyd-B shear components over dt_sub:
                tau_xy_new = exp_rel * tau_xy + (G0 * lam * phi_rel) * gdot
                tau_xy_mid = 0.5 * (tau_xy + tau_xy_new)
                tau_xx = exp_rel * tau_xx + (2.0 * lam * phi_rel) * gdot * tau_xy_mid
                tau_xy = tau_xy_new
        else:
            div_tau_p = (tau_xy[1:] - tau_xy[:-1]) / dy
            rhs_u = u[1:-1] + (dt / rho) * (dpdx_neg + div_tau_p)
            u[1:-1] = (2.0 / float(ny)) * _dst1_1d(_dst1_1d(rhs_u) / denom_visc)
            u[0] = 0.0
            u[-1] = 0.0
            gdot = (u[1:] - u[:-1]) / dy

            ds = dt / lam
            if "bcf" in method:
                n_half = max(1, n_fields // 2)
                dw_h = rng.normal(0.0, math.sqrt(ds), size=(1, n_half, 2))
                dw_0 = np.concatenate([dw_h, -dw_h], axis=1)
                if dw_0.shape[1] < n_fields:
                    dw_0 = np.concatenate(
                        [dw_0, rng.normal(0.0, math.sqrt(ds), size=(1, n_fields - dw_0.shape[1], 2))], axis=1
                    )
                dW = np.broadcast_to(dw_0, (ny, n_fields, 2))
            else:
                dW = rng.normal(0.0, math.sqrt(ds), size=(ny, n_fields, 2))

            if method in ("bcf_hookean", "connfessit_hookean"):
                Qy_new = (Q[:, :, 1] - 0.25 * ds * Q[:, :, 1] + dW[:, :, 1]) / (1.0 + 0.25 * ds)
                Qy_mid = 0.5 * (Q[:, :, 1] + Qy_new)
                Qx_new = (Q[:, :, 0] + (lam * gdot[:, None] * Qy_mid - 0.25 * Q[:, :, 0]) * ds + dW[:, :, 0]) / (
                    1.0 + 0.25 * ds
                )
                Q[:, :, 0] = Qx_new
                Q[:, :, 1] = Qy_new
                tau_xy = G0 * np.mean(Q[:, :, 0] * Q[:, :, 1], axis=1)
                tau_xx = G0 * (np.mean(Q[:, :, 0] ** 2, axis=1) - 1.0)
                tau_yy = G0 * (np.mean(Q[:, :, 1] ** 2, axis=1) - 1.0)
            else:
                r2 = np.sum(Q**2, axis=2, keepdims=True)
                F_q = Q / np.maximum(1.0 - r2 / b_fene, 1e-9)
                RHS = Q.copy()
                RHS[:, :, 0] += lam * gdot[:, None] * Q[:, :, 1] * ds
                RHS = RHS - 0.25 * F_q * ds + dW
                Y_norm = np.linalg.norm(RHS, axis=2)
                R_new = solve_fene_cubic_radial(Y_norm, b_ext=b_fene, coeff_alpha=0.25 * ds)
                Q = R_new[:, :, None] * (RHS / np.maximum(Y_norm[:, :, None], 1e-15))
                r2_new = np.sum(Q**2, axis=2)
                f_new = 1.0 / np.maximum(1.0 - r2_new / b_fene, 1e-9)
                tau_xy = G0 * np.mean(Q[:, :, 0] * Q[:, :, 1] * f_new, axis=1)
                tau_xx = G0 * (np.mean((Q[:, :, 0] ** 2) * f_new, axis=1) - 1.0)
                tau_yy = G0 * (np.mean((Q[:, :, 1] ** 2) * f_new, axis=1) - 1.0)

        u_center_hist[k + 1] = 0.5 * float(u[mid_lo] + u[mid_hi])

    # Measure high-frequency spatial roughness ||d^2(tau_xy)/dy^2||_2 of stress profile:
    d2_tau = (tau_xy[2:] - 2.0 * tau_xy[1:-1] + tau_xy[:-2]) / (dy**2)
    roughness = float(np.sqrt(np.mean(d2_tau**2)))
    return {
        "y_nodes": y_nodes,
        "y_cells": y_cells,
        "t": t_hist,
        "u_centerline_hist": u_center_hist,
        "u_final": u,
        "tau_xy_final": tau_xy,
        "N1_final": tau_xx - tau_yy,
        "spatial_stress_roughness": roughness,
    }


def solve_2d_viscoelastic_cavity(
    nx: int = 27,
    ny: int = 27,
    wi: float = 0.8,
    beta_s: float = 0.5,
    re: float = 0.05,
    alpha_devss: float = 0.5,
    n_steps: int = 220,
    dt: float = 0.008,
    regularized_lid: bool = True,
) -> dict:
    """Lid-driven cavity flow of an Oldroyd-B fluid in two dimensions, via quasi-steady streamfunction-biharmonic capacitance with discrete DEVSS splitting, log-conformation transport, and cosine-transform Neumann pressure recovery.

    Note: ``trC = C_xx + C_yy`` is the in-plane 2-D conformation trace (equal to 2 at rest).
    """
    nx = as_int_param(nx, "nx", minimum=10)
    ny = as_int_param(ny, "ny", minimum=10)
    n_steps = as_int_param(n_steps, "n_steps", minimum=5)
    wi = as_real_float(wi, "wi")
    beta_s = as_real_float(beta_s, "beta_s")
    re = as_real_float(re, "re")
    alpha_devss = as_real_float(alpha_devss, "alpha_devss")
    dt = as_real_float(dt, "dt")
    if wi < 0.0 or not (0.0 < beta_s <= 1.0) or re <= 0.0 or alpha_devss < 0.0 or dt <= 0.0:
        raise ValueError("Invalid parameters for solve_2d_viscoelastic_cavity.")

    hx = 1.0 / (float(nx) + 1.0)
    hy = 1.0 / (float(ny) + 1.0)
    x = np.arange(1, nx + 1, dtype=float) * hx
    y = np.arange(1, ny + 1, dtype=float) * hy
    u_lid = 16.0 * (x**2) * ((1.0 - x) ** 2) if regularized_lid else np.ones_like(x)

    th_x = math.pi * np.arange(1, nx + 1, dtype=float) / (nx + 1.0)
    th_y = math.pi * np.arange(1, ny + 1, dtype=float) / (ny + 1.0)
    eig_lap = (4.0 / (hx**2)) * (np.sin(0.5 * th_x) ** 2)[:, None] + (4.0 / (hy**2)) * (np.sin(0.5 * th_y) ** 2)[
        None, :
    ]
    eig_bih = eig_lap**2

    # Exact clamped-wall biharmonic capacitance matrix on the 2*(nx + ny) boundary vorticity unknowns:
    m_bnd = 2 * (ny + nx)

    def _pack_bc(g_vec: np.ndarray) -> np.ndarray:
        src = np.zeros((nx, ny), dtype=float)
        src[0, :] += g_vec[0:ny] / (hx**2)
        src[-1, :] += g_vec[ny : 2 * ny] / (hx**2)
        src[:, 0] += g_vec[2 * ny : 2 * ny + nx] / (hy**2)
        src[:, -1] += g_vec[2 * ny + nx :] / (hy**2)
        return src

    def _trace_thom(psi_in: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                2.0 * psi_in[0, :] / (hx**2),
                2.0 * psi_in[-1, :] / (hx**2),
                2.0 * psi_in[:, 0] / (hy**2),
                2.0 * psi_in[:, -1] / (hy**2),
            ]
        )

    c_cap = np.eye(m_bnd, dtype=float)
    for k_b in range(m_bnd):
        ek = np.zeros(m_bnd, dtype=float)
        ek[k_b] = 1.0
        psi_k = _idst1_2d(_dst1_2d(_pack_bc(ek)) / eig_bih)
        c_cap[:, k_b] += _trace_thom(psi_k)

    c_inv = np.linalg.inv(c_cap)
    rhs_lid_g = np.zeros(m_bnd, dtype=float)
    rhs_lid_g[2 * ny + nx :] = -2.0 * u_lid / hy

    def _solve_clamped_stokes(curl_rhs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        psi_0 = _idst1_2d(_dst1_2d(curl_rhs) / eig_bih)
        g_bnd = c_inv @ (rhs_lid_g - _trace_thom(psi_0))
        return _idst1_2d(_dst1_2d(curl_rhs + _pack_bc(g_bnd)) / eig_bih), g_bnd

    def _velocity_from_psi(psi_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_full = np.zeros((nx + 2, ny + 2), dtype=float)
        p_full[1:-1, 1:-1] = psi_in
        u_out = (p_full[1:-1, 2:] - p_full[1:-1, :-2]) / (2.0 * hy)
        v_out = -(p_full[2:, 1:-1] - p_full[:-2, 1:-1]) / (2.0 * hx)
        return u_out, v_out

    def _vel_grad_and_adv(u_in: np.ndarray, v_in: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_f = np.zeros((nx + 2, ny + 2), dtype=float)
        u_f[1:-1, 1:-1] = u_in
        u_f[1:-1, -1] = u_lid
        v_f = np.zeros((nx + 2, ny + 2), dtype=float)
        v_f[1:-1, 1:-1] = v_in
        L_xx = (u_f[2:, 1:-1] - u_f[:-2, 1:-1]) / (2.0 * hx)
        L_xy = (u_f[1:-1, 2:] - u_f[1:-1, :-2]) / (2.0 * hy)
        L_yx = (v_f[2:, 1:-1] - v_f[:-2, 1:-1]) / (2.0 * hx)
        L_yy = -L_xx
        adv_x = u_in * L_xx + v_in * L_xy
        adv_y = u_in * L_yx + v_in * L_yy
        return L_xx, L_xy, L_yx, L_yy, adv_x, adv_y

    is_ve = (wi > 0.0) and (beta_s < 1.0)
    visc_eff = float(beta_s + alpha_devss * (1.0 - beta_s)) if is_ve else 1.0
    Psi_xx = np.zeros((nx, ny), dtype=float)
    Psi_yy = np.zeros((nx, ny), dtype=float)
    Psi_xy = np.zeros((nx, ny), dtype=float)
    C_xx = np.ones((nx, ny), dtype=float)
    C_yy = np.ones((nx, ny), dtype=float)
    C_xy = np.zeros((nx, ny), dtype=float)
    psi_stream, g_bnd = _solve_clamped_stokes(np.zeros((nx, ny), dtype=float))
    u = np.zeros((nx, ny), dtype=float)
    v = np.zeros((nx, ny), dtype=float)
    fx_p = np.zeros((nx, ny), dtype=float)
    fy_p = np.zeros((nx, ny), dtype=float)

    res_hist: list[float] = []
    for _ in range(n_steps):
        u_old = u.copy()
        u, v = _velocity_from_psi(psi_stream)
        L_xx, L_xy, L_yx, L_yy, adv_x, adv_y = _vel_grad_and_adv(u, v)

        if is_ve:
            Psi_xx, Psi_yy, Psi_xy, C_xx, C_yy, C_xy = _log_step_2d_field(
                Psi_xx, Psi_yy, Psi_xy, u, v, L_xx, L_xy, L_yx, L_yy, hx, hy, dt, wi=wi, periodic_x=False
            )
            g_mod = (1.0 - beta_s) / wi
            t_xx = g_mod * (C_xx - 1.0)
            t_yy = g_mod * (C_yy - 1.0)
            t_xy = g_mod * C_xy

            tp_xx = np.pad(t_xx, 1, mode="edge")
            tp_yy = np.pad(t_yy, 1, mode="edge")
            tp_xy = np.pad(t_xy, 1, mode="edge")
            fx_p = (tp_xx[2:, 1:-1] - tp_xx[:-2, 1:-1]) / (2.0 * hx) + (tp_xy[1:-1, 2:] - tp_xy[1:-1, :-2]) / (
                2.0 * hy
            )
            fy_p = (tp_xy[2:, 1:-1] - tp_xy[:-2, 1:-1]) / (2.0 * hx) + (tp_yy[1:-1, 2:] - tp_yy[1:-1, :-2]) / (
                2.0 * hy
            )
            fp_x = np.pad(fx_p, 1, mode="edge")
            fp_y = np.pad(fy_p, 1, mode="edge")
            curl_p = (fp_y[2:, 1:-1] - fp_y[:-2, 1:-1]) / (2.0 * hx) - (fp_x[1:-1, 2:] - fp_x[1:-1, :-2]) / (2.0 * hy)

            # Exact discrete DEVSS biharmonic split: add alpha*(1-beta_s)*Delta^2(psi^k) to RHS to match LHS stencil:
            dev_coef = alpha_devss * (1.0 - beta_s)
            lap2_old = _idst1_2d(_dst1_2d(psi_stream) * eig_bih) - _pack_bc(g_bnd)
            curl_s = curl_p + dev_coef * lap2_old
        else:
            curl_s = np.zeros_like(psi_stream)

        ap_x = np.pad(adv_x, 1, mode="constant")
        ap_y = np.pad(adv_y, 1, mode="constant")
        curl_adv = (ap_y[2:, 1:-1] - ap_y[:-2, 1:-1]) / (2.0 * hx) - (ap_x[1:-1, 2:] - ap_x[1:-1, :-2]) / (2.0 * hy)

        psi_target, g_target = _solve_clamped_stokes((curl_s - re * curl_adv) / visc_eff)
        psi_stream = 0.55 * psi_stream + 0.45 * psi_target
        g_bnd = 0.55 * g_bnd + 0.45 * g_target
        res_hist.append(float(np.sqrt(np.mean((u - u_old) ** 2))))

    # Synchronize velocity (u, v) and advection terms with the final updated streamfunction before pressure recovery:
    u, v = _velocity_from_psi(psi_stream)
    _, _, _, _, adv_x, adv_y = _vel_grad_and_adv(u, v)

    # Reconstruct zero-mean pressure from full momentum balance grad(p) = visc*Lap(u) + div(tau_p) - Re*(u.grad u):
    u_f = np.zeros((nx + 2, ny + 2), dtype=float)
    u_f[1:-1, 1:-1] = u
    u_f[1:-1, -1] = u_lid
    v_f = np.zeros((nx + 2, ny + 2), dtype=float)
    v_f[1:-1, 1:-1] = v
    lap_u = (u_f[2:, 1:-1] - 2.0 * u + u_f[:-2, 1:-1]) / (hx**2) + (u_f[1:-1, 2:] - 2.0 * u + u_f[1:-1, :-2]) / (hy**2)
    lap_v = (v_f[2:, 1:-1] - 2.0 * v + v_f[:-2, 1:-1]) / (hx**2) + (v_f[1:-1, 2:] - 2.0 * v + v_f[1:-1, :-2]) / (hy**2)
    visc_p = beta_s if is_ve else 1.0
    gx_mom = visc_p * lap_u + fx_p - re * adv_x
    gy_mom = visc_p * lap_v + fy_p - re * adv_y
    gx_face = np.zeros((nx + 1, ny), dtype=float)
    gy_face = np.zeros((nx, ny + 1), dtype=float)
    gx_face[1:-1, :] = 0.5 * (gx_mom[:-1, :] + gx_mom[1:, :])
    gy_face[:, 1:-1] = 0.5 * (gy_mom[:, :-1] + gy_mom[:, 1:])
    div_mom = (gx_face[1:, :] - gx_face[:-1, :]) / hx + (gy_face[:, 1:] - gy_face[:, :-1]) / hy
    p = _dct2_poisson_neumann_2d(-div_mom, hx, hy)

    i0, j0 = np.unravel_index(int(np.argmin(psi_stream)), psi_stream.shape)
    vx_sub, vy_sub = float(x[i0]), float(y[j0])
    if 1 <= i0 <= nx - 2:
        denom_x = psi_stream[i0 + 1, j0] - 2.0 * psi_stream[i0, j0] + psi_stream[i0 - 1, j0]
        if denom_x > 1e-12:
            vx_sub -= 0.5 * hx * float(psi_stream[i0 + 1, j0] - psi_stream[i0 - 1, j0]) / float(denom_x)
    if 1 <= j0 <= ny - 2:
        denom_y = psi_stream[i0, j0 + 1] - 2.0 * psi_stream[i0, j0] + psi_stream[i0, j0 - 1]
        if denom_y > 1e-12:
            vy_sub -= 0.5 * hy * float(psi_stream[i0, j0 + 1] - psi_stream[i0, j0 - 1]) / float(denom_y)
    vortex_xy = (vx_sub, vy_sub)

    half_tr = 0.5 * (Psi_xx + Psi_yy)
    r_rad = np.hypot(0.5 * (Psi_xx - Psi_yy), Psi_xy)
    C_xx_f = np.exp(half_tr + r_rad)
    C_yy_f = np.exp(half_tr - r_rad)
    det_c = np.exp(Psi_xx + Psi_yy)

    return {
        "x": x,
        "y": y,
        "u": u,
        "v": v,
        "p": p,
        "streamfunction": psi_stream,
        "Psi_xx": Psi_xx,
        "Psi_yy": Psi_yy,
        "Psi_xy": Psi_xy,
        "trC": C_xx_f + C_yy_f,
        "detC_min": float(np.min(det_c)),
        "vortex_center": vortex_xy,
        "residual_hist": np.array(res_hist),
    }


def solve_2d_wavy_contraction_channel(
    nx: int = 40,
    ny: int = 24,
    constriction_eps: float = 0.30,
    wi: float = 1.2,
    beta_s: float = 0.4,
    n_steps: int = 260,
    dt: float = 0.005,
) -> dict:
    """Log-conformation solution in a periodic channel with wavy walls and a prescribed lubrication velocity field; returns N1, the 2-D in-plane trace trC (= 2 at rest), and the Pakdel-McKinley number M(x, y) (using N1 as the tensile normal-stress proxy)."""
    nx = as_int_param(nx, "nx", minimum=12)
    ny = as_int_param(ny, "ny", minimum=8)
    n_steps = as_int_param(n_steps, "n_steps", minimum=1)
    constriction_eps = as_real_float(constriction_eps, "constriction_eps")
    wi = as_real_float(wi, "wi")
    beta_s = as_real_float(beta_s, "beta_s")
    dt = as_real_float(dt, "dt")
    if not (0.0 <= constriction_eps < 0.7) or wi < 0.0 or not (0.0 < beta_s <= 1.0) or dt <= 0.0:
        raise ValueError("Invalid parameters for solve_2d_wavy_contraction_channel.")

    L_len = 2.0 * math.pi
    hx = L_len / float(nx)
    x = (np.arange(nx, dtype=float) + 0.5) * hx
    xi_y = (np.arange(ny, dtype=float) + 0.5) / float(ny)  # mapped transverse coordinate in (0, 1)

    # Smooth symmetric wavy half-height H(x) = 1 - eps * cos(x), throat at x = 0 & 2*pi, expansion at x = pi:
    H_x = 1.0 - constriction_eps * np.cos(x)
    dH_dx = constriction_eps * np.sin(x)
    d2H_dx2 = constriction_eps * np.cos(x)
    y_phys = (2.0 * xi_y[None, :] - 1.0) * H_x[:, None]
    x_phys = np.broadcast_to(x[:, None], (nx, ny))

    # Lubrication-consistent incompressible base kinematics + viscoelastic Log-Conformation evolution:
    # Volumetric flow Q0 = 4/3 -> u(x, y) = (3 * Q0 / (4 * H(x))) * (1 - (y/H)^2), v = u * (y/H) * dH/dx
    eta_norm = 2.0 * xi_y[None, :] - 1.0  # in (-1, 1); constant-eta curves are exact streamlines (d eta / dt == 0)
    q0 = 4.0 / 3.0
    u = (0.75 * q0 / H_x[:, None]) * (1.0 - eta_norm**2)
    v = u * eta_norm * dH_dx[:, None]

    # Exact physical velocity gradients L_ij = du_i/dx_j including mapped-coordinate chain rule (d/dx)|_y = (d/dx)|_eta - (eta H'/H)(d/deta):
    du_dx = (0.75 * q0 * dH_dx[:, None] / (H_x[:, None] ** 2)) * (-1.0 + 3.0 * (eta_norm**2))
    du_dy = -1.5 * q0 * eta_norm / (H_x[:, None] ** 2)
    dv_dy = -du_dx  # Exact incompressibility div(u) == 0
    dv_dx_const_eta = (
        0.75
        * q0
        * (eta_norm - eta_norm**3)
        * (d2H_dx2[:, None] * H_x[:, None] - dH_dx[:, None] ** 2)
        / (H_x[:, None] ** 2)
    )
    dv_dx = dv_dx_const_eta - eta_norm * dH_dx[:, None] * dv_dy

    Psi_xx = np.zeros((nx, ny), dtype=float)
    Psi_yy = np.zeros((nx, ny), dtype=float)
    Psi_xy = np.zeros((nx, ny), dtype=float)
    C_xx = np.ones((nx, ny), dtype=float)
    C_yy = np.ones((nx, ny), dtype=float)
    C_xy = np.zeros((nx, ny), dtype=float)
    v_mapped = np.zeros_like(v)  # Because d(eta)/dt = (v - u * eta * H') / H == 0, advection is purely along constant-eta streamlines

    if wi > 0.0:
        for _ in range(n_steps):
            Psi_xx, Psi_yy, Psi_xy, C_xx, C_yy, C_xy = _log_step_2d_field(
                Psi_xx, Psi_yy, Psi_xy, u, v_mapped, du_dx, du_dy, dv_dx, dv_dy, hx, 1.0, dt, wi=wi, periodic_x=True
            )

    g_mod = (1.0 - beta_s) / wi if wi > 0.0 else 0.0
    tau_xx = g_mod * (C_xx - 1.0)
    tau_yy = g_mod * (C_yy - 1.0)
    tau_xy = g_mod * C_xy
    n1_field = tau_xx - tau_yy
    tr_c = C_xx + C_yy

    # Exact streamline curvature kappa = |y_s''(x)| / (1 + (y_s'(x))^2)^(3/2) for y_s(x) = eta * H(x):
    slope_s = eta_norm * dH_dx[:, None]
    kappa = np.abs(eta_norm * d2H_dx2[:, None]) / ((1.0 + slope_s**2) ** 1.5)
    r_curv = np.where(kappa > 1e-15, 1.0 / np.where(kappa > 1e-15, kappa, 1.0), np.inf)
    speed = np.hypot(u, v)
    gdot_mag = np.sqrt(2.0 * (du_dx**2 + dv_dy**2) + (du_dy + dv_dx) ** 2)
    pm = pakdel_mckinley_criterion(speed, r_curv, lam=wi, tau_11=np.maximum(n1_field, 0.0), eta0_shear_rate=gdot_mag)

    return {
        "x_grid": x_phys,
        "y_grid": y_phys,
        "H_wall": H_x,
        "u": u,
        "v": v,
        "N1_field": n1_field,
        "tau_xy_field": tau_xy,
        "trC_field": tr_c,
        "detC_min": float(np.min(np.exp(Psi_xx + Psi_yy))),
        "pakdel_M_field": pm["M_pakdel"],
    }
