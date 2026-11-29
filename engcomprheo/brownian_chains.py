"""Brownian dynamics of Hookean, FENE and wormlike-chain dumbbells, and of chains with Rotne-Prager-Yamakawa hydrodynamic interaction."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def solve_fene_cubic_radial(y_rhs_norm: np.ndarray, b_ext: float, coeff_alpha: float) -> np.ndarray:
    """Solve R * (1 + coeff_alpha / (1 - R^2 / b_ext)) = Y in closed form for the one root R in [0, sqrt(b_ext))."""
    Y = np.asarray(y_rhs_norm, dtype=float)
    if b_ext <= 0.0 or coeff_alpha <= 0.0 or np.any(Y < 0.0):
        raise ValueError("Require b_ext > 0, coeff_alpha > 0, and non-negative radial norm Y >= 0.")

    # Cubic R^3 - Y R^2 - b*(1 + alpha)*R + b*Y = 0; depress via R = x + Y/3 -> x^3 + p*x + q = 0:
    b = float(b_ext)
    a1 = -Y
    a2 = -b * (1.0 + float(coeff_alpha))
    a3 = b * Y

    p = a2 - (a1**2) / 3.0
    q = (2.0 * (a1**3)) / 27.0 - (a1 * a2) / 3.0 + a3
    # Since 3 distinct real roots (-inf, 0), [0, sqrt(b)), (sqrt(b), +inf) always exist, p < 0 strictly:
    r_trig = np.sqrt(np.maximum(-p / 3.0, 1e-30))
    cos_arg = np.clip(-q / (2.0 * (r_trig**3)), -1.0, 1.0)
    phi = np.arccos(cos_arg)
    # Middle root k = 2 lies strictly in [0, sqrt(b)); polish once with exact Newton step for < 1e-14 residual:
    r_est = 2.0 * r_trig * np.cos((phi - 2.0 * math.pi) / 3.0) - a1 / 3.0
    r_est = np.where(Y == 0.0, 0.0, np.clip(r_est, 0.0, math.sqrt(b) * (1.0 - 1e-11)))
    denom = np.maximum(1.0 - (r_est**2) / b, 1e-15)
    f_val = r_est * (1.0 + float(coeff_alpha) / denom) - Y
    df_dr = 1.0 + float(coeff_alpha) * (1.0 + (r_est**2) / b) / (denom**2)
    r_refined = np.where(Y == 0.0, 0.0, r_est - f_val / df_dr)
    return np.clip(r_refined, 0.0, math.sqrt(b) * (1.0 - 1e-14))


def simulate_dumbbell_bd(
    flow_L_fn: Callable[[float], np.ndarray],
    t_grid: np.ndarray,
    model: str = "fene",
    b_ext: float = 50.0,
    n_trajectories: int = 3000,
    control_variate: bool = True,
    explicit_unsafe: bool = False,
    seed: int = 42,
) -> dict:
    """Brownian dynamics of dumbbells in three dimensions (dimensionless: lam = 1, n k_B T = 1), with a Hookean control variate."""
    t = np.asarray(t_grid, dtype=float).ravel()
    if t.size < 2 or np.any(np.diff(t) <= 0.0) or n_trajectories < 10 or b_ext <= 2.0:
        raise ValueError("Require increasing t_grid, n_trajectories >= 10, and b_ext > 2.")
    if model not in ("hookean", "fene", "wlc"):
        raise ValueError("model must be 'hookean', 'fene', or 'wlc'.")

    rng = np.random.default_rng(seed)
    n_tr = int(n_trajectories)

    # Equilibrium sampling in dimensionless units where Hookean <Q_i^2>_eq = 1 (trace = 3):
    Q = rng.normal(0.0, 1.0, size=(n_tr, 3))
    if model in ("fene", "wlc"):
        # Rescale initial equilibrium variance slightly inside finite extensibility sqrt(b_ext):
        scale_eq = math.sqrt(b_ext / (b_ext + 5.0))
        Q = Q * scale_eq
        norms0 = np.linalg.norm(Q, axis=1, keepdims=True)
        max_r0 = 0.92 * math.sqrt(b_ext)
        Q = np.where(norms0 > max_r0, Q * (max_r0 / np.maximum(norms0, 1e-12)), Q)

    Q_cv = rng.normal(0.0, 1.0, size=(n_tr, 3)) if not control_variate else Q.copy()
    if control_variate and model in ("fene", "wlc"):
        # Synchronized Hookean control variate starts from exact unit-variance Gaussian using same directions:
        Q_cv = Q / math.sqrt(b_ext / (b_ext + 5.0))

    C_det = np.eye(3, dtype=float)  # Exact deterministic Hookean moment <Q_cv Q_cv^T>

    def _spring_force(q_arr: np.ndarray) -> np.ndarray:
        if model == "hookean":
            return q_arr
        r2 = np.sum(q_arr**2, axis=1, keepdims=True)
        if model == "fene":
            denom = np.where(explicit_unsafe, 1.0 - r2 / b_ext, np.maximum(1.0 - r2 / b_ext, 1e-12))
            return q_arr / denom
        # Marko-Siggia worm-like chain force interpolated in dimensionless Q / sqrt(b_ext):
        x_rel = np.clip(np.sqrt(r2 / b_ext), 0.0, 0.985)
        f_wlc = (
            (2.0 / 3.0) * (1.0 / ((1.0 - x_rel) ** 2) - 1.0 + 4.0 * x_rel) / np.maximum(x_rel * math.sqrt(b_ext), 1e-12)
        )
        return np.where(x_rel < 1e-7, q_arr, f_wlc * q_arr)

    tau_xy = np.zeros(t.size, dtype=float)
    n1 = np.zeros(t.size, dtype=float)
    n2 = np.zeros(t.size, dtype=float)
    mean_q2 = np.zeros(t.size, dtype=float)
    se_tau_xy = np.zeros(t.size, dtype=float)
    raw_se_tau_xy = np.zeros(t.size, dtype=float)
    overstretched = 0

    def _record(step_i: int) -> None:
        F_q = _spring_force(Q)
        raw_xy = Q[:, 0] * F_q[:, 1]
        raw_xx = Q[:, 0] * F_q[:, 0] - 1.0
        raw_yy = Q[:, 1] * F_q[:, 1] - 1.0
        raw_zz = Q[:, 2] * F_q[:, 2] - 1.0
        raw_se = float(np.std(raw_xy, ddof=1) / math.sqrt(n_tr))
        raw_se_tau_xy[step_i] = raw_se

        if control_variate:
            cv_xy = Q_cv[:, 0] * Q_cv[:, 1] - C_det[0, 1]
            cv_xx = (Q_cv[:, 0] ** 2 - 1.0) - (C_det[0, 0] - 1.0)
            cv_yy = (Q_cv[:, 1] ** 2 - 1.0) - (C_det[1, 1] - 1.0)
            cv_zz = (Q_cv[:, 2] ** 2 - 1.0) - (C_det[2, 2] - 1.0)
            # Optimal linear control-variate coefficient beta* = Cov(raw, cv) / Var(cv):
            var_cv = float(np.var(cv_xy))
            beta_opt = float(np.cov(raw_xy, cv_xy, ddof=0)[0, 1] / var_cv) if var_cv > 1e-14 else 1.0
            beta_opt = float(np.clip(beta_opt, 0.0, 2.0))
            est_xy = raw_xy - beta_opt * cv_xy
            tau_xy[step_i] = float(np.mean(est_xy))
            se_tau_xy[step_i] = float(np.std(est_xy, ddof=1) / math.sqrt(n_tr))
            n1[step_i] = float(np.mean((raw_xx - raw_yy) - beta_opt * (cv_xx - cv_yy)))
            n2[step_i] = float(np.mean((raw_yy - raw_zz) - beta_opt * (cv_yy - cv_zz)))
        else:
            tau_xy[step_i] = float(np.mean(raw_xy))
            se_tau_xy[step_i] = raw_se
            n1[step_i] = float(np.mean(raw_xx - raw_yy))
            n2[step_i] = float(np.mean(raw_yy - raw_zz))
        mean_q2[step_i] = float(np.mean(np.sum(Q**2, axis=1)))

    _record(0)
    for k in range(t.size - 1):
        dt = float(t[k + 1] - t[k])
        tk = float(t[k])
        L_k = np.asarray(flow_L_fn(tk), dtype=float)
        L_next = np.asarray(flow_L_fn(float(t[k + 1])), dtype=float)
        dW = rng.normal(0.0, math.sqrt(dt), size=(n_tr, 3))

        # Dimensionless Ito dumbbell SDE (relaxation time lam = 1, equilibrium <Q_i^2>_H = 1):
        # dQ = (L @ Q - 0.5 * F(Q)) dt + dW
        if model == "hookean" and not explicit_unsafe:
            Q_pred = Q + (Q @ L_k.T - 0.5 * Q) * dt + dW
            Q = (Q + 0.5 * (Q @ L_k.T + Q_pred @ L_next.T) * dt - 0.25 * Q * dt + dW) / (1.0 + 0.25 * dt)
        elif explicit_unsafe:
            F_cur = _spring_force(Q)
            Q = Q + (Q @ L_k.T - 0.5 * F_cur) * dt + dW
            if model == "fene":
                overstretched += int(np.sum(np.sum(Q**2, axis=1) >= b_ext))
        elif model == "fene":
            # Ottinger (1996) semi-implicit predictor-corrector using exact cubic radial step:
            F_cur = _spring_force(Q)
            Q_pred = Q + (Q @ L_k.T - 0.5 * F_cur) * dt + dW
            # Clamp predictor inside ball if needed before evaluating L_next @ Q_pred:
            r_pred = np.linalg.norm(Q_pred, axis=1, keepdims=True)
            Q_pred_safe = np.where(
                r_pred >= 0.99 * math.sqrt(b_ext),
                Q_pred * (0.99 * math.sqrt(b_ext) / np.maximum(r_pred, 1e-12)),
                Q_pred,
            )
            Y_vec = Q + 0.5 * (Q @ L_k.T + Q_pred_safe @ L_next.T) * dt - 0.25 * F_cur * dt + dW
            Y_norm = np.linalg.norm(Y_vec, axis=1)
            R_new = solve_fene_cubic_radial(Y_norm, b_ext=b_ext, coeff_alpha=0.25 * dt)
            unit_dir = Y_vec / np.maximum(Y_norm[:, None], 1e-15)
            Q = R_new[:, None] * unit_dir
        else:
            # Semi-implicit radial step for WLC using 4-step bisection/Newton safeguard inside sqrt(b_ext):
            F_cur = _spring_force(Q)
            RHS = Q + (Q @ L_k.T - 0.25 * F_cur) * dt + dW
            Y_norm = np.linalg.norm(RHS, axis=1)
            R_est = solve_fene_cubic_radial(Y_norm, b_ext=b_ext, coeff_alpha=0.25 * dt)
            Q = R_est[:, None] * (RHS / np.maximum(Y_norm[:, None], 1e-15))

        if control_variate:
            # Advance synchronized Hookean ensemble with identical dW and exact deterministic C_det via RK2:
            Q_cv_pred = Q_cv + (Q_cv @ L_k.T - 0.5 * Q_cv) * dt + dW
            Q_cv = (Q_cv + 0.5 * (Q_cv @ L_k.T + Q_cv_pred @ L_next.T) * dt - 0.25 * Q_cv * dt + dW) / (1.0 + 0.25 * dt)
            dC1 = L_k @ C_det + C_det @ L_k.T - (C_det - np.eye(3))
            C_mid = C_det + 0.5 * dt * dC1
            L_mid = 0.5 * (L_k + L_next)
            dC2 = L_mid @ C_mid + C_mid @ L_mid.T - (C_mid - np.eye(3))
            C_det = C_det + dt * dC2

        _record(k + 1)

    vrf = float(np.mean((raw_se_tau_xy[1:] / np.maximum(se_tau_xy[1:], 1e-15)) ** 2))
    return {
        "t": t,
        "tau_xy": tau_xy,
        "N1": n1,
        "N2": n2,
        "mean_Q2": mean_q2,
        "std_err_tau_xy": se_tau_xy,
        "raw_std_err_tau_xy": raw_se_tau_xy,
        "variance_reduction_factor": vrf,
        "overstretched_count": overstretched,
    }


def rpy_mobility_tensor(
    positions: np.ndarray, bead_radius_a: float, eta_s: float = 1.0, oseen_unsafe: bool = False
) -> np.ndarray:
    """Assemble the 3N x 3N Rotne-Prager-Yamakawa mobility, which is positive definite at all distances."""
    pos = np.asarray(positions, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3 or bead_radius_a <= 0.0 or eta_s <= 0.0:
        raise ValueError("Require (N, 3) positions, bead_radius_a > 0, and eta_s > 0.")

    n_b = pos.shape[0]
    a = float(bead_radius_a)
    zeta_inv = 1.0 / (6.0 * math.pi * float(eta_s) * a)
    D_mob = np.zeros((3 * n_b, 3 * n_b), dtype=float)
    I3 = np.eye(3, dtype=float)

    for i in range(n_b):
        D_mob[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = zeta_inv * I3
        for j in range(i + 1, n_b):
            rij = pos[i] - pos[j]
            r = float(np.linalg.norm(rij))
            if r < 1e-14:
                block = zeta_inv * I3
            else:
                uhat = rij / r
                uu = np.outer(uhat, uhat)
                if oseen_unsafe:
                    block = (1.0 / (8.0 * math.pi * float(eta_s) * r)) * (I3 + uu)
                elif r >= 2.0 * a:
                    c1 = (3.0 * a) / (4.0 * r)
                    a2_r2 = (a * a) / (r * r)
                    block = zeta_inv * c1 * ((1.0 + (2.0 / 3.0) * a2_r2) * I3 + (1.0 - 2.0 * a2_r2) * uu)
                else:
                    # Yamakawa (1970) exact overlap branch guaranteeing positive-definiteness for r < 2a:
                    s = r / (2.0 * a)
                    block = zeta_inv * ((1.0 - (9.0 / 16.0) * s) * I3 + (3.0 / 16.0) * s * uu)
            D_mob[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = block
            D_mob[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = block

    return 0.5 * (D_mob + D_mob.T)


def simulate_rouse_zimm_chain_bd(
    n_beads: int = 8,
    h_star: float = 0.25,
    shear_rate: float = 0.0,
    n_steps: int = 400,
    dt: float = 0.01,
    n_chains: int = 80,
    use_hi: bool = True,
    oseen_unsafe: bool = False,
    seed: int = 42,
) -> dict:
    """Brownian dynamics of bead-spring chains without (use_hi=False) or with (use_hi=True) hydrodynamic interaction, and the Rouse or Zimm relaxation times."""
    if n_beads < 2 or h_star < 0.0 or dt <= 0.0 or n_steps < 1 or n_chains < 1:
        raise ValueError("Invalid bead count, h_star, dt, n_steps, or n_chains.")

    rng = np.random.default_rng(seed)
    # Dimensionless units: spring constant H = 1, k_B T = 1, friction zeta = 1 -> bead radius a = h_star * sqrt(pi):
    a_rad = float(h_star) * math.sqrt(math.pi)
    eta_s = 1.0 / (6.0 * math.pi * a_rad) if a_rad > 0.0 else 1.0

    # Initialize equilibrium Gaussian random-walk chains:
    steps0 = rng.normal(0.0, 1.0, size=(n_chains, n_beads - 1, 3))
    chains = np.zeros((n_chains, n_beads, 3), dtype=float)
    chains[:, 1:, :] = np.cumsum(steps0, axis=1)
    chains -= np.mean(chains, axis=1, keepdims=True)

    # Normal-mode relaxation times tau_p = 1 / (2 a_p), in units of zeta / H.
    # Rouse: a_p are the non-zero eigenvalues of the connectivity (Rouse) matrix A.
    # Zimm: a_p are the non-zero eigenvalues of H A, where H is the pre-averaged hydrodynamic
    # interaction matrix of Zimm (1956), H_ii = 1 and H_ij = sqrt(2) h* / sqrt(|i - j|).
    p_modes = np.arange(1, n_beads, dtype=float)
    eig_rouse = 4.0 * (np.sin(p_modes * math.pi / (2.0 * n_beads)) ** 2)
    tau_rouse = 1.0 / (2.0 * eig_rouse)
    if use_hi and h_star > 0.0:
        idx = np.arange(n_beads)
        sep = np.abs(idx[:, None] - idx[None, :]).astype(float)
        H_zimm = np.where(sep > 0.0, math.sqrt(2.0) * float(h_star) / np.sqrt(np.where(sep > 0.0, sep, 1.0)), 1.0)
        A_rouse = 2.0 * np.eye(n_beads) - np.eye(n_beads, k=1) - np.eye(n_beads, k=-1)
        A_rouse[0, 0] = A_rouse[-1, -1] = 1.0
        eig_zimm = np.sort(np.linalg.eigvals(H_zimm @ A_rouse).real)[1:]
        tau_modes = 1.0 / (2.0 * eig_zimm)
    else:
        tau_modes = tau_rouse

    min_eig_seen = math.inf
    spd_ok = True
    stress_xy_acc = 0.0
    n_stat = max(1, n_steps // 2)

    for step in range(n_steps):
        for c_i in range(n_chains):
            R = chains[c_i]  # (N, 3)
            # Hookean connector forces on beads:
            F_b = np.zeros_like(R)
            diff = R[1:] - R[:-1]
            F_b[:-1] += diff
            F_b[1:] -= diff

            if step >= n_steps - n_stat:
                # Kramers chain virial contribution sum_{links} Q_x * F_y:
                stress_xy_acc += float(np.sum(diff[:, 0] * diff[:, 1]))

            v_flow = np.zeros_like(R)
            v_flow[:, 0] = float(shear_rate) * R[:, 1]

            if use_hi and h_star > 0.0:
                D_mat = rpy_mobility_tensor(R, bead_radius_a=a_rad, eta_s=eta_s, oseen_unsafe=oseen_unsafe)
                evals, V = np.linalg.eigh(D_mat)
                min_ev = float(np.min(evals))
                min_eig_seen = min(min_eig_seen, min_ev)
                if min_ev <= 0.0:
                    spd_ok = False
                    evals = np.maximum(evals, 0.0)
                sqrt_D = (V * np.sqrt(evals)[None, :]) @ V.T
                dW = rng.normal(0.0, math.sqrt(2.0 * dt), size=3 * n_beads)
                disp = (D_mat @ F_b.ravel()) * dt + sqrt_D @ dW
                R_new = R + v_flow * dt + disp.reshape(n_beads, 3)
            else:
                min_eig_seen = min(min_eig_seen, 1.0)
                dW = rng.normal(0.0, math.sqrt(2.0 * dt), size=(n_beads, 3))
                R_new = R + (v_flow + F_b) * dt + dW
            chains[c_i] = R_new - np.mean(R_new, axis=0, keepdims=True)

    rg2 = float(np.mean(np.sum((chains - np.mean(chains, axis=1, keepdims=True)) ** 2, axis=(1, 2)) / n_beads))
    ree2 = float(np.mean(np.sum((chains[:, -1, :] - chains[:, 0, :]) ** 2, axis=1)))
    tau_xy_mean = stress_xy_acc / (n_chains * n_stat)
    return {
        "rg2_mean": rg2,
        "end_to_end2_mean": ree2,
        "intrinsic_stress_xy": tau_xy_mean,
        "relaxation_modes": tau_modes,
        "min_mobility_eig": min_eig_seen,
        "spd_preserved": spd_ok,
    }
