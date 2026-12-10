"""Brownian dynamics of Hookean, FENE and wormlike-chain dumbbells, and of chains with Rotne-Prager-Yamakawa hydrodynamic interaction."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float


def _wlc_spring_factor(x_rel: np.ndarray) -> np.ndarray:
    """Dimensionless Marko-Siggia wormlike-chain stiffness factor f(x) = F_WLC(Q)/Q with f(0) = 1."""
    x = np.asarray(x_rel, dtype=float)
    small = x < 1e-4
    x_safe = np.where(small, 0.5, np.clip(x, 0.0, 1.0 - 1e-14))
    # Scaled so F_WLC(Q) -> Q as Q -> 0: f(x) = [1/(1-x)^2 - 1 + 4x] / (6 x)
    f_exact = (1.0 / ((1.0 - x_safe) ** 2) - 1.0 + 4.0 * x_safe) / (6.0 * x_safe)
    f_taylor = 1.0 + 0.5 * x + (2.0 / 3.0) * (x**2) + (5.0 / 6.0) * (x**3) + (x**4)
    return np.where(small, f_taylor, f_exact)


def solve_wlc_radial(y_rhs_norm: np.ndarray, b_ext: float, coeff_alpha: float) -> np.ndarray:
    """Solve R * (1 + coeff_alpha * f_WLC(R / sqrt(b_ext))) = Y for the unique root R in [0, sqrt(b_ext))."""
    Y = as_real_array(y_rhs_norm, "y_rhs_norm")
    b_ext = as_real_float(b_ext, "b_ext")
    coeff_alpha = as_real_float(coeff_alpha, "coeff_alpha")
    if b_ext <= 0.0 or coeff_alpha <= 0.0 or np.any(Y < 0.0):
        raise ValueError("Require finite b_ext > 0, coeff_alpha > 0, and non-negative radial norm Y >= 0.")

    sb = math.sqrt(b_ext)
    y = Y / sb
    a = coeff_alpha

    # Solve in u = 1 - R/sqrt(b) in (0, 1] to preserve full precision near full extension:
    u_lo = np.sqrt(a / (6.0 * (y + 1.0 + a)))
    u_hi = np.ones_like(y)
    u_small = np.maximum(1.0 - y / (1.0 + a), u_lo)
    u_large = np.sqrt(a / np.maximum(6.0 * (y - 1.0 + 0.5 * a), a))
    u = np.where(y == 0.0, 1.0, np.clip(np.maximum(u_small, u_large), u_lo, 1.0))

    for _ in range(30):
        g = (1.0 - u) + (a / 6.0) * (1.0 / (u * u) - 1.0 + 4.0 * (1.0 - u)) - y
        dg = -1.0 + (a / 6.0) * (-2.0 / (u * u * u) - 4.0)
        u_lo = np.where(g > 0.0, np.maximum(u_lo, u), u_lo)
        u_hi = np.where(g < 0.0, np.minimum(u_hi, u), u_hi)
        u_new = u - g / dg
        bad = (~np.isfinite(u_new)) | (u_new <= u_lo) | (u_new >= u_hi)
        u = np.where(y == 0.0, 1.0, np.where(bad, 0.5 * (u_lo + u_hi), u_new))

    x = 1.0 - u
    # Polish moderate/small roots directly in x to avoid 1 - u cancellation near x = 0:
    mod_y = (y > 0.0) & (x < 0.5)
    xs = np.where(mod_y, x, 0.0)
    for _ in range(6):
        omx = 1.0 - xs
        gs = xs * (1.0 + a * _wlc_spring_factor(xs)) - y
        dgs = 1.0 + (a / 6.0) * (2.0 / (omx**3) + 4.0)
        xs = np.where(mod_y, np.clip(xs - gs / dgs, 0.0, 0.99), 0.0)
    x = np.where(mod_y, xs, x)
    r_max = math.nextafter(sb, 0.0)
    return np.where(Y == 0.0, 0.0, np.minimum(sb * x, r_max))


def solve_fene_cubic_radial(y_rhs_norm: np.ndarray, b_ext: float, coeff_alpha: float) -> np.ndarray:
    """Solve R * (1 + coeff_alpha / (1 - R^2 / b_ext)) = Y for the unique root R in [0, sqrt(b_ext)) without cancellation or overflow."""
    Y = as_real_array(y_rhs_norm, "y_rhs_norm")
    b_ext = as_real_float(b_ext, "b_ext")
    coeff_alpha = as_real_float(coeff_alpha, "coeff_alpha")
    if b_ext <= 0.0 or coeff_alpha <= 0.0 or np.any(Y < 0.0):
        raise ValueError("Require finite b_ext > 0, coeff_alpha > 0, and non-negative radial norm Y >= 0.")

    sb = math.sqrt(b_ext)
    y = Y / sb
    a = coeff_alpha

    # Reformulate in the gap variable u = 1 - R/sqrt(b) in (0, 1], where 1 - x^2 = u*(2 - u):
    # g(u) = (1 - u) * (1 + a / (u * (2 - u))) - y = 0 is strictly decreasing on (0, 1] with g(0+) = +inf, g(1) = -y <= 0.
    # Safe overflow-free lower bracket: u_lo = min(0.5, a / (4*(y + 1 + a))) satisfies g(u_lo) > 0 strictly for all y >= 0.
    u_lo = np.minimum(0.5, a / (4.0 * (y + 1.0 + a)))
    u_hi = np.ones_like(y)

    # Smooth initial guess combining small-y linear limit and large-y asymptote u ~ a / (2 * (y - 1 + 0.5*a)):
    u_small = 1.0 - y / (1.0 + a)
    u_large = a / np.maximum(2.0 * (y - 1.0) + a, a)
    u = np.where(y == 0.0, 1.0, np.clip(np.maximum(u_small, u_large), u_lo, 1.0))

    # Safeguarded Newton-bisection in u converges to full machine precision across all y in [0, 1e300]:
    for _ in range(36):
        denom = u * (2.0 - u)
        om_u = 1.0 - u
        g = om_u * (1.0 + a / denom) - y
        dg = -1.0 - a * (1.0 + om_u * om_u) / (denom * denom)
        u_lo = np.where(g > 0.0, np.maximum(u_lo, u), u_lo)
        u_hi = np.where(g < 0.0, np.minimum(u_hi, u), u_hi)
        u_new = u - g / dg
        bad = (~np.isfinite(u_new)) | (u_new <= u_lo) | (u_new >= u_hi)
        u = np.where(y == 0.0, 1.0, np.where(bad, 0.5 * (u_lo + u_hi), u_new))

    x = 1.0 - u
    # Polish moderate/small roots directly in x to avoid 1 - u cancellation near x = 0:
    mod_y = (y > 0.0) & (x < 0.5)
    xs = np.where(mod_y, x, 0.0)
    for _ in range(6):
        den_x = 1.0 - xs * xs
        fx = xs * (1.0 + a / den_x) - y
        dfx = 1.0 + a * (1.0 + xs * xs) / (den_x * den_x)
        xs = np.where(mod_y, np.clip(xs - fx / dfx, 0.0, 0.99), 0.0)
    x = np.where(mod_y, xs, x)

    r_max = math.nextafter(sb, 0.0)
    return np.where(Y == 0.0, 0.0, np.minimum(sb * x, r_max))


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
    t = as_real_array(t_grid, "t_grid").ravel()
    b_ext = as_real_float(b_ext, "b_ext")
    n_tr = as_int_param(n_trajectories, "n_trajectories", minimum=10)
    seed_i = as_int_param(seed, "seed", minimum=0)
    if t.size < 2 or np.any(np.diff(t) <= 0.0) or b_ext <= 2.0:
        raise ValueError("Require finite increasing t_grid, n_trajectories >= 10, and finite b_ext > 2.")
    if model not in ("hookean", "fene", "wlc"):
        raise ValueError("model must be 'hookean', 'fene', or 'wlc'.")

    def _eval_L(t_val: float) -> np.ndarray:
        L_m = as_real_array(flow_L_fn(t_val), "flow_L_fn(t)")
        if L_m.shape != (3, 3):
            raise ValueError("flow_L_fn(t) must return a finite real 3x3 velocity gradient tensor.")
        return L_m

    rng = np.random.default_rng(seed_i)

    # Equilibrium sampling in dimensionless units where Hookean <Q_i^2>_eq = 1 (trace = 3):
    Q_gauss = rng.normal(0.0, 1.0, size=(n_tr, 3))
    Q = Q_gauss.copy()
    if model in ("fene", "wlc"):
        # Exact 3-D isotropic radial Boltzmann sampling p(R) ~ R^2 exp(-U(R)) on [0, sqrt(b_ext)):
        # Concentrate grid around thermal peak x ~ sqrt(3 / b_ext) so arbitrarily large b_ext stays resolved:
        sb = math.sqrt(b_ext)
        x_th = min(0.95, 10.0 / sb)
        if x_th < 0.85:
            x_grid = np.unique(
                np.concatenate(
                    [
                        np.linspace(0.0, x_th, 1536),
                        np.geomspace(x_th, 1.0 - 1e-7, 513),
                    ]
                )
            )
        else:
            x_grid = np.linspace(0.0, 1.0 - 1e-7, 2048)

        if model == "fene":
            # U(R) = -(b/2) ln(1 - x^2) -> exp(-U(R)) = (1 - x^2)^(b/2)
            log_pdf = 2.0 * np.log(np.maximum(x_grid, 1e-300)) + (0.5 * b_ext) * np.log1p(-(x_grid**2))
        else:
            # F_WLC(Q) = Q * [1/(1-x)^2 - 1 + 4x] / (6x), x = R/sqrt(b)
            # U(R) = int_0^R F_WLC(r) dr = (b/6) * [1/(1-x) - 1 - x + 2x^2]
            u_pot = (b_ext / 6.0) * (1.0 / (1.0 - x_grid) - 1.0 - x_grid + 2.0 * (x_grid**2))
            log_pdf = 2.0 * np.log(np.maximum(x_grid, 1e-300)) - u_pot
        log_pdf[0] = -math.inf
        pdf = np.exp(log_pdf - float(np.max(log_pdf)))
        cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(x_grid))
        cdf = np.concatenate([[0.0], cdf / cdf[-1]])
        # Monotone quantile coupling from ||Q_gauss|| preserves the exact 3-D Boltzmann law of Q(0)
        # while maximizing correlation with the Hookean control variate:
        r_h = np.linalg.norm(Q_gauss, axis=1)
        erf_vals = np.array([math.erf(float(v)) for v in (r_h / math.sqrt(2.0))], dtype=float)
        u_coupled = np.clip(erf_vals - math.sqrt(2.0 / math.pi) * r_h * np.exp(-0.5 * (r_h**2)), 0.0, 1.0)
        r_eq = sb * np.interp(u_coupled, cdf, x_grid)
        dirs = Q_gauss / np.maximum(r_h[:, None], 1e-15)
        Q = r_eq[:, None] * dirs

    # Synchronized Hookean control variate uses the unclipped unit-variance Gaussian so E[Q_cv Q_cv^T] == I exactly:
    cv_active = bool(control_variate)
    Q_cv = Q_gauss.copy() if cv_active else rng.normal(0.0, 1.0, size=(n_tr, 3))
    C_det = np.eye(3, dtype=float)  # Exact discrete second moment <Q_cv Q_cv^T> matching Q_cv's CN update

    def _spring_force(q_arr: np.ndarray) -> np.ndarray:
        if model == "hookean":
            return q_arr
        r2 = np.sum(q_arr**2, axis=1, keepdims=True)
        if model == "fene":
            denom = np.where(explicit_unsafe, 1.0 - r2 / b_ext, np.maximum(1.0 - r2 / b_ext, 1e-12))
            return q_arr / denom
        # Marko-Siggia worm-like chain force scaled so F_WLC(Q) -> Q as Q -> 0:
        x_rel = np.sqrt(r2 / b_ext)
        if explicit_unsafe:
            x_safe = np.where(x_rel < 1e-4, 0.5, x_rel)
            f_raw = (1.0 / np.where(np.abs(1.0 - x_safe) > 1e-12, (1.0 - x_safe) ** 2, 1e-24) - 1.0 + 4.0 * x_safe) / (
                6.0 * x_safe
            )
            f_wlc = np.where(x_rel < 1e-4, _wlc_spring_factor(x_rel), f_raw)
        else:
            f_wlc = _wlc_spring_factor(np.clip(x_rel, 0.0, 1.0 - 1e-9))
        return f_wlc * q_arr

    tau_xy = np.zeros(t.size, dtype=float)
    n1 = np.zeros(t.size, dtype=float)
    n2 = np.zeros(t.size, dtype=float)
    mean_q2 = np.zeros(t.size, dtype=float)
    se_tau_xy = np.zeros(t.size, dtype=float)
    raw_se_tau_xy = np.zeros(t.size, dtype=float)
    overstretched = 0
    I3 = np.eye(3, dtype=float)

    def _record(step_i: int) -> None:
        nonlocal cv_active
        F_q = _spring_force(Q)
        raw_xy = Q[:, 0] * F_q[:, 1]
        raw_xx = Q[:, 0] * F_q[:, 0] - 1.0
        raw_yy = Q[:, 1] * F_q[:, 1] - 1.0
        raw_zz = Q[:, 2] * F_q[:, 2] - 1.0
        raw_se = float(np.std(raw_xy, ddof=1) / math.sqrt(n_tr))
        raw_se_tau_xy[step_i] = raw_se

        if cv_active:
            if (
                not (np.all(np.isfinite(Q_cv)) and np.all(np.isfinite(C_det)))
                or float(np.max(np.abs(C_det))) > 1e10
                or float(np.max(np.abs(Q_cv))) > 1e5
            ):
                # Hookean control variate diverged (e.g. supercritical extension Wi_ext > 0.5 for bounded FENE/WLC):
                # disable CV cleanly rather than contaminating bounded stress estimates with NaN/inf.
                cv_active = False

        if cv_active:
            cv_xy = Q_cv[:, 0] * Q_cv[:, 1] - C_det[0, 1]
            cv_n1 = (Q_cv[:, 0] ** 2 - Q_cv[:, 1] ** 2) - (C_det[0, 0] - C_det[1, 1])
            cv_n2 = (Q_cv[:, 1] ** 2 - Q_cv[:, 2] ** 2) - (C_det[1, 1] - C_det[2, 2])
            raw_n1 = raw_xx - raw_yy
            raw_n2 = raw_yy - raw_zz

            def _opt_beta(raw_v: np.ndarray, cv_v: np.ndarray) -> float:
                var_c = float(np.var(cv_v))
                if not math.isfinite(var_c) or var_c <= 1e-14:
                    return 0.0
                cov_rc = float(np.cov(raw_v, cv_v, ddof=0)[0, 1])
                if not math.isfinite(cov_rc):
                    return 0.0
                return float(np.clip(cov_rc / var_c, 0.0, 2.0))

            beta_xy = _opt_beta(raw_xy, cv_xy)
            beta_n1 = _opt_beta(raw_n1, cv_n1)
            beta_n2 = _opt_beta(raw_n2, cv_n2)
            est_xy = raw_xy - beta_xy * cv_xy
            tau_xy[step_i] = float(np.mean(est_xy))
            se_tau_xy[step_i] = float(np.std(est_xy, ddof=1) / math.sqrt(n_tr))
            n1[step_i] = float(np.mean(raw_n1 - beta_n1 * cv_n1))
            n2[step_i] = float(np.mean(raw_n2 - beta_n2 * cv_n2))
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
        L_k = _eval_L(tk)
        L_next = _eval_L(float(t[k + 1]))
        dW = rng.normal(0.0, math.sqrt(dt), size=(n_tr, 3))

        # Dimensionless Ito dumbbell SDE (relaxation time lam = 1, equilibrium <Q_i^2>_H = 1):
        # dQ = (L @ Q - 0.5 * F(Q)) dt + dW
        if model == "hookean" and not explicit_unsafe:
            Q_pred = Q + (Q @ L_k.T - 0.5 * Q) * dt + dW
            Q = (Q + 0.5 * (Q @ L_k.T + Q_pred @ L_next.T) * dt - 0.25 * Q * dt + dW) / (1.0 + 0.25 * dt)
        elif explicit_unsafe:
            F_cur = _spring_force(Q)
            Q = Q + (Q @ L_k.T - 0.5 * F_cur) * dt + dW
        elif model == "fene":
            # Ottinger (1996) semi-implicit predictor-corrector using exact radial step:
            F_cur = _spring_force(Q)
            Q_pred = Q + (Q @ L_k.T - 0.5 * F_cur) * dt + dW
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
            # Semi-implicit predictor-corrector radial step solving the exact Marko-Siggia WLC implicit equation:
            F_cur = _spring_force(Q)
            Q_pred = Q + (Q @ L_k.T - 0.5 * F_cur) * dt + dW
            r_pred = np.linalg.norm(Q_pred, axis=1, keepdims=True)
            Q_pred_safe = np.where(
                r_pred >= 0.99 * math.sqrt(b_ext),
                Q_pred * (0.99 * math.sqrt(b_ext) / np.maximum(r_pred, 1e-12)),
                Q_pred,
            )
            RHS = Q + 0.5 * (Q @ L_k.T + Q_pred_safe @ L_next.T) * dt - 0.25 * F_cur * dt + dW
            Y_norm = np.linalg.norm(RHS, axis=1)
            R_new = solve_wlc_radial(Y_norm, b_ext=b_ext, coeff_alpha=0.25 * dt)
            Q = R_new[:, None] * (RHS / np.maximum(Y_norm[:, None], 1e-15))

        # Unconditionally verify finite-extensibility bound ||Q|| < sqrt(b_ext) for bounded springs:
        if model in ("fene", "wlc"):
            overstretched += int(np.sum(np.sum(Q**2, axis=1) >= b_ext))

        if cv_active:
            # Advance synchronized Hookean ensemble with identical dW and exact discrete second-moment recurrence:
            # Q_cv_new = Q_cv @ A_mat.T + dW @ B_mat.T  =>  E[Q_cv_new Q_cv_new^T] = A_mat C_det A_mat^T + dt B_mat B_mat^T
            inv_c = 1.0 / (1.0 + 0.25 * dt)
            A_mat = inv_c * (
                (1.0 - 0.25 * dt) * I3
                + 0.5 * dt * (L_k + L_next)
                + 0.5 * (dt * dt) * (L_next @ (L_k - 0.5 * I3))
            )
            B_mat = inv_c * (I3 + 0.5 * dt * L_next)
            Q_cv = Q_cv @ A_mat.T + dW @ B_mat.T
            C_det = A_mat @ C_det @ A_mat.T + dt * (B_mat @ B_mat.T)
            C_det = 0.5 * (C_det + C_det.T)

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
        "control_variate_active": cv_active,
    }


def rpy_mobility_tensor(
    positions: np.ndarray, bead_radius_a: float, eta_s: float = 1.0, oseen_unsafe: bool = False
) -> np.ndarray:
    """Assemble the 3N x 3N Rotne-Prager-Yamakawa mobility (positive definite for distinct beads; positive semi-definite at exact overlap)."""
    pos = as_real_array(positions, "positions")
    bead_radius_a = as_real_float(bead_radius_a, "bead_radius_a")
    eta_s = as_real_float(eta_s, "eta_s")
    if pos.ndim != 2 or pos.shape[0] < 1 or pos.shape[1] != 3 or bead_radius_a <= 0.0 or eta_s <= 0.0:
        raise ValueError("Require finite non-empty (N, 3) positions, bead_radius_a > 0, and eta_s > 0.")

    n_b = pos.shape[0]
    a = bead_radius_a
    zeta_inv = 1.0 / (6.0 * math.pi * eta_s * a)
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
                    block = (1.0 / (8.0 * math.pi * eta_s * r)) * (I3 + uu)
                elif r >= 2.0 * a:
                    c1 = (3.0 * a) / (4.0 * r)
                    a2_r2 = (a * a) / (r * r)
                    block = zeta_inv * c1 * ((1.0 + (2.0 / 3.0) * a2_r2) * I3 + (1.0 - 2.0 * a2_r2) * uu)
                else:
                    # Yamakawa (1970) exact overlap branch guaranteeing positive semi-definiteness for r < 2a:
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
    n_beads = as_int_param(n_beads, "n_beads", minimum=2)
    h_star = as_real_float(h_star, "h_star")
    shear_rate = as_real_float(shear_rate, "shear_rate")
    n_steps = as_int_param(n_steps, "n_steps", minimum=1)
    dt = as_real_float(dt, "dt")
    n_chains = as_int_param(n_chains, "n_chains", minimum=1)
    seed_i = as_int_param(seed, "seed", minimum=0)
    if h_star < 0.0 or dt <= 0.0:
        raise ValueError("Invalid bead count, h_star, dt, n_steps, or n_chains.")
    if use_hi and h_star >= 1.0 / math.sqrt(2.0):
        raise ValueError("Pre-averaged Zimm hydrodynamic interaction requires h_star < 1/sqrt(2) (~0.707) for SPD mobility.")

    rng = np.random.default_rng(seed_i)
    # Dimensionless units: spring constant H = 1, k_B T = 1, friction zeta = 1 -> bead radius a = h_star * sqrt(pi):
    a_rad = h_star * math.sqrt(math.pi)
    eta_s = 1.0 / (6.0 * math.pi * a_rad) if a_rad > 0.0 else 1.0

    # Initialize equilibrium Gaussian random-walk chains:
    steps0 = rng.normal(0.0, 1.0, size=(n_chains, n_beads - 1, 3))
    chains = np.zeros((n_chains, n_beads, 3), dtype=float)
    chains[:, 1:, :] = np.cumsum(steps0, axis=1)
    chains -= np.mean(chains, axis=1, keepdims=True)

    # Normal-mode relaxation times tau_p = 1 / (2 a_p), in units of zeta / H.
    p_modes = np.arange(1, n_beads, dtype=float)
    eig_rouse = 4.0 * (np.sin(p_modes * math.pi / (2.0 * n_beads)) ** 2)
    tau_rouse = 1.0 / (2.0 * eig_rouse)
    if use_hi and h_star > 0.0:
        idx = np.arange(n_beads)
        sep = np.abs(idx[:, None] - idx[None, :]).astype(float)
        H_zimm = np.where(sep > 0.0, math.sqrt(2.0) * h_star / np.sqrt(np.where(sep > 0.0, sep, 1.0)), 1.0)
        if float(np.min(np.linalg.eigvalsh(H_zimm))) <= 0.0:
            raise ValueError("Pre-averaged Zimm matrix H_zimm is not positive definite for this h_star and n_beads.")
        A_rouse = 2.0 * np.eye(n_beads) - np.eye(n_beads, k=1) - np.eye(n_beads, k=-1)
        A_rouse[0, 0] = A_rouse[-1, -1] = 1.0
        eigs_all = np.linalg.eigvals(H_zimm @ A_rouse).real
        zero_idx = int(np.argmin(np.abs(eigs_all)))
        eig_zimm = np.sort(np.delete(eigs_all, zero_idx))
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

            v_flow = np.zeros_like(R)
            v_flow[:, 0] = shear_rate * R[:, 1]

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
            R_centered = R_new - np.mean(R_new, axis=0, keepdims=True)
            chains[c_i] = R_centered

            if step >= n_steps - n_stat:
                # Kramers chain virial contribution sum_{links} Q_x * F_y evaluated on updated configuration:
                diff_new = R_centered[1:] - R_centered[:-1]
                stress_xy_acc += float(np.sum(diff_new[:, 0] * diff_new[:, 1]))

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
