"""Passive microrheology with the generalized Stokes-Einstein relation, and a tensor-basis stress model with non-negative weights."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float


def simulate_gle_thermal_probe(
    modes_G_tau: list[tuple[float, float]],
    t_grid: np.ndarray,
    probe_radius_a: float = 0.5e-6,
    kT: float = 4.11e-21,
    eta_s: float = 2.0e-3,
    n_probes: int = 1200,
    seed: int = 42,
) -> dict:
    """A probe particle in a medium with several Maxwell modes: generalized Langevin equation with one auxiliary variable for each mode."""
    t = as_real_array(t_grid, "t_grid").ravel()
    probe_radius_a = as_real_float(probe_radius_a, "probe_radius_a")
    kT = as_real_float(kT, "kT")
    eta_s = as_real_float(eta_s, "eta_s")
    n_probes = as_int_param(n_probes, "n_probes", minimum=10)
    seed_i = as_int_param(seed, "seed", minimum=0)
    if t.size < 4 or np.any(np.diff(t) <= 0.0) or probe_radius_a <= 0.0 or kT <= 0.0 or eta_s <= 0.0:
        raise ValueError("Invalid parameters for simulate_gle_thermal_probe.")
    clean_modes: list[tuple[float, float]] = []
    for g_raw, tau_raw in modes_G_tau:
        g = as_real_float(g_raw, "G_m")
        tau = as_real_float(tau_raw, "tau_m")
        if g <= 0.0 or tau <= 0.0:
            raise ValueError("Each Maxwell mode (G_m, tau_m) must have finite G_m > 0 and tau_m > 0.")
        clean_modes.append((g, tau))

    # Overdamped Stokes bead coupled to M Maxwell springs k_m = 6*pi*a*G_m with dashpot friction zeta_m = k_m * tau_m:
    # Exact force balance: zeta_s dx/dt = -sum_m k_m (x - y_m) + sqrt(2*zeta_s*kT)*xi_0
    #                      zeta_m dy_m/dt = k_m (x - y_m) + sqrt(2*zeta_m*kT)*xi_m
    zeta_s = 6.0 * math.pi * probe_radius_a * eta_s
    k_m = np.array([6.0 * math.pi * probe_radius_a * g for g, _ in clean_modes], dtype=float)
    tau_m = np.array([tau for _, tau in clean_modes], dtype=float)
    zeta_m = k_m * tau_m
    n_m = k_m.size

    # Exact linear system matrix A for state z = [x, y_1, ..., y_M]^T: dz = -A z dt + B dW:
    dim_sys = 1 + n_m
    A = np.zeros((dim_sys, dim_sys), dtype=float)
    A[0, 0] = float(np.sum(k_m)) / zeta_s
    for m in range(n_m):
        A[0, 1 + m] = -k_m[m] / zeta_s
        A[1 + m, 0] = -1.0 / tau_m[m]
        A[1 + m, 1 + m] = 1.0 / tau_m[m]

    # Symmetrize via energy metric K_diag = diag(zeta_s, zeta_1, ..., zeta_M): M_sym = K^{1/2} A K^{-1/2}.
    # Analytically M_sym is symmetric positive semi-definite with a UNIQUE zero eigenvalue (m_i == 0, rigid translation);
    # all modes m_i >= 1 are strictly decaying regardless of how large tau_m is.
    z_all = np.concatenate([[zeta_s], zeta_m])
    sq_z = np.sqrt(z_all)
    M_sym = (sq_z[:, None] * A) / sq_z[None, :]
    evals, V = np.linalg.eigh(0.5 * (M_sym + M_sym.T))
    evals = np.maximum(evals, 0.0)
    evals[0] = 0.0

    # Project unit x-extraction vector onto eigenmodes (mode 0 is the exact zero mode -> slope 2*kT / sum(zeta)):
    v0 = V[0, :] / sq_z[0]
    t_rel = t - t[0]
    msd_exact = (2.0 * kT / float(np.sum(z_all))) * t_rel
    for m_i in range(1, dim_sys):
        ev = float(evals[m_i])
        w2 = float(v0[m_i] ** 2) * (2.0 * kT)
        if ev > 0.0:
            # Use -expm1(-ev * t) / ev so slow modes (ev * t << 1) suffer zero cancellation:
            msd_exact += w2 * (-np.expm1(-ev * t_rel)) / ev
        else:
            msd_exact += w2 * t_rel

    # Stochastic ensemble simulation from thermal equilibrium (x(0) = 0, x(0) - y_m(0) ~ N(0, kT / k_m)):
    rng = np.random.default_rng(seed_i)
    x = np.zeros(n_probes, dtype=float)
    y = (
        rng.normal(0.0, 1.0, size=(n_probes, n_m)) * np.sqrt(kT / np.maximum(k_m, 1e-300))[None, :]
        if n_m > 0
        else np.zeros((n_probes, 0))
    )

    msd_sim = np.zeros_like(t)
    for step in range(t.size - 1):
        dt = float(t[step + 1] - t[step])
        # Exact modal OU propagator exp(-M_sym * dt) guarantees unconditional stability for all mode timescales:
        state = np.column_stack([x, y]) * sq_z[None, :]  # scaled coordinates q = K^{1/2} z
        q_modes = state @ V
        exp_d = np.exp(-evals * dt)
        var_d = np.empty(dim_sys, dtype=float)
        var_d[0] = 2.0 * kT * dt
        for m_i in range(1, dim_sys):
            ev = float(evals[m_i])
            z2 = 2.0 * ev * dt
            if z2 > 1e-12:
                var_d[m_i] = kT * (-math.expm1(-z2)) / ev
            else:
                var_d[m_i] = 2.0 * kT * dt * (1.0 - ev * dt)
        q_next = q_modes * exp_d[None, :] + rng.normal(0.0, 1.0, size=q_modes.shape) * np.sqrt(np.maximum(var_d, 0.0))[None, :]
        z_next = (q_next @ V.T) / sq_z[None, :]
        x = z_next[:, 0]
        y = z_next[:, 1:]
        msd_sim[step + 1] = float(np.mean(x**2))

    return {
        "t": t_rel,
        "msd_simulated": msd_sim,
        "msd_exact": msd_exact,
    }


def mason_gser_moduli(
    t_lag: np.ndarray,
    msd: np.ndarray,
    probe_radius_a: float = 0.5e-6,
    kT: float = 4.11e-21,
    dim: int = 1,
) -> dict:
    """G'(omega) and G''(omega) from a mean-square displacement with the local power-law relation of Mason (2000)."""
    t = as_real_array(t_lag, "t_lag").ravel()
    m = as_real_array(msd, "msd").ravel()
    probe_radius_a = as_real_float(probe_radius_a, "probe_radius_a")
    kT = as_real_float(kT, "kT")
    dim = as_int_param(dim, "dim", minimum=1)
    if t.size != m.size:
        raise ValueError("t_lag and msd must have the same number of points.")
    if np.any(t < 0.0) or np.any(m < 0.0):
        raise ValueError("t_lag and msd must be non-negative (no negative lag times or MSD values).")
    # Allow an optional (t=0, msd=0) origin entry from time-series outputs while requiring strictly positive lags elsewhere:
    mask = (t > 0.0) & (m > 0.0)
    t_p = t[mask]
    m_p = m[mask]
    if t_p.size < 5 or np.any(np.diff(t_p) <= 0.0) or probe_radius_a <= 0.0 or kT <= 0.0 or dim not in (1, 2, 3):
        raise ValueError(
            "Require >= 5 strictly increasing positive lag times/MSD points, probe_radius_a > 0, kT > 0, and dim in {1,2,3}."
        )

    log_t = np.log(t_p)
    log_m = np.log(m_p)
    # Central finite-difference logarithmic slope alpha(omega = 1/t) = d(ln MSD)/d(ln t) in [0, 1]:
    alpha = np.clip(np.gradient(log_m, log_t), 1e-4, 0.9999)
    omega = 1.0 / t_p
    gamma_val = np.array([math.gamma(1.0 + float(al)) for al in alpha])
    # In d dimensions, <Delta r^2(t)> = (d * kT) / (3 * pi * a * |G*(omega)| * Gamma(1 + alpha)):
    g_abs = (float(dim) * kT) / (3.0 * math.pi * probe_radius_a * m_p * gamma_val)
    cos_a = np.cos(0.5 * math.pi * alpha)
    sin_a = np.sin(0.5 * math.pi * alpha)
    g_prime = g_abs * cos_a
    g_double_prime = g_abs * sin_a

    # Scale-invariant phase consistency check |G'' cos(pi*alpha/2) - G' sin(pi*alpha/2)| / |G*| (no G' floor distortion):
    kk_err = float(np.max(np.abs(g_double_prime * cos_a - g_prime * sin_a) / np.maximum(g_abs, 1e-300)))
    order = np.argsort(omega)
    return {
        "omega": omega[order],
        "G_prime": g_prime[order],
        "G_double_prime": g_double_prime[order],
        "alpha_log_slope": alpha[order],
        "kramers_kronig_tan_err": kk_err,
    }


def _basis_potentials_and_stresses(C_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scalar invariants phi_k of C and the stress basis T_k = 2 * C * d(phi_k)/dC."""
    # C_batch has shape (N, d, d) with C SPD:
    n_s, d, _ = C_batch.shape
    I_d = np.eye(d, dtype=float)[None, :, :]
    tr_C = np.trace(C_batch, axis1=1, axis2=2)  # I1
    C2 = C_batch @ C_batch
    # Basis 1 (Neo-Hookean): C - I,              from convex phi_1 = (1/2)(tr C - ln det C - d)
    # Basis 2 (Quadratic stretch): (tr C - d) C, from convex phi_2 = (1/4)(tr C - d)^2
    # Basis 3 (Mooney/Giesekus): C^2 - C,        from convex phi_3 = (1/4) tr((C - I)^2)
    # Basis 4 (Quartic stretch): (tr C - d)^3 C, from convex phi_4 = (1/8)(tr C - d)^4 (dissipation (tr C - d)^4 >= 0 for all SPD C)
    s1 = (tr_C - float(d))[:, None, None]
    T1 = C_batch - I_d
    T2 = s1 * C_batch
    T3 = C2 - C_batch
    T4 = (s1**3) * C_batch
    # Stack basis tensors: shape (N, 4, d, d)
    T_stack = np.stack([T1, T2, T3, T4], axis=1)
    return s1.ravel(), T_stack


def fit_thermodynamic_tensor_rheoml(C_samples: np.ndarray, tau_p_samples: np.ndarray) -> dict:
    """Fit a frame-indifferent stress model tau_p(C) = 2 C d(psi)/dC with non-negative weights w_k."""
    C_b = as_real_array(C_samples, "C_samples")
    Y_b = as_real_array(tau_p_samples, "tau_p_samples")
    if (
        C_b.ndim != 3
        or C_b.shape[0] < 1
        or C_b.shape != Y_b.shape
        or C_b.shape[1] < 2
        or C_b.shape[1] != C_b.shape[2]
    ):
        raise ValueError("Require finite non-empty matching (N, d, d) conformation C_samples and stress tau_p_samples (d >= 2).")
    sym_err = float(np.max(np.abs(C_b - np.swapaxes(C_b, 1, 2))))
    c_scale = max(1.0, float(np.max(np.abs(C_b))))
    C_sym = 0.5 * (C_b + np.swapaxes(C_b, 1, 2))
    if sym_err > 1e-8 * c_scale or float(np.min(np.linalg.eigvalsh(C_sym))) <= 0.0:
        raise ValueError("All conformation samples in C_samples must be symmetric positive definite.")
    C_b = C_sym

    _, T_stack = _basis_potentials_and_stresses(C_b)  # (N, K, d, d)
    n_s, n_k, d, _ = T_stack.shape
    X_mat = np.transpose(T_stack, (0, 2, 3, 1)).reshape(n_s * d * d, n_k)
    y_vec = Y_b.reshape(n_s * d * d)

    # Exact active-set Lawson-Hanson non-negative least squares over the 2^4 = 16 support masks (w >= 0):
    best_w = np.zeros(n_k, dtype=float)
    best_res = float(np.sum(y_vec**2))
    for mask_bits in range(1, 1 << n_k):
        cols = [j for j in range(n_k) if (mask_bits >> j) & 1]
        w_sub, *_ = np.linalg.lstsq(X_mat[:, cols], y_vec, rcond=None)
        if np.all(w_sub >= -1e-13):
            w_cand = np.zeros(n_k, dtype=float)
            w_cand[cols] = np.maximum(0.0, w_sub)
            res_c = float(np.sum((y_vec - X_mat @ w_cand) ** 2))
            if res_c < best_res:
                best_res = res_c
                best_w = w_cand
    w = best_w

    pred_flat = X_mat @ w
    pred_tau = pred_flat.reshape(n_s, d, d)
    ss_res = float(np.sum((y_vec - pred_flat) ** 2))
    ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2)) + 1e-30
    r2 = 1.0 - ss_res / ss_tot

    def _predict_fn(C_query: np.ndarray) -> np.ndarray:
        cq = as_real_array(C_query, "C_query")
        single = cq.ndim == 2
        if single:
            cq = cq[None, :, :]
        _, ts = _basis_potentials_and_stresses(cq)
        out = np.tensordot(ts, w, axes=([1], [0]))
        return out[0] if single else out

    # Verify SO(d) rotational equivariance on an anisotropic sample (or anisotropic fallback) and positive dissipation:
    th = 0.645  # ~37 degrees
    Q_rot = np.eye(d, dtype=float)
    Q_rot[:2, :2] = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    aniso_scores = [float(np.linalg.norm(C_b[i] - (np.trace(C_b[i]) / d) * np.eye(d))) for i in range(n_s)]
    best_idx = int(np.argmax(aniso_scores))
    C0 = C_b[best_idx] if aniso_scores[best_idx] > 1e-8 else np.diag([2.5] + [0.8] * (d - 1))
    pred_c0 = _predict_fn(C0)
    stress_scale = max(1.0, float(np.linalg.norm(pred_c0, ord="fro")), float(np.max(np.abs(Y_b))))
    eq_err = float(np.linalg.norm(_predict_fn(Q_rot @ C0 @ Q_rot.T) - Q_rot @ pred_c0 @ Q_rot.T, ord="fro"))

    # Under linear Oldroyd-B relaxation dC/dt_rel = -(C - I)/lam, the free-energy dissipation rate
    # -tr((dpsi/dC) * dC/dt_rel) = (1/(2*lam)) tr(tau_p * (I - C^-1)) >= 0 for all w_k >= 0 and SPD C:
    diss_vals = []
    for idx in range(n_s):
        c_inv = np.linalg.inv(C_b[idx])
        diss_vals.append(float(np.sum(pred_tau[idx] * (np.eye(d) - c_inv))))
    min_diss = float(np.min(diss_vals))

    return {
        "weights": w,
        "predict_fn": _predict_fn,
        "predicted_tau": pred_tau,
        "r2_score": r2,
        "rotation_equivariance_err": eq_err,
        "min_dissipation_rate": min_diss,
        "is_thermodynamically_admissible": (eq_err <= 1e-11 * stress_scale) and (min_diss >= -1e-11 * stress_scale),
    }


def fit_naive_component_mlp(
    C_samples: np.ndarray, tau_p_samples: np.ndarray, hidden_dim: int = 16, seed: int = 42
) -> Callable[[np.ndarray], np.ndarray]:
    """Fit a random-feature network that maps components C_ij to components tau_ij; it is not frame indifferent and is included for comparison."""
    C_b = as_real_array(C_samples, "C_samples")
    Y_b = as_real_array(tau_p_samples, "tau_p_samples")
    hidden_dim = as_int_param(hidden_dim, "hidden_dim", minimum=1)
    seed_i = as_int_param(seed, "seed", minimum=0)
    if (
        C_b.ndim != 3
        or C_b.shape[0] < 1
        or C_b.shape != Y_b.shape
        or C_b.shape[1] < 2
        or C_b.shape[1] != C_b.shape[2]
    ):
        raise ValueError("Require finite non-empty matching (N, d, d) arrays (d >= 2) and hidden_dim >= 1.")
    n_s, d, _ = C_b.shape
    X_in = C_b.reshape(n_s, d * d)
    Y_out = Y_b.reshape(n_s, d * d)

    rng = np.random.default_rng(seed_i)
    W1 = rng.normal(0.0, 0.6, size=(d * d, hidden_dim))
    b1 = rng.normal(0.0, 0.3, size=(1, hidden_dim))
    H = np.hstack([X_in, np.tanh(X_in @ W1 + b1)])
    # Ridge regression readout:
    reg = 1e-6 * np.eye(H.shape[1])
    W2 = np.linalg.solve(H.T @ H + reg, H.T @ Y_out)

    def _naive_predict(C_query: np.ndarray) -> np.ndarray:
        cq = as_real_array(C_query, "C_query")
        single = cq.ndim == 2
        if single:
            cq = cq[None, :, :]
        xin = cq.reshape(cq.shape[0], d * d)
        hq = np.hstack([xin, np.tanh(xin @ W1 + b1)])
        yq = (hq @ W2).reshape(cq.shape[0], d, d)
        yq = 0.5 * (yq + np.swapaxes(yq, 1, 2))
        return yq[0] if single else yq

    return _naive_predict
