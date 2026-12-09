"""Frame indifference, convected derivatives, finite strain, the conformation tensor and the log-conformation formulation."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def convected_derivatives(
    A: np.ndarray,
    L_grad_u: np.ndarray,
    dA_dt: np.ndarray | None = None,
    xi_slip: float = 0.0,
) -> dict:
    """Corotational, upper-convected, lower-convected and Gordon-Schowalter derivatives of a tensor (L_ij = du_i/dx_j)."""
    A_mat = np.asarray(A, dtype=float)
    L_mat = np.asarray(L_grad_u, dtype=float)
    if (
        A_mat.ndim != 2
        or A_mat.shape[0] < 2
        or A_mat.shape[0] != A_mat.shape[1]
        or L_mat.shape != A_mat.shape
        or not (np.all(np.isfinite(A_mat)) and np.all(np.isfinite(L_mat)) and math.isfinite(xi_slip))
    ):
        raise ValueError("Require finite square matching 2-D tensors A and L_grad_u (dim >= 2).")
    if not (0.0 <= xi_slip <= 2.0):
        raise ValueError("Gordon-Schowalter slip parameter xi_slip must lie in [0, 2].")

    rate_dt = np.zeros_like(A_mat) if dA_dt is None else np.asarray(dA_dt, dtype=float)
    if rate_dt.shape != A_mat.shape or not np.all(np.isfinite(rate_dt)):
        raise ValueError("dA_dt must be finite and match the shape of A.")
    D = 0.5 * (L_mat + L_mat.T)
    W = 0.5 * (L_mat - L_mat.T)
    corot = rate_dt - (W @ A_mat - A_mat @ W)
    upper = rate_dt - L_mat @ A_mat - A_mat @ L_mat.T
    lower = rate_dt + L_mat.T @ A_mat + A_mat @ L_mat
    L_eff = L_mat - float(xi_slip) * D
    gs = rate_dt - L_eff @ A_mat - A_mat @ L_eff.T
    return {
        "D": D,
        "W": W,
        "corotational": corot,
        "upper_convected": upper,
        "lower_convected": lower,
        "gordon_schowalter": gs,
    }


def audit_frame_indifference(
    rate_operator_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    A: np.ndarray,
    L_grad_u: np.ndarray,
    dA_dt: np.ndarray,
    theta_rad: float = 0.65,
    omega_spin: float = 2.3,
) -> dict:
    """Test whether a time derivative D_t(A, L, dA_dt) transforms as Q D_t Q^T under the change of frame x* = Q(t)x."""
    A_m = np.asarray(A, dtype=float)
    L_m = np.asarray(L_grad_u, dtype=float)
    dA_m = np.asarray(dA_dt, dtype=float)
    if (
        A_m.ndim != 2
        or A_m.shape[0] < 2
        or A_m.shape[0] != A_m.shape[1]
        or L_m.shape != A_m.shape
        or dA_m.shape != A_m.shape
        or not (
            np.all(np.isfinite(A_m))
            and np.all(np.isfinite(L_m))
            and np.all(np.isfinite(dA_m))
            and math.isfinite(theta_rad)
            and math.isfinite(omega_spin)
        )
    ):
        raise ValueError("Require finite matching square tensors A, L_grad_u, dA_dt (dim >= 2) and finite angles/rates.")
    d = A_m.shape[0]
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    Q = np.eye(d, dtype=float)
    Q[:2, :2] = np.array([[c, -s], [s, c]])
    Omega_f = np.zeros((d, d), dtype=float)
    Omega_f[:2, :2] = np.array([[0.0, -omega_spin], [omega_spin, 0.0]])  # dQ/dt = Omega_f @ Q

    # Under x* = Q(t) x: A* = Q A Q^T, L* = Q L Q^T + Omega_f, dA*/dt = Q (dA/dt) Q^T + Omega_f A* - A* Omega_f
    A_star = Q @ A_m @ Q.T
    L_star = Q @ L_m @ Q.T + Omega_f
    dA_star = Q @ dA_m @ Q.T + Omega_f @ A_star - A_star @ Omega_f

    op_unrot = rate_operator_fn(A_m, L_m, dA_m)
    op_star = rate_operator_fn(A_star, L_star, dA_star)
    expected_star = Q @ op_unrot @ Q.T
    err = float(np.linalg.norm(op_star - expected_star, ord="fro"))
    ref_scale = max(
        1.0,
        float(np.linalg.norm(expected_star, ord="fro")),
        float(np.linalg.norm(A_m, ord="fro")) * (1.0 + abs(omega_spin) + float(np.linalg.norm(L_m, ord="fro")))
        + float(np.linalg.norm(dA_m, ord="fro")),
    )
    return {
        "objective_passed": err <= 1e-10 * ref_scale,
        "discrepancy_frobenius": err,
        "op_star": op_star,
        "expected_star": expected_star,
    }


def finger_cauchy_green_tensors(F_def: np.ndarray) -> dict:
    """Finger tensor B = F F^T, right Cauchy-Green tensor F^T F, the inverse B^-1, and the principal invariants."""
    F = np.asarray(F_def, dtype=float)
    if F.ndim != 2 or F.shape[0] < 2 or F.shape[0] != F.shape[1] or not np.all(np.isfinite(F)):
        raise ValueError("Deformation gradient F_def must be a finite square 2-D matrix (dim >= 2).")
    det_f = float(np.linalg.det(F))
    if not math.isfinite(det_f) or det_f <= 0.0:
        raise ValueError("Physical deformation gradient requires det(F) > 0.")
    B = F @ F.T
    C_cg = F.T @ F
    B_inv = np.linalg.inv(B)
    i1 = float(np.trace(B))
    i2 = 0.5 * (i1**2 - float(np.trace(B @ B)))
    return {
        "F": F,
        "B_finger": B,
        "C_right": C_cg,
        "B_inv": B_inv,
        "I1": i1,
        "I2": i2,
        "det_F": det_f,
        "incompressible": abs(det_f - 1.0) < 1e-10,
    }


def check_spd_conformation(C: np.ndarray, G0: float = 1.0, tol: float = 1e-12) -> dict:
    """Test the symmetry and positive definiteness of C and return its dimensionless Hookean free energy."""
    C_m = np.asarray(C, dtype=float)
    if (
        C_m.ndim != 2
        or C_m.shape[0] < 2
        or C_m.shape[0] != C_m.shape[1]
        or not (np.all(np.isfinite(C_m)) and math.isfinite(G0) and math.isfinite(tol))
        or G0 < 0.0
        or tol < 0.0
    ):
        raise ValueError("Conformation tensor C must be a finite square 2-D matrix with G0 >= 0 and tol >= 0.")
    sym_err = float(np.max(np.abs(C_m - C_m.T)))
    scale_c = max(1.0, float(np.max(np.abs(C_m))))
    C_sym = 0.5 * (C_m + C_m.T)
    evals = np.linalg.eigvalsh(C_sym)
    min_ev = float(np.min(evals))
    det_c = float(np.prod(evals))
    tr_c = float(np.sum(evals))
    is_spd = (sym_err <= 1e-9 * scale_c) and (min_ev > tol)
    d = C_m.shape[0]
    psi = 0.5 * float(G0) * (tr_c - float(np.sum(np.log(np.maximum(evals, 1e-300)))) - d) if is_spd else math.nan
    return {
        "is_spd": is_spd,
        "min_eigenvalue": min_ev,
        "eigenvalues": evals,
        "det_C": det_c,
        "trace_C": tr_c,
        "free_energy_hookean": psi,
    }


def log_conformation_decompose(C: np.ndarray, L_grad_u: np.ndarray) -> dict:
    """The decomposition L = Omega + B + N C^-1 of Fattal and Kupferman (2004), in two or three dimensions."""
    C_sym = 0.5 * (np.asarray(C, dtype=float) + np.asarray(C, dtype=float).T)
    L = np.asarray(L_grad_u, dtype=float)
    if C_sym.shape != L.shape or C_sym.ndim != 2 or C_sym.shape[0] not in (2, 3):
        raise ValueError("Require matching 2x2 or 3x3 conformation C and velocity gradient L.")
    evals, R = np.linalg.eigh(C_sym)
    if np.any(evals <= 0.0):
        raise ValueError(
            "log_conformation_decompose requires strictly SPD conformation tensor C (all eigenvalues > 0)."
        )

    log_lam = np.log(evals)
    Psi = (R * log_lam[None, :]) @ R.T
    Psi = 0.5 * (Psi + Psi.T)

    M_tilde = R.T @ L @ R
    d = C_sym.shape[0]
    B_tilde = np.diag(np.diag(M_tilde))
    Omega_tilde = np.zeros((d, d), dtype=float)

    # Advectless logarithmic kinematics: dPsi/dt_kin = [Omega, Psi] + 2 B.
    # Notice [Omega_tilde, diag(log_lam)]_ij = Omega_tilde_ij * (log_lam_j - log_lam_i).
    # For lam_i -> lam_j, (log_lam_j - log_lam_i)/(lam_j - lam_i) -> 1/lam_i, so the commutator
    # smoothly approaches (M_tilde_ij + M_tilde_ji) = 2 D_tilde_ij with zero division-by-zero singularity
    comm_tilde = np.zeros((d, d), dtype=float)
    for i in range(d):
        for j in range(i + 1, d):
            li, lj = float(evals[i]), float(evals[j])
            m_ij, m_ji = float(M_tilde[i, j]), float(M_tilde[j, i])
            rel_gap = abs(lj - li) / (0.5 * (li + lj))
            if rel_gap > 1e-7:
                om_ij = (lj * m_ij + li * m_ji) / (lj - li)
                Omega_tilde[i, j] = om_ij
                Omega_tilde[j, i] = -om_ij
                c_ij = om_ij * (log_lam[j] - log_lam[i])
                comm_tilde[i, j] = c_ij
                comm_tilde[j, i] = c_ij
            else:
                # Exact analytical isotropic limit:
                om_ij = 0.5 * (m_ij - m_ji)
                Omega_tilde[i, j] = om_ij
                Omega_tilde[j, i] = -om_ij
                c_ij = m_ij + m_ji
                comm_tilde[i, j] = c_ij
                comm_tilde[j, i] = c_ij

    B_stretch = R @ B_tilde @ R.T
    Omega = R @ Omega_tilde @ R.T
    dPsi_kin = R @ (comm_tilde + 2.0 * B_tilde) @ R.T
    dPsi_kin = 0.5 * (dPsi_kin + dPsi_kin.T)
    return {
        "Psi": Psi,
        "Omega": Omega,
        "B_stretch": 0.5 * (B_stretch + B_stretch.T),
        "dPsi_dt_kinematic": dPsi_kin,
        "eigenvalues": evals,
        "eigenvectors": R,
    }


def exp_conformation(Psi: np.ndarray) -> np.ndarray:
    """Matrix exponential C = exp(Psi) of a symmetric matrix; C is positive definite for every finite Psi."""
    Psi_sym = 0.5 * (np.asarray(Psi, dtype=float) + np.asarray(Psi, dtype=float).T)
    evals, R = np.linalg.eigh(Psi_sym)
    C = (R * np.exp(np.clip(evals, -80.0, 80.0))[None, :]) @ R.T
    return 0.5 * (C + C.T)


def integrate_homogeneous_constitutive(
    L_fn: Callable[[float], np.ndarray],
    t_grid: np.ndarray,
    lam: float,
    eta_p: float,
    eta_s: float = 0.0,
    model: str = "oldroyd_b",
    formulation: str = "log_psi",
    alpha_giesekus: float = 0.0,
    b_fenep: float = 50.0,
) -> dict:
    """Integrate the Oldroyd-B, Giesekus or FENE-P model in homogeneous flow with the method 'log_psi' or 'direct_euler'."""
    t = np.asarray(t_grid, dtype=float).ravel()
    if (
        t.size < 2
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0.0)
        or not all(math.isfinite(v) for v in (lam, eta_p, eta_s, alpha_giesekus, b_fenep))
        or lam <= 0.0
        or eta_p <= 0.0
        or eta_s < 0.0
    ):
        raise ValueError("Require finite strictly increasing t_grid (len >= 2), lam > 0, eta_p > 0, and eta_s >= 0.")
    if model not in ("oldroyd_b", "giesekus", "fenep"):
        raise ValueError("model must be 'oldroyd_b', 'giesekus', or 'fenep'.")
    if formulation not in ("log_psi", "direct_euler"):
        raise ValueError("formulation must be 'log_psi' or 'direct_euler'.")

    L0 = np.asarray(L_fn(float(t[0])), dtype=float)
    d = L0.shape[0]
    if model == "giesekus" and not (0.0 <= alpha_giesekus <= 1.0):
        raise ValueError("Giesekus mobility parameter alpha_giesekus must lie in [0, 1].")
    if model == "fenep" and b_fenep <= float(d):
        raise ValueError(f"FENE-P extensibility parameter b_fenep must exceed dimension d = {d}.")
    G0 = float(eta_p / lam)

    C_hist = np.zeros((t.size, d, d), dtype=float)
    tau_p_hist = np.zeros((t.size, d, d), dtype=float)
    tau_tot_hist = np.zeros((t.size, d, d), dtype=float)

    def _f_peterlin(C_cur: np.ndarray) -> float:
        # Bird et al. convention: C_eq = I, f(I) = 1, tr(C) < b_fenep:
        return (float(b_fenep) - float(d)) / max(1e-12, float(b_fenep) - float(np.trace(C_cur)))

    def _stress_from_C(C_cur: np.ndarray) -> np.ndarray:
        if model == "fenep":
            f_p = _f_peterlin(C_cur)
            return G0 * (f_p * C_cur - np.eye(d))
        return G0 * (C_cur - np.eye(d))

    def _relax_C(C_cur: np.ndarray) -> np.ndarray:
        I_d = np.eye(d)
        if model == "oldroyd_b":
            return -(C_cur - I_d) / lam
        if model == "giesekus":
            cm1 = C_cur - I_d
            return -(cm1 + float(alpha_giesekus) * (cm1 @ cm1)) / lam
        f_p = _f_peterlin(C_cur)
        return -(f_p * C_cur - I_d) / lam

    def _rhs_psi(Psi_cur: np.ndarray, t_val: float) -> tuple[np.ndarray, float]:
        C_cur = exp_conformation(Psi_cur)
        L_cur = np.asarray(L_fn(t_val), dtype=float)
        dec = log_conformation_decompose(C_cur, L_cur)
        # Relaxation term in Psi-space: R (Lambda^-1 * R^T * relax(C) * R) R^T (since relax(C) commutes with C):
        ev = dec["eigenvalues"]
        R = dec["eigenvectors"]
        rel_C = _relax_C(C_cur)
        rel_eig = R.T @ rel_C @ R
        # Exact Frechet log derivative for commuting functions of C is C^-1 @ relax(C):
        rel_psi = R @ ((1.0 / ev)[:, None] * rel_eig) @ R.T
        out = dec["dPsi_dt_kinematic"] + 0.5 * (rel_psi + rel_psi.T)
        if model == "fenep":
            tr_c = float(np.trace(C_cur))
            fp = _f_peterlin(C_cur)
            jac_stiff = (fp * fp * tr_c) / (lam * (float(b_fenep) - float(d)))
        else:
            jac_stiff = 0.0
        return 0.5 * (out + out.T), jac_stiff

    C_cur = np.eye(d, dtype=float)
    Psi_cur = np.zeros((d, d), dtype=float)
    C_hist[0] = C_cur
    tau_p_hist[0] = _stress_from_C(C_cur)
    tau_tot_hist[0] = tau_p_hist[0] + float(eta_s) * (L0 + L0.T)
    blew_up = False
    min_det = 1.0

    for k in range(t.size - 1):
        dt = float(t[k + 1] - t[k])
        tk = float(t[k])
        if formulation == "log_psi":
            if model == "fenep":
                t_cur = tk
                t_target = float(t[k + 1])
                dt_sub = dt
                while t_cur < t_target - 1e-14:
                    h = min(dt_sub, t_target - t_cur)
                    k1, js1 = _rhs_psi(Psi_cur, t_cur)
                    if js1 * h > 0.6 and h > 1e-12:
                        dt_sub = max(1e-12, 0.45 / js1)
                        continue
                    Psi_mid = Psi_cur + 0.5 * h * k1
                    if float(np.trace(exp_conformation(Psi_mid))) >= float(b_fenep) - 1e-9 and h > 1e-12:
                        dt_sub = max(1e-12, 0.5 * h)
                        continue
                    k2, js2 = _rhs_psi(Psi_mid, t_cur + 0.5 * h)
                    Psi_next = Psi_cur + h * k2
                    if (float(np.trace(exp_conformation(Psi_next))) >= float(b_fenep) - 1e-9 or js2 * h > 0.8) and h > 1e-12:
                        dt_sub = max(1e-12, 0.5 * h)
                        continue
                    C_cand = exp_conformation(Psi_next)
                    if float(np.trace(C_cand)) >= float(b_fenep):
                        # Implicit trace safeguard at extreme stiffness keeps tr(C) < b strictly:
                        C_cand = C_cand * ((float(b_fenep) - 1e-7) / float(np.trace(C_cand)))
                        ev_c, R_c = np.linalg.eigh(C_cand)
                        Psi_next = (R_c * np.log(np.maximum(ev_c, 1e-30))[None, :]) @ R_c.T
                    Psi_cur = 0.5 * (Psi_next + Psi_next.T)
                    t_cur += h
                    if js2 * h < 0.2:
                        dt_sub = min(dt, 1.5 * h)
                C_cur = exp_conformation(Psi_cur)
            else:
                k1, _ = _rhs_psi(Psi_cur, tk)
                k2, _ = _rhs_psi(Psi_cur + 0.5 * dt * k1, tk + 0.5 * dt)
                Psi_cur = Psi_cur + dt * k2
                C_cur = exp_conformation(Psi_cur)
        else:
            L_cur = np.asarray(L_fn(tk), dtype=float)
            dC = L_cur @ C_cur + C_cur @ L_cur.T + _relax_C(C_cur)
            C_cur = 0.5 * (C_cur + dt * dC + (C_cur + dt * dC).T)
            det_k = float(np.linalg.det(C_cur)) if np.all(np.isfinite(C_cur)) else -math.inf
            min_det = min(min_det, det_k)
            if not np.all(np.isfinite(C_cur)) or det_k <= 0.0 or np.max(np.abs(C_cur)) > 1e12:
                blew_up = True
                C_hist[k + 1 :] = C_cur
                tau_p_hist[k + 1 :] = np.nan
                tau_tot_hist[k + 1 :] = np.nan
                break

        det_k = float(np.linalg.det(C_cur))
        min_det = min(min_det, det_k)
        C_hist[k + 1] = C_cur
        tau_p_hist[k + 1] = _stress_from_C(C_cur)
        L_next = np.asarray(L_fn(float(t[k + 1])), dtype=float)
        tau_tot_hist[k + 1] = tau_p_hist[k + 1] + float(eta_s) * (L_next + L_next.T)

    return {
        "t": t,
        "C_hist": C_hist,
        "tau_p_hist": tau_p_hist,
        "tau_total_hist": tau_tot_hist,
        "min_det_C": min_det,
        "blew_up": blew_up,
    }
