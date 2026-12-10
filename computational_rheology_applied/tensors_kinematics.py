"""Frame indifference, convected derivatives, finite strain, the conformation tensor and the log-conformation formulation."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ._validation import as_real_array, as_real_float


def convected_derivatives(
    A: np.ndarray,
    L_grad_u: np.ndarray,
    dA_dt: np.ndarray | None = None,
    xi_slip: float = 0.0,
) -> dict:
    """Corotational, upper-convected, lower-convected and Gordon-Schowalter derivatives of a tensor (L_ij = du_i/dx_j)."""
    A_mat = as_real_array(A, "A")
    L_mat = as_real_array(L_grad_u, "L_grad_u")
    xi_slip = as_real_float(xi_slip, "xi_slip")
    if A_mat.ndim != 2 or A_mat.shape[0] < 2 or A_mat.shape[0] != A_mat.shape[1] or L_mat.shape != A_mat.shape:
        raise ValueError("Require finite square matching 2-D tensors A and L_grad_u (dim >= 2).")
    if not (0.0 <= xi_slip <= 2.0):
        raise ValueError("Gordon-Schowalter slip parameter xi_slip must lie in [0, 2].")

    rate_dt = np.zeros_like(A_mat) if dA_dt is None else as_real_array(dA_dt, "dA_dt")
    if rate_dt.shape != A_mat.shape:
        raise ValueError("dA_dt must be finite and match the shape of A.")
    D = 0.5 * (L_mat + L_mat.T)
    W = 0.5 * (L_mat - L_mat.T)
    corot = rate_dt - (W @ A_mat - A_mat @ W)
    upper = rate_dt - L_mat @ A_mat - A_mat @ L_mat.T
    lower = rate_dt + L_mat.T @ A_mat + A_mat @ L_mat
    L_eff = L_mat - xi_slip * D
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
    A_m = as_real_array(A, "A")
    L_m = as_real_array(L_grad_u, "L_grad_u")
    dA_m = as_real_array(dA_dt, "dA_dt")
    theta_rad = as_real_float(theta_rad, "theta_rad")
    omega_spin = as_real_float(omega_spin, "omega_spin")
    if (
        A_m.ndim != 2
        or A_m.shape[0] < 2
        or A_m.shape[0] != A_m.shape[1]
        or L_m.shape != A_m.shape
        or dA_m.shape != A_m.shape
    ):
        raise ValueError("Require finite matching square tensors A, L_grad_u, dA_dt (dim >= 2) and finite angles/rates.")
    if omega_spin == 0.0:
        raise ValueError("omega_spin must be non-zero to audit frame-spin objectivity.")

    d = A_m.shape[0]
    if d == 2:
        c, s = math.cos(theta_rad), math.sin(theta_rad)
        Q = np.array([[c, -s], [s, c]], dtype=float)
        Omega_f = np.array([[0.0, -omega_spin], [omega_spin, 0.0]], dtype=float)
    else:
        # Full 3-D rotation about unit axis n = (1, 1, 1)/sqrt(3) (extended to higher d via skew blocks)
        # so objectivity failures in (0,2) or (1,2) planes are caught alongside (0,1):
        K = np.zeros((d, d), dtype=float)
        n_inv = 1.0 / math.sqrt(3.0)
        K[:3, :3] = n_inv * np.array(
            [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]],
            dtype=float,
        )
        # Rodrigues exact matrix exponential exp(theta * K) on the 3x3 block:
        Q = np.eye(d, dtype=float)
        K3 = K[:3, :3]
        Q[:3, :3] = np.eye(3) + math.sin(theta_rad) * K3 + (1.0 - math.cos(theta_rad)) * (K3 @ K3)
        Omega_f = omega_spin * K
        # For d > 3, couple remaining dimensions with additional 2-D rotations:
        for idx in range(3, d - 1, 2):
            c, s = math.cos(theta_rad), math.sin(theta_rad)
            Q[idx : idx + 2, idx : idx + 2] = np.array([[c, -s], [s, c]])
            Omega_f[idx : idx + 2, idx : idx + 2] = np.array([[0.0, -omega_spin], [omega_spin, 0.0]])

    # Under x* = Q(t) x with dQ/dt = Omega_f @ Q:
    # A* = Q A Q^T, L* = Q L Q^T + Omega_f, dA*/dt = Q (dA/dt) Q^T + Omega_f A* - A* Omega_f
    A_star = Q @ A_m @ Q.T
    L_star = Q @ L_m @ Q.T + Omega_f
    dA_star = Q @ dA_m @ Q.T + Omega_f @ A_star - A_star @ Omega_f

    op_unrot = as_real_array(rate_operator_fn(A_m, L_m, dA_m), "rate_operator_fn(A, L, dA_dt)")
    op_star = as_real_array(rate_operator_fn(A_star, L_star, dA_star), "rate_operator_fn(A*, L*, dA*_dt)")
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
    F = as_real_array(F_def, "F_def")
    if F.ndim != 2 or F.shape[0] < 2 or F.shape[0] != F.shape[1]:
        raise ValueError("Deformation gradient F_def must be a finite square 2-D matrix (dim >= 2).")
    det_f = float(np.linalg.det(F))
    if not math.isfinite(det_f) or det_f <= 0.0:
        raise ValueError("Physical deformation gradient requires det(F) > 0.")
    B = F @ F.T
    C_cg = F.T @ F
    # Invert F rather than B = F F^T to avoid squaring the condition number:
    F_inv = np.linalg.inv(F)
    B_inv = F_inv.T @ F_inv
    # Singular values of F give non-negative eigenvalues s^2 of B, eliminating I1^2 - tr(B^2) cancellation:
    s2 = np.linalg.svd(F, compute_uv=False) ** 2
    i1 = float(np.sum(s2))
    d = F.shape[0]
    if d == 2:
        i2 = float(det_f**2)
    elif d == 3:
        i2 = float((det_f**2) * np.trace(B_inv))
    else:
        i2 = float(sum(s2[i] * s2[j] for i in range(d) for j in range(i + 1, d)))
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
    C_m = as_real_array(C, "C")
    G0 = as_real_float(G0, "G0")
    tol = as_real_float(tol, "tol")
    if C_m.ndim != 2 or C_m.shape[0] < 2 or C_m.shape[0] != C_m.shape[1] or G0 < 0.0 or tol < 0.0:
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
    psi = 0.5 * G0 * (tr_c - float(np.sum(np.log(np.maximum(evals, 1e-300)))) - d) if is_spd else math.nan
    return {
        "is_spd": is_spd,
        "min_eigenvalue": min_ev,
        "eigenvalues": evals,
        "det_C": det_c,
        "trace_C": tr_c,
        "free_energy_hookean": psi,
    }


def _fk_decompose_from_log_eigs(log_lam: np.ndarray, R: np.ndarray, L: np.ndarray) -> dict:
    """Fattal-Kupferman (2004) decomposition directly in log-eigenvalue space (well-conditioned for any kappa(C))."""
    d = log_lam.size
    Psi = (R * log_lam[None, :]) @ R.T
    Psi = 0.5 * (Psi + Psi.T)
    M_tilde = R.T @ L @ R

    B_tilde = np.diag(np.diag(M_tilde))
    Omega_tilde = np.zeros((d, d), dtype=float)
    comm_tilde = np.zeros((d, d), dtype=float)

    for i in range(d):
        for j in range(i + 1, d):
            # eigh returns log_lam sorted ascending, so delta = log_lam[j] - log_lam[i] >= 0:
            delta = float(log_lam[j] - log_lam[i])
            m_ij, m_ji = float(M_tilde[i, j]), float(M_tilde[j, i])
            if abs(delta) > 1e-7:
                # Exact ratio (e^{psi_j} m_ij + e^{psi_i} m_ji) / (e^{psi_j} - e^{psi_i})
                # rewritten via exp(-delta) in [0, 1) and -expm1(-delta) > 0 to eliminate overflow/underflow:
                if delta >= 0.0:
                    em = math.exp(-delta)
                    om_ij = (m_ij + em * m_ji) / (-math.expm1(-delta))
                else:
                    ep = math.exp(delta)
                    om_ij = -(ep * m_ij + m_ji) / (-math.expm1(delta))
                Omega_tilde[i, j] = om_ij
                Omega_tilde[j, i] = -om_ij
                c_ij = om_ij * delta
                comm_tilde[i, j] = c_ij
                comm_tilde[j, i] = c_ij
            else:
                # Exact degenerate-eigenvalue Fattal-Kupferman limit (L = Omega + B + N C^-1):
                # symmetric block D_tilde_ij commutes with C and belongs to B_tilde, while W_tilde_ij belongs to Omega_tilde:
                om_ij = 0.5 * (m_ij - m_ji)
                d_ij = 0.5 * (m_ij + m_ji)
                Omega_tilde[i, j] = om_ij
                Omega_tilde[j, i] = -om_ij
                B_tilde[i, j] = d_ij
                B_tilde[j, i] = d_ij
                c_ij = om_ij * delta
                comm_tilde[i, j] = c_ij
                comm_tilde[j, i] = c_ij

    B_stretch = R @ B_tilde @ R.T
    Omega = R @ Omega_tilde @ R.T
    dPsi_kin = R @ (comm_tilde + 2.0 * B_tilde) @ R.T
    dPsi_kin = 0.5 * (dPsi_kin + dPsi_kin.T)
    evals = np.exp(np.clip(log_lam, -700.0, 700.0))
    return {
        "Psi": Psi,
        "Omega": Omega,
        "B_stretch": 0.5 * (B_stretch + B_stretch.T),
        "dPsi_dt_kinematic": dPsi_kin,
        "log_eigenvalues": log_lam,
        "eigenvalues": evals,
        "eigenvectors": R,
    }


def log_conformation_decompose_psi(Psi: np.ndarray, L_grad_u: np.ndarray) -> dict:
    """Fattal-Kupferman (2004) decomposition directly from symmetric log-conformation Psi = log(C), avoiding exp->eigh ill-conditioning."""
    Psi_raw = as_real_array(Psi, "Psi")
    L = as_real_array(L_grad_u, "L_grad_u")
    if Psi_raw.shape != L.shape or Psi_raw.ndim != 2 or Psi_raw.shape[0] not in (2, 3):
        raise ValueError("Require matching 2x2 or 3x3 symmetric log-conformation Psi and velocity gradient L.")
    sym_err = float(np.max(np.abs(Psi_raw - Psi_raw.T)))
    if sym_err > 1e-8 * max(1.0, float(np.max(np.abs(Psi_raw)))):
        raise ValueError("log_conformation_decompose_psi requires a symmetric tensor Psi.")
    Psi_sym = 0.5 * (Psi_raw + Psi_raw.T)
    log_lam, R = np.linalg.eigh(Psi_sym)
    return _fk_decompose_from_log_eigs(log_lam, R, L)


def log_conformation_decompose(C: np.ndarray, L_grad_u: np.ndarray) -> dict:
    """The decomposition L = Omega + B + N C^-1 of Fattal and Kupferman (2004), in two or three dimensions."""
    C_raw = as_real_array(C, "C")
    L = as_real_array(L_grad_u, "L_grad_u")
    if C_raw.shape != L.shape or C_raw.ndim != 2 or C_raw.shape[0] not in (2, 3):
        raise ValueError("Require matching 2x2 or 3x3 conformation C and velocity gradient L.")
    sym_err = float(np.max(np.abs(C_raw - C_raw.T)))
    if sym_err > 1e-8 * max(1.0, float(np.max(np.abs(C_raw)))):
        raise ValueError("log_conformation_decompose requires a symmetric conformation tensor C.")
    C_sym = 0.5 * (C_raw + C_raw.T)
    evals, R = np.linalg.eigh(C_sym)
    if np.any(evals <= 0.0):
        raise ValueError(
            "log_conformation_decompose requires strictly SPD conformation tensor C (all eigenvalues > 0)."
        )
    log_lam = np.log(evals)
    res = _fk_decompose_from_log_eigs(log_lam, R, L)
    res["eigenvalues"] = evals
    return res


def exp_conformation(Psi: np.ndarray) -> np.ndarray:
    """Matrix exponential C = exp(Psi) of a symmetric matrix; C is positive definite for every finite Psi."""
    Psi_raw = as_real_array(Psi, "Psi")
    if Psi_raw.ndim != 2 or Psi_raw.shape[0] < 2 or Psi_raw.shape[0] != Psi_raw.shape[1]:
        raise ValueError("Psi must be a finite square symmetric 2-D matrix (dim >= 2).")
    sym_err = float(np.max(np.abs(Psi_raw - Psi_raw.T)))
    if sym_err > 1e-8 * max(1.0, float(np.max(np.abs(Psi_raw)))):
        raise ValueError("exp_conformation requires a symmetric matrix Psi.")
    Psi_sym = 0.5 * (Psi_raw + Psi_raw.T)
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
    t = as_real_array(t_grid, "t_grid").ravel()
    lam = as_real_float(lam, "lam")
    eta_p = as_real_float(eta_p, "eta_p")
    eta_s = as_real_float(eta_s, "eta_s")
    alpha_giesekus = as_real_float(alpha_giesekus, "alpha_giesekus")
    b_fenep = as_real_float(b_fenep, "b_fenep")
    if t.size < 2 or np.any(np.diff(t) <= 0.0) or lam <= 0.0 or eta_p <= 0.0 or eta_s < 0.0:
        raise ValueError("Require finite strictly increasing t_grid (len >= 2), lam > 0, eta_p > 0, and eta_s >= 0.")
    if model not in ("oldroyd_b", "giesekus", "fenep"):
        raise ValueError("model must be 'oldroyd_b', 'giesekus', or 'fenep'.")
    if formulation not in ("log_psi", "direct_euler"):
        raise ValueError("formulation must be 'log_psi' or 'direct_euler'.")

    def _eval_L(t_val: float, expected_dim: int | None = None) -> np.ndarray:
        L_m = as_real_array(L_fn(t_val), "L_fn(t)")
        if L_m.ndim != 2 or L_m.shape[0] != L_m.shape[1] or L_m.shape[0] not in (2, 3):
            raise ValueError("L_fn(t) must return a finite real 2x2 or 3x3 velocity gradient matrix.")
        if expected_dim is not None and L_m.shape != (expected_dim, expected_dim):
            raise ValueError("L_fn(t) changed shape during integration.")
        return L_m

    L0 = _eval_L(float(t[0]))
    d = L0.shape[0]
    if model == "giesekus" and not (0.0 <= alpha_giesekus <= 1.0):
        raise ValueError("Giesekus mobility parameter alpha_giesekus must lie in [0, 1].")
    if model == "fenep" and b_fenep <= float(d):
        raise ValueError(f"FENE-P extensibility parameter b_fenep must exceed dimension d = {d}.")
    G0 = eta_p / lam
    I_d = np.eye(d, dtype=float)

    C_hist = np.zeros((t.size, d, d), dtype=float)
    tau_p_hist = np.zeros((t.size, d, d), dtype=float)
    tau_tot_hist = np.zeros((t.size, d, d), dtype=float)

    def _f_peterlin_from_trace(tr_c: float) -> float:
        # Bird et al. convention: C_eq = I, f(I) = 1, tr(C) < b_fenep:
        return (b_fenep - float(d)) / max(1e-12 * b_fenep, b_fenep - tr_c)

    def _stress_from_C(C_cur: np.ndarray) -> np.ndarray:
        if model == "fenep":
            f_p = _f_peterlin_from_trace(float(np.trace(C_cur)))
            return G0 * (f_p * C_cur - I_d)
        return G0 * (C_cur - I_d)

    def _relax_C(C_cur: np.ndarray) -> np.ndarray:
        if model == "oldroyd_b":
            return -(C_cur - I_d) / lam
        if model == "giesekus":
            cm1 = C_cur - I_d
            return -(cm1 + alpha_giesekus * (cm1 @ cm1)) / lam
        f_p = _f_peterlin_from_trace(float(np.trace(C_cur)))
        return -(f_p * C_cur - I_d) / lam

    def _trace_exp_psi(Psi_mat: np.ndarray) -> float:
        ev_p = np.linalg.eigvalsh(0.5 * (Psi_mat + Psi_mat.T))
        return float(np.sum(np.exp(np.clip(ev_p, -700.0, 700.0))))

    def _rhs_psi(Psi_cur: np.ndarray, t_val: float) -> tuple[np.ndarray, float]:
        L_cur = _eval_L(t_val, expected_dim=d)
        dec = log_conformation_decompose_psi(Psi_cur, L_cur)
        log_ev = dec["log_eigenvalues"]
        R = dec["eigenvectors"]
        # Exact relaxation in Psi-eigenbasis directly from log_ev (never calls eigh(exp(Psi))):
        em_neg = np.expm1(-np.clip(log_ev, -700.0, 700.0))  # exp(-psi_i) - 1
        exp_neg = np.exp(-np.clip(log_ev, -700.0, 700.0))
        rate_L = float(np.linalg.norm(L_cur, ord="fro"))
        if model == "oldroyd_b":
            # C^-1 (-(C - I)/lam) = (exp(-psi) - 1)/lam
            rel_diag = em_neg / lam
            jac_stiff = max(rate_L, float(np.max(exp_neg)) / lam, 1.0 / lam)
        elif model == "giesekus":
            # C^-1 (-[(C - I) + alpha (C - I)^2]/lam) = (exp(-psi) - 1) * (1 + alpha * (exp(psi) - 1)) / lam
            em_pos = np.expm1(np.clip(log_ev, -700.0, 80.0))
            rel_diag = (em_neg * (1.0 + alpha_giesekus * em_pos)) / lam
            exp_pos = np.exp(np.clip(log_ev, -700.0, 80.0))
            jac_stiff = max(rate_L, float(np.max(exp_neg + alpha_giesekus * exp_pos)) / lam, 1.0 / lam)
        else:
            tr_c = float(np.sum(np.exp(np.clip(log_ev, -700.0, 80.0))))
            fp = _f_peterlin_from_trace(tr_c)
            rel_diag = -(fp - exp_neg) / lam
            # Exact trace-relaxation derivative d/d(trC)[fp * trC / lam] = (b / (b - d)) * fp^2 / lam:
            fp_jac = (fp * fp * b_fenep) / (lam * (b_fenep - float(d)))
            jac_stiff = max(rate_L, fp_jac, float(np.max(exp_neg)) / lam)

        rel_psi = (R * rel_diag[None, :]) @ R.T
        out = dec["dPsi_dt_kinematic"] + rel_psi
        return 0.5 * (out + out.T), jac_stiff

    C_cur = I_d.copy()
    Psi_cur = np.zeros((d, d), dtype=float)
    C_hist[0] = C_cur
    tau_p_hist[0] = _stress_from_C(C_cur)
    tau_tot_hist[0] = tau_p_hist[0] + eta_s * (L0 + L0.T)
    blew_up = False
    min_det = 1.0

    for k in range(t.size - 1):
        dt = float(t[k + 1] - t[k])
        tk = float(t[k])
        if formulation == "log_psi":
            t_cur = tk
            t_target = float(t[k + 1])
            dt_sub = dt
            t_tol = 1e-12 * max(dt, abs(t_target), 1e-300)
            h_min = max(1e-12 * dt, 1e-300)
            sub_count = 0
            while t_cur < t_target - t_tol and sub_count < 200000:
                sub_count += 1
                h = min(dt_sub, t_target - t_cur)
                k1, js1 = _rhs_psi(Psi_cur, t_cur)
                if js1 * h > 0.55 and h > h_min:
                    dt_sub = max(h_min, 0.40 / js1)
                    continue
                Psi_mid = Psi_cur + 0.5 * h * k1
                if model == "fenep" and _trace_exp_psi(Psi_mid) >= b_fenep * (1.0 - 1e-10) and h > h_min:
                    dt_sub = max(h_min, 0.5 * h)
                    continue
                k2, js2 = _rhs_psi(Psi_mid, t_cur + 0.5 * h)
                Psi_next = Psi_cur + h * k2
                if (
                    js2 * h > 0.75 or (model == "fenep" and _trace_exp_psi(Psi_next) >= b_fenep * (1.0 - 1e-10))
                ) and h > h_min:
                    dt_sub = max(h_min, 0.5 * h)
                    continue
                if model == "fenep":
                    tr_n = _trace_exp_psi(Psi_next)
                    if tr_n >= b_fenep:
                        # Scale C uniformly in Psi-space (exact additive log shift!) to enforce tr(C) < b:
                        shift = math.log((b_fenep * (1.0 - 1e-9)) / tr_n)
                        Psi_next = Psi_next + shift * I_d
                Psi_cur = 0.5 * (Psi_next + Psi_next.T)
                t_cur += h
                if js2 * h < 0.18:
                    dt_sub = min(dt, 1.5 * h)
            ev_p, R_p = np.linalg.eigh(Psi_cur)
            C_cur = (R_p * np.exp(np.clip(ev_p, -80.0, 80.0))[None, :]) @ R_p.T
            C_cur = 0.5 * (C_cur + C_cur.T)
            det_k = float(math.exp(max(-700.0, min(700.0, float(np.sum(ev_p))))))
            if not np.all(np.isfinite(Psi_cur)):
                blew_up = True
        else:
            L_cur = _eval_L(tk, expected_dim=d)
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

        min_det = min(min_det, det_k)
        C_hist[k + 1] = C_cur
        tau_p_hist[k + 1] = _stress_from_C(C_cur)
        L_next = _eval_L(float(t[k + 1]), expected_dim=d)
        tau_tot_hist[k + 1] = tau_p_hist[k + 1] + eta_s * (L_next + L_next.T)

    return {
        "t": t,
        "C_hist": C_hist,
        "tau_p_hist": tau_p_hist,
        "tau_total_hist": tau_tot_hist,
        "min_det_C": min_det,
        "blew_up": blew_up,
    }
