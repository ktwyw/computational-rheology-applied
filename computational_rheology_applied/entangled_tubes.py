"""The FENE-P and FENE-CR closures, coil-stretch hysteresis, and the Rolie-Poly and Pom-Pom models."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ._validation import as_real_array, as_real_float
from .tensors_kinematics import log_conformation_decompose_psi

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz to trapezoid


def _eval_L_3x3(L_fn: Callable[[float], np.ndarray], tk: float) -> np.ndarray:
    """Evaluate and validate a finite real 3x3 velocity gradient matrix."""
    L_cur = as_real_array(L_fn(tk), "L_fn(t)")
    if L_cur.shape != (3, 3):
        raise ValueError("L_fn(t) must return a finite real 3x3 velocity gradient tensor.")
    return L_cur


def _trace_exp_psi_3(Psi: np.ndarray) -> float:
    """Compute tr(exp(Psi)) directly from the eigenvalues of symmetric Psi."""
    ev = np.linalg.eigvalsh(0.5 * (Psi + Psi.T))
    return float(np.sum(np.exp(np.clip(ev, -700.0, 700.0))))


def _exp_psi_and_trace(Psi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (C = exp(Psi), log_evals, eigenvectors) from symmetric Psi without re-diagonalizing C."""
    Psi_sym = 0.5 * (Psi + Psi.T)
    log_ev, R = np.linalg.eigh(Psi_sym)
    C = (R * np.exp(np.clip(log_ev, -80.0, 80.0))[None, :]) @ R.T
    return 0.5 * (C + C.T), log_ev, R


def solve_fenep_fenecr(
    L_fn: Callable[[float], np.ndarray],
    t_grid: np.ndarray,
    lam: float = 1.0,
    eta_p: float = 1.0,
    b_ext: float = 50.0,
    variant: str = "fenep",
) -> dict:
    """Integrate the FENE-P or the FENE-CR model in three dimensions in the log-conformation form."""
    t = as_real_array(t_grid, "t_grid").ravel()
    lam = as_real_float(lam, "lam")
    eta_p = as_real_float(eta_p, "eta_p")
    b_ext = as_real_float(b_ext, "b_ext")
    if t.size < 2 or np.any(np.diff(t) <= 0.0) or lam <= 0.0 or eta_p <= 0.0 or b_ext <= 3.0:
        raise ValueError("Require finite increasing t_grid, lam > 0, eta_p > 0, and b_ext > 3.")
    if variant not in ("fenep", "fenecr"):
        raise ValueError("variant must be 'fenep' or 'fenecr'.")

    # Bird et al. convention: C_eq = I and f(C) = (b - 3) / (b - tr(C)) so f(I) == 1 and tr(C) < b:
    b = b_ext
    G0 = eta_p / lam
    I3 = np.eye(3, dtype=float)

    def _f_peterlin_from_trace(tr_c: float) -> float:
        return (b - 3.0) / max(1e-12 * b, b - tr_c)

    def _stress(C_m: np.ndarray) -> np.ndarray:
        fp = _f_peterlin_from_trace(float(np.trace(C_m)))
        if variant == "fenep":
            return G0 * (fp * C_m - I3)
        return G0 * fp * (C_m - I3)

    def _rhs_psi(Psi_cur: np.ndarray, tk: float) -> tuple[np.ndarray, float]:
        L_cur = _eval_L_3x3(L_fn, tk)
        dec = log_conformation_decompose_psi(Psi_cur, L_cur)
        log_ev = dec["log_eigenvalues"]
        R = dec["eigenvectors"]
        tr_c = float(np.sum(np.exp(np.clip(log_ev, -700.0, 80.0))))
        fp = _f_peterlin_from_trace(tr_c)
        exp_neg = np.exp(-np.clip(log_ev, -700.0, 700.0))
        if variant == "fenep":
            # C^-1 (-(fp * C - I) / lam) = -(fp - exp(-psi)) / lam
            rel_diag = -(fp - exp_neg) / lam
            # Exact product-rule derivative d/d(trC)[fp * trC / lam] = (b / (b - 3)) * fp^2 / lam:
            fp_jac = (fp * fp * b) / (lam * (b - 3.0))
        else:
            # C^-1 (-fp * (C - I) / lam) = fp * (exp(-psi) - 1) / lam
            rel_diag = fp * np.expm1(-np.clip(log_ev, -700.0, 700.0)) / lam
            # Exact product-rule derivative d/d(trC)[fp * (trC - 3) / lam] = fp^2 / lam:
            fp_jac = (fp * fp) / lam
        rel_psi = (R * rel_diag[None, :]) @ R.T
        out = dec["dPsi_dt_kinematic"] + rel_psi
        rate_L = float(np.linalg.norm(L_cur, ord="fro"))
        jac_stiff = max(fp_jac, rate_L, (fp * float(np.max(exp_neg))) / lam)
        return 0.5 * (out + out.T), jac_stiff

    Psi = np.zeros((3, 3), dtype=float)
    C_hist = np.zeros((t.size, 3, 3), dtype=float)
    tau_hist = np.zeros((t.size, 3, 3), dtype=float)
    f_hist = np.ones(t.size, dtype=float)
    C_hist[0] = I3

    for k in range(t.size - 1):
        dt_tot = float(t[k + 1] - t[k])
        t_cur = float(t[k])
        t_target = float(t[k + 1])
        dt_sub = dt_tot
        t_tol = 1e-12 * max(dt_tot, abs(t_target), 1e-300)
        h_min = max(1e-12 * dt_tot, 1e-300)
        sub_count = 0
        # Jacobian-aware adaptive RK2 sub-stepping prevents tr(C) >= b singularity overshoots at high Wi:
        while t_cur < t_target - t_tol and sub_count < 200000:
            sub_count += 1
            h = min(dt_sub, t_target - t_cur)
            k1, js1 = _rhs_psi(Psi, t_cur)
            if js1 * h > 0.55 and h > h_min:
                dt_sub = max(h_min, 0.40 / js1)
                continue
            Psi_mid = Psi + 0.5 * h * k1
            if _trace_exp_psi_3(Psi_mid) >= b * (1.0 - 1e-10) and h > h_min:
                dt_sub = max(h_min, 0.5 * h)
                continue
            k2, js2 = _rhs_psi(Psi_mid, t_cur + 0.5 * h)
            Psi_next = Psi + h * k2
            if (_trace_exp_psi_3(Psi_next) >= b * (1.0 - 1e-10) or js2 * h > 0.75) and h > h_min:
                dt_sub = max(h_min, 0.5 * h)
                continue
            tr_cand = _trace_exp_psi_3(Psi_next)
            if tr_cand >= b:
                # Exact uniform trace scaling in Psi-space (additive log shift) enforces tr(C) < b strictly:
                Psi_next = Psi_next + math.log((b * (1.0 - 1e-9)) / tr_cand) * I3
            Psi = 0.5 * (Psi_next + Psi_next.T)
            t_cur += h
            if js2 * h < 0.18:
                dt_sub = min(dt_tot, 1.5 * h)
        C_cur, _, _ = _exp_psi_and_trace(Psi)
        C_hist[k + 1] = C_cur
        tau_hist[k + 1] = _stress(C_cur)
        f_hist[k + 1] = _f_peterlin_from_trace(float(np.trace(C_cur)))

    return {
        "t": t,
        "C": C_hist,
        "tau_p": tau_hist,
        "trace_C": np.trace(C_hist, axis1=1, axis2=2),
        "peterlin_f": f_hist,
    }


def fenep_planar_extension_hysteresis(
    wi_grid: np.ndarray,
    b_ext: float = 120.0,
    include_conformation_dependent_drag: bool = True,
) -> dict:
    """Coil-stretch hysteresis in planar extension from de Gennes's deterministic (b >> 1) reduced equation with conformation-dependent drag (kappa = 4.5).

    Returns the scaled excess square stretch ``b_ext * x^2`` along an increasing rate sweep starting from the
    coiled state (``trC_up``) and a decreasing rate sweep starting from the state reached at ``max(wi_grid)``
    (``trC_down``).
    """
    wi = as_real_array(wi_grid, "wi_grid").ravel()
    b_ext = as_real_float(b_ext, "b_ext")
    if wi.size < 3 or np.any(wi <= 0.0) or b_ext <= 10.0:
        raise ValueError("Require finite positive wi_grid (len >= 3) and b_ext > 10.")

    kappa_drag = 4.5 if include_conformation_dependent_drag else 0.0
    wi_sorted = np.sort(wi)

    def _upper_stretched_x2(w_f: float) -> float:
        # Exact upper stable root u = x^2 in (0, 1) of (1 - u)*(1 + kappa*u) = 1 / (2*Wi):
        if kappa_drag <= 0.0:
            return max(0.0, 1.0 - 0.5 / w_f) if w_f > 0.5 else 0.0
        # kappa * u^2 - (kappa - 1) * u + (1/(2*Wi) - 1) = 0
        c_term = (0.5 / w_f) - 1.0
        disc = (kappa_drag - 1.0) ** 2 - 4.0 * kappa_drag * c_term
        if disc < 0.0:
            return 0.0
        u_plus = 0.5 * ((kappa_drag - 1.0) + math.sqrt(disc)) / kappa_drag
        u_fold = max(0.0, (kappa_drag - 1.0) / (2.0 * kappa_drag))
        return float(min(u_plus, 1.0 - 1e-12)) if u_plus >= u_fold - 1e-14 and u_plus > 0.0 else 0.0

    # Up-sweep from coil (x = 0): coil x = 0 is linearly stable for Wi <= 0.5, jumps to upper branch for Wi > 0.5:
    x2_up = np.array([0.0 if float(w) <= 0.5 else _upper_stretched_x2(float(w)) for w in wi_sorted], dtype=float)

    # Down-sweep starts from the state x2_up[-1] actually reached at max(wi_sorted):
    if x2_up[-1] <= 0.0 or kappa_drag <= 1.0:
        x2_down = x2_up.copy()
    else:
        wi_fold_min = (2.0 * kappa_drag) / ((1.0 + kappa_drag) ** 2)
        x2_down = np.array(
            [_upper_stretched_x2(float(w)) if float(w) >= wi_fold_min else 0.0 for w in wi_sorted],
            dtype=float,
        )

    tr_up = b_ext * x2_up
    tr_down = b_ext * x2_down
    area = float(_trapezoid(np.abs(tr_down - tr_up), wi_sorted))
    return {
        "wi": wi_sorted,
        "trC_up": tr_up,
        "trC_down": tr_down,
        "hysteresis_area": area,
    }


def solve_rolie_poly(
    L_fn: Callable[[float], np.ndarray],
    t_grid: np.ndarray,
    G0: float = 2.0e5,
    tau_d: float = 12.0,
    tau_R: float = 0.35,
    beta_ccr: float = 0.5,
    delta_ccr: float = -0.5,
    non_stretching: bool = False,
) -> dict:
    """The Rolie-Poly model of Likhtman and Graham (2003), integrated in the log-conformation form."""
    t = as_real_array(t_grid, "t_grid").ravel()
    G0 = as_real_float(G0, "G0")
    tau_d = as_real_float(tau_d, "tau_d")
    tau_R = as_real_float(tau_R, "tau_R")
    beta_ccr = as_real_float(beta_ccr, "beta_ccr")
    delta_ccr = as_real_float(delta_ccr, "delta_ccr")
    if t.size < 2 or np.any(np.diff(t) <= 0.0) or G0 <= 0.0 or tau_d <= 0.0 or tau_R <= 0.0 or beta_ccr < 0.0:
        raise ValueError("Require finite increasing t_grid, G0 > 0, tau_d > 0, tau_R > 0, and beta_ccr >= 0.")

    I3 = np.eye(3, dtype=float)

    def _rhs_psi(Psi_cur: np.ndarray, tk: float) -> tuple[np.ndarray, float]:
        L_cur = _eval_L_3x3(L_fn, tk)
        dec = log_conformation_decompose_psi(Psi_cur, L_cur)
        log_ev = dec["log_eigenvalues"]
        R = dec["eigenvectors"]
        ev_safe = np.exp(np.clip(log_ev, -700.0, 80.0))
        exp_neg = np.exp(-np.clip(log_ev, -700.0, 700.0))
        em_neg = np.expm1(-np.clip(log_ev, -700.0, 700.0))  # exp(-psi) - 1
        rate_L = float(np.linalg.norm(L_cur, ord="fro"))

        if non_stretching:
            # Non-stretching Rolie-Poly (tr C == 3 constrained):
            # In Psi-space, dPsi/dt = dPsi_kin - 2 * k_dot * I + (1/tau_d + 2*beta_ccr*max(0,k_dot))*(exp(-Psi) - I):
            C_cur = (R * ev_safe[None, :]) @ R.T
            k_dot = float(np.sum(L_cur * C_cur)) / 3.0
            eff_rel = (1.0 / tau_d) + 2.0 * beta_ccr * max(0.0, k_dot)
            rel_diag = -2.0 * k_dot + eff_rel * em_neg
            rel_psi = (R * rel_diag[None, :]) @ R.T
            out = dec["dPsi_dt_kinematic"] + rel_psi
            stiff = max(rate_L, eff_rel * max(1.0, float(np.max(exp_neg))), 2.0 * abs(k_dot))
            return 0.5 * (out + out.T), stiff

        tr_c = max(float(np.sum(ev_safe)), 1e-12)
        lam_str = math.sqrt(tr_c / 3.0)
        stretch_rate = 2.0 * (1.0 - 1.0 / lam_str) / tau_R
        ccr_rate = stretch_rate * (lam_str ** (2.0 * delta_ccr))
        # C^-1 @ rel_C has diagonal entries:
        # ((1/tau_d + beta_ccr * ccr_rate) * (exp(-psi_i) - 1)) - stretch_rate
        coeff_orient = (1.0 / tau_d) + beta_ccr * ccr_rate
        rel_diag = coeff_orient * em_neg - stretch_rate
        rel_psi = (R * rel_diag[None, :]) @ R.T
        out = dec["dPsi_dt_kinematic"] + rel_psi
        stiff = max(
            rate_L,
            2.0 / tau_R,
            abs(stretch_rate),
            abs(coeff_orient) * max(1.0, float(np.max(exp_neg))),
        )
        return 0.5 * (out + out.T), stiff

    Psi = np.zeros((3, 3), dtype=float)
    C_hist = np.zeros((t.size, 3, 3), dtype=float)
    tau_hist = np.zeros((t.size, 3, 3), dtype=float)
    stretch = np.ones(t.size, dtype=float)
    C_hist[0] = I3

    for k in range(t.size - 1):
        dt_tot = float(t[k + 1] - t[k])
        t_cur = float(t[k])
        t_target = float(t[k + 1])
        dt_sub = dt_tot
        t_tol = 1e-12 * max(dt_tot, abs(t_target), 1e-300)
        h_min = max(1e-12 * dt_tot, 1e-300)
        sub_count = 0
        while t_cur < t_target - t_tol and sub_count < 200000:
            sub_count += 1
            h = min(dt_sub, t_target - t_cur)
            k1, s1 = _rhs_psi(Psi, t_cur)
            if s1 * h > 0.55 and h > h_min:
                dt_sub = max(h_min, 0.40 / s1)
                continue
            Psi_mid = Psi + 0.5 * h * k1
            k2, s2 = _rhs_psi(Psi_mid, t_cur + 0.5 * h)
            if s2 * h > 0.75 and h > h_min:
                dt_sub = max(h_min, 0.5 * h)
                continue
            Psi = 0.5 * ((Psi + h * k2) + (Psi + h * k2).T)
            if non_stretching:
                # Enforce exact tr(exp(Psi)) == 3 via additive log shift (no eigh(C) ill-conditioning):
                tr_p = _trace_exp_psi_3(Psi)
                if tr_p > 0.0:
                    Psi = Psi + math.log(3.0 / tr_p) * I3
            t_cur += h
            if s2 * h < 0.18:
                dt_sub = min(dt_tot, 1.5 * h)

        C_cur, _, _ = _exp_psi_and_trace(Psi)
        C_hist[k + 1] = C_cur
        tau_hist[k + 1] = G0 * (C_cur - I3)
        stretch[k + 1] = math.sqrt(max(float(np.trace(C_cur)), 0.0) / 3.0)

    return {
        "t": t,
        "C": C_hist,
        "tau_p": tau_hist,
        "stretch_lambda": stretch,
        "tau_xy": tau_hist[:, 0, 1],
        "N1": tau_hist[:, 0, 0] - tau_hist[:, 1, 1],
    }


def solve_pom_pom_melt(
    L_fn: Callable[[float], np.ndarray],
    t_grid: np.ndarray,
    G0: float = 1.5e4,
    tau_b: float = 4.0,
    tau_s: float = 0.60,
    q_arms: int = 5,
    enforce_arm_cap: bool = True,
) -> dict:
    """The differential Pom-Pom model of McLeish and Larson (1998) for branched polymer melts."""
    t = as_real_array(t_grid, "t_grid").ravel()
    G0 = as_real_float(G0, "G0")
    tau_b = as_real_float(tau_b, "tau_b")
    tau_s = as_real_float(tau_s, "tau_s")
    q = as_real_float(q_arms, "q_arms")
    if t.size < 2 or np.any(np.diff(t) <= 0.0) or G0 <= 0.0 or tau_b <= 0.0 or tau_s <= 0.0 or q < 1.0:
        raise ValueError("Require finite increasing t_grid, positive G0/tau_b/tau_s, and q_arms >= 1.")

    I3 = np.eye(3, dtype=float)

    def _orientation_from_psi(Psi_A: np.ndarray) -> np.ndarray:
        """Compute S = A / tr(A) directly from Psi_A eigenvalues via softmax (overflow/underflow-proof)."""
        log_ev, R = np.linalg.eigh(0.5 * (Psi_A + Psi_A.T))
        shifted = np.exp(log_ev - float(np.max(log_ev)))
        weights = shifted / float(np.sum(shifted))
        S = (R * weights[None, :]) @ R.T
        return 0.5 * (S + S.T)

    def _rhs_A_psi(Psi_A: np.ndarray, tk: float) -> tuple[np.ndarray, float]:
        L_cur = _eval_L_3x3(L_fn, tk)
        dec = log_conformation_decompose_psi(Psi_A, L_cur)
        log_ev = dec["log_eigenvalues"]
        R = dec["eigenvectors"]
        # C^-1 (-(A - I)/tau_b) = (exp(-psi) - 1)/tau_b directly in Psi-eigenbasis:
        em_neg = np.expm1(-np.clip(log_ev, -700.0, 700.0))
        exp_neg = np.exp(-np.clip(log_ev, -700.0, 700.0))
        rel_psi = (R * (em_neg / tau_b)[None, :]) @ R.T
        out = dec["dPsi_dt_kinematic"] + rel_psi
        stiff = max(float(np.linalg.norm(L_cur, ord="fro")), float(np.max(exp_neg)) / tau_b, 1.0 / tau_b)
        return 0.5 * (out + out.T), stiff

    Psi_A = np.zeros((3, 3), dtype=float)
    lam_cur = 1.0
    S_hist = np.zeros((t.size, 3, 3), dtype=float)
    lam_hist = np.ones(t.size, dtype=float)
    tau_hist = np.zeros((t.size, 3, 3), dtype=float)
    S_hist[0] = I3 / 3.0

    for k in range(t.size - 1):
        dt_tot = float(t[k + 1] - t[k])
        t_cur = float(t[k])
        t_target = float(t[k + 1])
        dt_sub = dt_tot
        t_tol = 1e-12 * max(dt_tot, abs(t_target), 1e-300)
        h_min = max(1e-12 * dt_tot, 1e-300)
        sub_count = 0

        while t_cur < t_target - t_tol and sub_count < 200000:
            sub_count += 1
            h = min(dt_sub, t_target - t_cur)
            k1_A, s1 = _rhs_A_psi(Psi_A, t_cur)
            L_beg = _eval_L_3x3(L_fn, t_cur)
            S_beg = _orientation_from_psi(Psi_A)
            drive_beg = float(np.sum(L_beg * S_beg))
            stiff1 = max(s1, 1.0 / tau_s, abs(drive_beg))
            if stiff1 * h > 0.55 and h > h_min:
                dt_sub = max(h_min, 0.40 / stiff1)
                continue
            Psi_mid = Psi_A + 0.5 * h * k1_A
            k2_A, s2 = _rhs_A_psi(Psi_mid, t_cur + 0.5 * h)
            stiff2 = max(s2, 1.0 / tau_s, abs(drive_beg))
            if stiff2 * h > 0.75 and h > h_min:
                dt_sub = max(h_min, 0.5 * h)
                continue

            Psi_next = 0.5 * ((Psi_A + h * k2_A) + (Psi_A + h * k2_A).T)
            S_next = _orientation_from_psi(Psi_next)
            L_end = _eval_L_3x3(L_fn, t_cur + h)
            L_mid = 0.5 * (L_beg + L_end)
            S_mid = 0.5 * (S_beg + S_next)
            stretch_drive = float(np.sum(L_mid * S_mid))

            def _dlam(lv: float, sd: float = stretch_drive) -> float:
                return lv * sd - (lv - 1.0) / tau_s

            l_mid = max(1.0, lam_cur + 0.5 * h * _dlam(lam_cur))
            if enforce_arm_cap:
                l_mid = min(l_mid, q)
            lam_cur = max(1.0, lam_cur + h * _dlam(l_mid))
            if enforce_arm_cap:
                lam_cur = min(lam_cur, q)

            Psi_A = Psi_next
            t_cur += h
            if stiff2 * h < 0.18:
                dt_sub = min(dt_tot, 1.5 * h)

        S_out = _orientation_from_psi(Psi_A)
        S_hist[k + 1] = S_out
        lam_hist[k + 1] = lam_cur
        tau_hist[k + 1] = 3.0 * G0 * (lam_cur**2) * (S_out - I3 / 3.0)

    return {
        "t": t,
        "S_orientation": S_hist,
        "lambda_stretch": lam_hist,
        "tau_p": tau_hist,
        "tau_xy": tau_hist[:, 0, 1],
        "N1": tau_hist[:, 0, 0] - tau_hist[:, 1, 1],
    }
