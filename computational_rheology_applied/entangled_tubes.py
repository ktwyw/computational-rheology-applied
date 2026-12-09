"""The FENE-P and FENE-CR closures, coil-stretch hysteresis, and the Rolie-Poly and Pom-Pom models."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # NumPy 2 renamed trapz to trapezoid

from .tensors_kinematics import exp_conformation, log_conformation_decompose


def solve_fenep_fenecr(
    L_fn: Callable[[float], np.ndarray],
    t_grid: np.ndarray,
    lam: float = 1.0,
    eta_p: float = 1.0,
    b_ext: float = 50.0,
    variant: str = "fenep",
) -> dict:
    """Integrate the FENE-P or the FENE-CR model in three dimensions in the log-conformation form."""
    t = np.asarray(t_grid, dtype=float).ravel()
    if (
        t.size < 2
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0.0)
        or not all(math.isfinite(v) for v in (lam, eta_p, b_ext))
        or lam <= 0.0
        or eta_p <= 0.0
        or b_ext <= 3.0
    ):
        raise ValueError("Require finite increasing t_grid, lam > 0, eta_p > 0, and b_ext > 3.")
    if variant not in ("fenep", "fenecr"):
        raise ValueError("variant must be 'fenep' or 'fenecr'.")

    # Bird et al. convention: C_eq = I and f(C) = (b - 3) / (b - tr(C)) so f(I) == 1 and tr(C) < b:
    b = float(b_ext)
    G0 = float(eta_p / lam)
    I3 = np.eye(3, dtype=float)

    def _f_peterlin(C_m: np.ndarray) -> float:
        tr_c = float(np.trace(C_m))
        return (b - 3.0) / max(1e-12, b - tr_c)

    def _stress(C_m: np.ndarray) -> np.ndarray:
        fp = _f_peterlin(C_m)
        if variant == "fenep":
            return G0 * (fp * C_m - I3)
        return G0 * fp * (C_m - I3)

    def _rhs_psi(Psi_cur: np.ndarray, tk: float) -> tuple[np.ndarray, float]:
        C_cur = exp_conformation(Psi_cur)
        L_cur = np.asarray(L_fn(tk), dtype=float)
        dec = log_conformation_decompose(C_cur, L_cur)
        tr_c = float(np.trace(C_cur))
        fp = _f_peterlin(C_cur)
        rel_C = -(fp * C_cur - I3) / lam if variant == "fenep" else -fp * (C_cur - I3) / lam
        ev = dec["eigenvalues"]
        R = dec["eigenvectors"]
        rel_psi = R @ ((1.0 / ev)[:, None] * (R.T @ rel_C @ R)) @ R.T
        out = dec["dPsi_dt_kinematic"] + 0.5 * (rel_psi + rel_psi.T)
        jac_stiff = (fp * fp * tr_c) / (lam * (b - 3.0))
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
        # Jacobian-aware adaptive RK2 sub-stepping prevents tr(C) >= b singularity overshoots at high Wi:
        while t_cur < t_target - 1e-14:
            h = min(dt_sub, t_target - t_cur)
            k1, js1 = _rhs_psi(Psi, t_cur)
            if js1 * h > 0.6 and h > 1e-12:
                dt_sub = max(1e-12, 0.45 / js1)
                continue
            Psi_mid = Psi + 0.5 * h * k1
            if float(np.trace(exp_conformation(Psi_mid))) >= b - 1e-9 and h > 1e-12:
                dt_sub = max(1e-12, 0.5 * h)
                continue
            k2, js2 = _rhs_psi(Psi_mid, t_cur + 0.5 * h)
            Psi_next = Psi + h * k2
            if (float(np.trace(exp_conformation(Psi_next))) >= b - 1e-9 or js2 * h > 0.8) and h > 1e-12:
                dt_sub = max(1e-12, 0.5 * h)
                continue
            C_cand = exp_conformation(Psi_next)
            if float(np.trace(C_cand)) >= b:
                C_cand = C_cand * ((b - 1e-7) / float(np.trace(C_cand)))
                ev_c, R_c = np.linalg.eigh(C_cand)
                Psi_next = (R_c * np.log(np.maximum(ev_c, 1e-30))[None, :]) @ R_c.T
            Psi = 0.5 * (Psi_next + Psi_next.T)
            t_cur += h
            if js2 * h < 0.2:
                dt_sub = min(dt_tot, 1.5 * h)
        C_cur = exp_conformation(Psi)
        C_hist[k + 1] = C_cur
        tau_hist[k + 1] = _stress(C_cur)
        f_hist[k + 1] = _f_peterlin(C_cur)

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
    wi = np.asarray(wi_grid, dtype=float).ravel()
    if wi.size < 3 or not np.all(np.isfinite(wi)) or np.any(wi <= 0.0) or not math.isfinite(b_ext) or b_ext <= 10.0:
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

    tr_up = float(b_ext) * x2_up
    tr_down = float(b_ext) * x2_down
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
    t = np.asarray(t_grid, dtype=float).ravel()
    if (
        t.size < 2
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0.0)
        or not all(math.isfinite(v) for v in (G0, tau_d, tau_R, beta_ccr, delta_ccr))
        or G0 <= 0.0
        or tau_d <= 0.0
        or tau_R <= 0.0
        or beta_ccr < 0.0
    ):
        raise ValueError("Require finite increasing t_grid, G0 > 0, tau_d > 0, tau_R > 0, and beta_ccr >= 0.")

    I3 = np.eye(3, dtype=float)

    def _rhs_psi(Psi_cur: np.ndarray, tk: float) -> np.ndarray:
        C_cur = exp_conformation(Psi_cur)
        L_cur = np.asarray(L_fn(tk), dtype=float)
        if non_stretching:
            # Non-stretching Rolie-Poly (tr C == 3 constrained):
            k_dot = float(np.sum(L_cur * C_cur)) / 3.0
            dC = (
                L_cur @ C_cur
                + C_cur @ L_cur.T
                - 2.0 * k_dot * C_cur
                - (C_cur - I3) / float(tau_d)
                - 2.0 * float(beta_ccr) * max(0.0, k_dot) * (C_cur - I3)
            )
            dec = log_conformation_decompose(C_cur, np.zeros((3, 3)))
            ev = dec["eigenvalues"]
            R = dec["eigenvectors"]
            # Map full dC/dt to Psi-space via exact Daleckii-Krein divided-difference matrix:
            M_c = R.T @ dC @ R
            out_eig = np.zeros((3, 3), dtype=float)
            log_ev = np.log(ev)
            for i in range(3):
                out_eig[i, i] = M_c[i, i] / ev[i]
                for j in range(i + 1, 3):
                    gap = abs(ev[j] - ev[i]) / (0.5 * (ev[i] + ev[j]))
                    fac = (log_ev[j] - log_ev[i]) / (ev[j] - ev[i]) if gap > 1e-7 else 2.0 / (ev[i] + ev[j])
                    out_eig[i, j] = fac * M_c[i, j]
                    out_eig[j, i] = out_eig[i, j]
            out = R @ out_eig @ R.T
            return 0.5 * (out + out.T)

        dec = log_conformation_decompose(C_cur, L_cur)
        tr_c = max(float(np.trace(C_cur)), 1e-12)
        lam_str = math.sqrt(tr_c / 3.0)
        ccr_rate = (2.0 * (1.0 - 1.0 / lam_str) / float(tau_R)) * (lam_str ** (2.0 * float(delta_ccr)))
        rel_C = (
            -(C_cur - I3) / float(tau_d)
            - (2.0 * (1.0 - 1.0 / lam_str) / float(tau_R)) * C_cur
            - float(beta_ccr) * ccr_rate * (C_cur - I3)
        )
        ev = dec["eigenvalues"]
        R = dec["eigenvectors"]
        rel_psi = R @ ((1.0 / ev)[:, None] * (R.T @ rel_C @ R)) @ R.T
        out = dec["dPsi_dt_kinematic"] + 0.5 * (rel_psi + rel_psi.T)
        return 0.5 * (out + out.T)

    Psi = np.zeros((3, 3), dtype=float)
    C_hist = np.zeros((t.size, 3, 3), dtype=float)
    tau_hist = np.zeros((t.size, 3, 3), dtype=float)
    stretch = np.ones(t.size, dtype=float)
    C_hist[0] = I3

    for k in range(t.size - 1):
        dt = float(t[k + 1] - t[k])
        tk = float(t[k])
        k1 = _rhs_psi(Psi, tk)
        k2 = _rhs_psi(Psi + 0.5 * dt * k1, tk + 0.5 * dt)
        Psi = Psi + dt * k2
        C_cur = exp_conformation(Psi)
        if non_stretching:
            C_cur = 3.0 * C_cur / float(np.trace(C_cur))
            ev, R = np.linalg.eigh(C_cur)
            Psi = (R * np.log(ev)[None, :]) @ R.T
        C_hist[k + 1] = C_cur
        tau_hist[k + 1] = float(G0) * (C_cur - I3)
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
    t = np.asarray(t_grid, dtype=float).ravel()
    if (
        t.size < 2
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0.0)
        or not all(math.isfinite(v) for v in (G0, tau_b, tau_s))
        or G0 <= 0.0
        or tau_b <= 0.0
        or tau_s <= 0.0
        or q_arms < 1
    ):
        raise ValueError("Require finite increasing t_grid, positive G0/tau_b/tau_s, and q_arms >= 1.")

    I3 = np.eye(3, dtype=float)
    q = float(q_arms)

    def _rhs_A_psi(Psi_A: np.ndarray, tk: float) -> np.ndarray:
        A_cur = exp_conformation(Psi_A)
        L_cur = np.asarray(L_fn(tk), dtype=float)
        dec = log_conformation_decompose(A_cur, L_cur)
        rel_A = -(A_cur - I3) / float(tau_b)
        ev = dec["eigenvalues"]
        R = dec["eigenvectors"]
        rel_psi = R @ ((1.0 / ev)[:, None] * (R.T @ rel_A @ R)) @ R.T
        out = dec["dPsi_dt_kinematic"] + 0.5 * (rel_psi + rel_psi.T)
        return 0.5 * (out + out.T)

    Psi_A = np.zeros((3, 3), dtype=float)
    lam_cur = 1.0
    S_hist = np.zeros((t.size, 3, 3), dtype=float)
    lam_hist = np.ones(t.size, dtype=float)
    tau_hist = np.zeros((t.size, 3, 3), dtype=float)
    S_hist[0] = I3 / 3.0

    for k in range(t.size - 1):
        dt = float(t[k + 1] - t[k])
        tk = float(t[k])
        A_cur = exp_conformation(Psi_A)
        S_cur = A_cur / float(np.trace(A_cur))
        L_cur = np.asarray(L_fn(tk), dtype=float)

        # Advance auxiliary orientation tensor A via RK2 in log-space:
        k1_A = _rhs_A_psi(Psi_A, tk)
        k2_A = _rhs_A_psi(Psi_A + 0.5 * dt * k1_A, tk + 0.5 * dt)
        Psi_A = Psi_A + dt * k2_A
        A_next = exp_conformation(Psi_A)
        S_next = A_next / float(np.trace(A_next))

        # Advance backbone stretch lambda with branch-point withdrawal priority cap lambda <= q:
        L_mid = 0.5 * (L_cur + np.asarray(L_fn(float(t[k + 1])), dtype=float))
        S_mid = 0.5 * (S_cur + S_next)
        stretch_drive = float(np.sum(L_mid * S_mid))

        def _dlam(lv: float) -> float:
            # McLeish & Larson (1998) backbone stretch rate prior to q-arm branch-point withdrawal:
            return lv * stretch_drive - (lv - 1.0) / float(tau_s)

        l_mid = max(1.0, lam_cur + 0.5 * dt * _dlam(lam_cur))
        if enforce_arm_cap:
            l_mid = min(l_mid, q)
        lam_cur = max(1.0, lam_cur + dt * _dlam(l_mid))
        if enforce_arm_cap:
            lam_cur = min(lam_cur, q)

        S_hist[k + 1] = S_next
        lam_hist[k + 1] = lam_cur
        tau_hist[k + 1] = 3.0 * float(G0) * (lam_cur**2) * (S_next - I3 / 3.0)

    return {
        "t": t,
        "S_orientation": S_hist,
        "lambda_stretch": lam_hist,
        "tau_p": tau_hist,
        "tau_xy": tau_hist[:, 0, 1],
        "N1": tau_hist[:, 0, 0] - tau_hist[:, 1, 1],
    }
