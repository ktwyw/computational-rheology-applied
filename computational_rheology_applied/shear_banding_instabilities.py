"""Non-monotonic flow curves, shear banding in the diffusive Johnson-Segalman model and in a two-species micelle model, and the Pakdel-McKinley criterion."""

from __future__ import annotations

import math

import numpy as np


def _solve_neumann_diffusion_1d(u_rhs: np.ndarray, alpha_lap: float) -> np.ndarray:
    """Solve (I - alpha_lap * D2) u = u_rhs on a cell-centred grid with zero-flux walls, with the tridiagonal algorithm."""
    n = u_rhs.size
    if alpha_lap <= 0.0 or n < 3:
        return u_rhs.copy()
    # Cell-centered zero-flux Neumann Laplacian: boundary rows have [-1, +1], interior rows have [+1, -2, +1]:
    diag = np.full(n, 1.0 + 2.0 * alpha_lap, dtype=float)
    diag[0] = 1.0 + alpha_lap
    diag[-1] = 1.0 + alpha_lap
    lower = np.full(n - 1, -alpha_lap, dtype=float)
    upper = np.full(n - 1, -alpha_lap, dtype=float)

    c_prime = np.zeros(n - 1, dtype=float)
    d_prime = np.zeros(n, dtype=float)
    c_prime[0] = upper[0] / diag[0]
    d_prime[0] = u_rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - lower[i - 1] * c_prime[i - 1]
        if i < n - 1:
            c_prime[i] = upper[i] / denom
        d_prime[i] = (u_rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom

    x = np.zeros(n, dtype=float)
    x[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def steady_johnson_segalman_curve(
    rates: np.ndarray,
    G0: float = 1.0,
    lam: float = 1.0,
    eta_s: float = 0.05,
    xi_slip: float = 0.2,
) -> dict:
    """Steady flow curve of the Johnson-Segalman model in homogeneous shear, and the shear rates at its maximum and minimum."""
    gdot = np.asarray(rates, dtype=float).ravel()
    if (
        gdot.size == 0
        or not np.all(np.isfinite(gdot))
        or not all(math.isfinite(v) for v in (G0, lam, eta_s, xi_slip))
        or G0 <= 0.0
        or lam <= 0.0
        or eta_s < 0.0
        or not (0.0 <= xi_slip <= 2.0)
    ):
        raise ValueError("Invalid parameters for steady_johnson_segalman_curve.")

    alpha_xi = float(xi_slip * (2.0 - xi_slip))
    w2 = alpha_xi * ((lam * gdot) ** 2)
    tau_p = (G0 * lam * gdot) / (1.0 + w2)
    tau_tot = eta_s * gdot + tau_p
    beta_s = eta_s / (G0 * lam)
    non_mono = (alpha_xi > 1e-12) and (beta_s < 0.125 - 1e-12)

    spinodal_rates: tuple[float, float] | None = None
    if non_mono:
        if beta_s <= 1e-14:
            r_lo = 1.0 / (lam * math.sqrt(alpha_xi))
            spinodal_rates = (r_lo, math.inf)
        else:
            disc = math.sqrt(max(0.0, 1.0 - 8.0 * beta_s))
            # (1 + w^2)^2 * beta_s + (1 - w^2) = 0 -> beta_s w^4 + (2*beta_s - 1) w^2 + (1 + beta_s) = 0:
            w2_lo = ((1.0 - 2.0 * beta_s) - disc) / (2.0 * beta_s)
            w2_hi = ((1.0 - 2.0 * beta_s) + disc) / (2.0 * beta_s)
            spinodal_rates = (
                math.sqrt(max(0.0, w2_lo) / alpha_xi) / lam,
                math.sqrt(max(0.0, w2_hi) / alpha_xi) / lam,
            )

    return {
        "rates": gdot,
        "tau_polymer": tau_p,
        "tau_total": tau_tot,
        "beta_solvent": beta_s,
        "is_non_monotonic": non_mono,
        "spinodal_rates": spinodal_rates,
    }


def solve_1d_diffusive_johnson_segalman(
    wi_applied: float = 3.0,
    beta_s: float = 0.05,
    xi_slip: float = 0.2,
    l_diff: float = 0.025,
    ny: int = 64,
    t_end: float = 80.0,
    dt: float = 0.025,
    init_perturbation: float = 0.03,
) -> dict:
    """Diffusive Johnson-Segalman model in plane Couette flow in one dimension (stress diffusion implicit)."""
    if (
        not all(math.isfinite(v) for v in (wi_applied, beta_s, xi_slip, l_diff, t_end, dt, init_perturbation))
        or beta_s <= 0.0
        or not (0.0 <= xi_slip <= 2.0)
        or l_diff < 0.0
        or ny < 8
        or t_end <= 0.0
        or dt <= 0.0
    ):
        raise ValueError("Invalid parameters for solve_1d_diffusive_johnson_segalman.")

    dy = 1.0 / float(ny)
    y = (np.arange(ny, dtype=float) + 0.5) * dy
    a_gs = 1.0 - float(xi_slip)  # Gordon-Schowalter parameter a in (-1, 1)

    # Start near homogeneous steady state with a smooth cosine perturbation across the gap:
    hom = steady_johnson_segalman_curve(np.array([wi_applied]), G0=1.0, lam=1.0, eta_s=beta_s, xi_slip=xi_slip)
    tau_xy = np.full(ny, float(hom["tau_polymer"][0])) + float(init_perturbation) * np.cos(math.pi * y)
    w_init = wi_applied
    denom0 = 1.0 + (1.0 - a_gs**2) * (w_init**2)
    tau_xx = np.full(ny, (1.0 + a_gs) * (w_init**2) / denom0)
    tau_yy = np.full(ny, -(1.0 - a_gs) * (w_init**2) / denom0)

    n_steps = max(2, int(round(t_end / dt)))
    alpha_lap = float(dt) * ((float(l_diff) / dy) ** 2)

    for _ in range(n_steps):
        # Exact creeping Couette stress balance: Sigma(t) = beta_s * Wi + mean(tau_xy)
        sigma_tot = float(beta_s * wi_applied) + float(np.mean(tau_xy))
        gdot = (sigma_tot - tau_xy) / float(beta_s)

        # Dimensionless JS constitutive reaction (G0 = 1, lam = 1):
        # d(tau_xx)/dt = -tau_xx + (1 + a) * gdot * tau_xy
        # d(tau_yy)/dt = -tau_yy - (1 - a) * gdot * tau_xy
        # d(tau_xy)/dt = -tau_xy + gdot + 0.5 * ((1 + a)*tau_yy - (1 - a)*tau_xx) * gdot
        d_xx = -tau_xx + (1.0 + a_gs) * gdot * tau_xy
        d_yy = -tau_yy - (1.0 - a_gs) * gdot * tau_xy
        d_xy = -tau_xy + gdot + 0.5 * ((1.0 + a_gs) * tau_yy - (1.0 - a_gs) * tau_xx) * gdot

        txx_mid = tau_xx + 0.5 * dt * d_xx
        tyy_mid = tau_yy + 0.5 * dt * d_yy
        txy_mid = tau_xy + 0.5 * dt * d_xy
        sig_mid = float(beta_s * wi_applied) + float(np.mean(txy_mid))
        g_mid = (sig_mid - txy_mid) / float(beta_s)

        rhs_xx = tau_xx + dt * (-txx_mid + (1.0 + a_gs) * g_mid * txy_mid)
        rhs_yy = tau_yy + dt * (-tyy_mid - (1.0 - a_gs) * g_mid * txy_mid)
        rhs_xy = tau_xy + dt * (-txy_mid + g_mid + 0.5 * ((1.0 + a_gs) * tyy_mid - (1.0 - a_gs) * txx_mid) * g_mid)

        tau_xx = _solve_neumann_diffusion_1d(rhs_xx, alpha_lap)
        tau_yy = _solve_neumann_diffusion_1d(rhs_yy, alpha_lap)
        tau_xy = _solve_neumann_diffusion_1d(rhs_xy, alpha_lap)

    sigma_final = float(beta_s * wi_applied) + float(np.mean(tau_xy))
    gdot_final = (sigma_final - tau_xy) / float(beta_s)
    # Reconstruct velocity u(y) on cell faces integrated to cell centers:
    u_faces = np.concatenate([[0.0], np.cumsum(gdot_final) * dy])
    u_centers = 0.5 * (u_faces[:-1] + u_faces[1:])
    mid_rate = 0.5 * (float(np.min(gdot_final)) + float(np.max(gdot_final)))
    band_frac = float(np.mean(gdot_final > mid_rate)) if (np.max(gdot_final) - np.min(gdot_final)) > 0.2 else 0.0
    return {
        "y": y,
        "shear_rate_profile": gdot_final,
        "velocity_profile": u_centers,
        "tau_xy_profile": tau_xy,
        "total_stress_plateau": sigma_final,
        "high_rate_band_fraction": band_frac,
    }


def solve_1d_vcm_wormlike_micelles(
    wi_applied: float = 2.6,
    cA_eq: float = 0.9,
    cB_eq: float = 1.4,
    xi_scission: float = 0.85,
    eps_short: float = 0.002,
    beta_s: float = 0.015,
    l_diff: float = 0.03,
    ny: int = 56,
    t_end: float = 45.0,
    dt: float = 0.015,
) -> dict:
    """Simplified two-species scission-recombination model of wormlike micelles after Vasquez, McKinley and Cook (2007), in 1-D plane Couette flow with Fickian species and stress diffusion."""
    if (
        not all(math.isfinite(v) for v in (wi_applied, cA_eq, cB_eq, xi_scission, eps_short, beta_s, l_diff, t_end, dt))
        or wi_applied < 0.0
        or cA_eq <= 0.0
        or cB_eq <= 0.0
        or xi_scission < 0.0
        or eps_short <= 0.0
        or beta_s <= 0.0
        or l_diff < 0.0
        or ny < 8
        or t_end <= 0.0
        or dt <= 0.0
    ):
        raise ValueError("Invalid parameters for solve_1d_vcm_wormlike_micelles.")

    dy = 1.0 / float(ny)
    y = (np.arange(ny, dtype=float) + 0.5) * dy
    # Equilibrium mass action cA_eq * nA_0 == 0.5 * cB_eq * nB_0^2 with nA_0 = 1.0:
    nB0 = math.sqrt(2.0 * cA_eq / cB_eq)
    pert_amp = min(0.03, 0.25 * nB0) if wi_applied > 0.0 else 0.0
    nA = np.ones(ny, dtype=float) - pert_amp * np.cos(math.pi * y)
    # Conserve total monomer M_0 = nA + 0.5 * nB exactly at t = 0:
    monomer_init = 1.0 + 0.5 * nB0
    nB = 2.0 * (monomer_init - nA)
    min_n = min(0.02, 0.2 * min(1.0, nB0))

    # Equilibrium conformations A_eq = nA * I, B_eq = 0.5 * nB * I (half-chain contour length),
    # so tau_p = A + 2*B - (nA + nB)*I == 0 identically at rest (Vasquez, McKinley & Cook 2007, Eqs. 44-45):
    A_xx = nA.copy()
    A_xy = np.zeros(ny, dtype=float)
    B_xx = 0.5 * nB.copy()
    B_xy = np.zeros(ny, dtype=float)

    n_steps = max(2, int(round(t_end / dt)))
    alpha_lap = float(dt) * ((float(l_diff) / dy) ** 2)

    for _ in range(n_steps):
        # Dimensionless polymeric shear stress tau_p,xy = A_xy + 2 B_xy:
        tau_p_xy = A_xy + 2.0 * B_xy
        sigma_tot = float(beta_s * wi_applied) + float(np.mean(tau_p_xy))
        gdot = (sigma_tot - tau_p_xy) / float(beta_s)

        # Flow-induced scission rate c_A(y) increases with stretch work gdot * A_xy / nA:
        stretch_work = np.maximum(0.0, gdot * A_xy / np.maximum(nA, 1e-12))
        cA = float(cA_eq) + float(xi_scission) * stretch_work

        # Species reaction A <-> 2B: safeguard increment dnA so nA >= min_n and nB >= min_n
        # while strictly conserving total monomer nA + 0.5 * nB to machine precision:
        reac_A = 0.5 * float(cB_eq) * (nB**2) - cA * nA
        dnA = np.clip(dt * reac_A, min_n - nA, 0.5 * (nB - min_n))
        nA = _solve_neumann_diffusion_1d(nA + dnA, alpha_lap)
        nB = _solve_neumann_diffusion_1d(nB - 2.0 * dnA, alpha_lap)

        # Upper-convected + scission/recombination conformation evolution for long (lam_A=1) and short (lam_B=eps_short) species.
        # Substituting gdot = (sigma_tot - A_xy - 2 B_xy)/beta_s exposes the stiff Couette relaxation rate nA/beta_s
        # so exponential integrating factors keep the step unconditionally stable even at small beta_s:
        sig_minus_2B = sigma_tot - 2.0 * B_xy
        r_A_xy = 1.0 + cA + nA / float(beta_s)
        e_A_xy = np.exp(-float(dt) * r_A_xy)
        phi_A_xy = (1.0 - e_A_xy) / r_A_xy
        A_xy_new = A_xy * e_A_xy + phi_A_xy * ((nA / float(beta_s)) * sig_minus_2B + float(cB_eq) * nB * B_xy)

        sigma_mid = float(beta_s * wi_applied) + float(np.mean(A_xy_new + 2.0 * B_xy))
        gdot_mid = (sigma_mid - (A_xy_new + 2.0 * B_xy)) / float(beta_s)
        r_A_xx = 1.0 + cA
        e_A_xx = np.exp(-float(dt) * r_A_xx)
        phi_A_xx = (1.0 - e_A_xx) / r_A_xx
        A_xx_new = A_xx * e_A_xx + phi_A_xx * (nA + 2.0 * gdot_mid * A_xy_new + float(cB_eq) * nB * B_xx)
        A_xy = _solve_neumann_diffusion_1d(A_xy_new, alpha_lap)
        A_xx = _solve_neumann_diffusion_1d(np.maximum(0.0, A_xx_new), alpha_lap)

        # Exact exponential integrating factor for stiff short-species relaxation + recombination + Couette coupling:
        sig_minus_A = sigma_mid - A_xy_new
        r_B_xy = (1.0 / float(eps_short)) + float(cB_eq) * nB + nB / float(beta_s)
        e_B_xy = np.exp(-float(dt) * r_B_xy)
        phi_B_xy = (1.0 - e_B_xy) / r_B_xy
        B_xy_new = B_xy * e_B_xy + phi_B_xy * ((0.5 * nB / float(beta_s)) * sig_minus_A + cA * A_xy_new)

        sigma_end = float(beta_s * wi_applied) + float(np.mean(A_xy_new + 2.0 * B_xy_new))
        gdot_end = (sigma_end - (A_xy_new + 2.0 * B_xy_new)) / float(beta_s)
        r_B_xx = (1.0 / float(eps_short)) + float(cB_eq) * nB
        e_B_xx = np.exp(-float(dt) * r_B_xx)
        phi_B_xx = (1.0 - e_B_xx) / r_B_xx
        B_xx_new = B_xx * e_B_xx + phi_B_xx * (0.5 * nB / float(eps_short) + 2.0 * gdot_end * B_xy_new + cA * A_xx_new)
        B_xy = _solve_neumann_diffusion_1d(B_xy_new, alpha_lap)
        B_xx = _solve_neumann_diffusion_1d(np.maximum(0.0, B_xx_new), alpha_lap)

    tau_p_xy = A_xy + 2.0 * B_xy
    sigma_final = float(beta_s * wi_applied) + float(np.mean(tau_p_xy))
    gdot_final = (sigma_final - tau_p_xy) / float(beta_s)
    u_faces = np.concatenate([[0.0], np.cumsum(gdot_final) * dy])
    u_centers = 0.5 * (u_faces[:-1] + u_faces[1:])
    return {
        "y": y,
        "nA": nA,
        "nB": nB,
        "monomer_total": float(np.mean(nA + 0.5 * nB)),
        "monomer_initial": monomer_init,
        "shear_rate": gdot_final,
        "velocity": u_centers,
        "total_shear_stress": sigma_final,
    }


def pakdel_mckinley_criterion(
    speed: np.ndarray | float,
    radius_of_curvature: np.ndarray | float,
    lam: float,
    tau_11: np.ndarray | float,
    eta0_shear_rate: np.ndarray | float,
    m_crit: float = 5.92,
) -> dict:
    """The dimensionless number M of the criterion of Pakdel and McKinley (1996) for elastic instability."""
    if not (math.isfinite(lam) and math.isfinite(m_crit)) or lam < 0.0 or m_crit <= 0.0:
        raise ValueError("Require finite lam >= 0 and m_crit > 0.")
    u_arr = np.asarray(speed, dtype=float)
    r_arr = np.asarray(radius_of_curvature, dtype=float)
    t11_arr = np.asarray(tau_11, dtype=float)
    vs_arr = np.asarray(eta0_shear_rate, dtype=float)
    if (
        not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(t11_arr)) and np.all(np.isfinite(vs_arr)))
        or np.any(np.isnan(r_arr))
        or np.any(r_arr <= 0.0)
    ):
        raise ValueError("Require finite speed/stress/rate and positive radius_of_curvature (may be +inf for straight streamlines).")
    u_abs = np.abs(u_arr)
    inv_rad = np.where(np.isinf(r_arr), 0.0, 1.0 / np.where(np.isinf(r_arr), 1.0, r_arr))
    t11 = np.maximum(t11_arr, 0.0)
    vs_abs = np.abs(vs_arr)
    stress_ratio = np.where(vs_abs > 1e-30, t11 / np.maximum(vs_abs, 1e-30), 0.0)
    m_val = np.sqrt(float(lam) * u_abs * inv_rad * stress_ratio)
    return {
        "M_pakdel": m_val,
        "exceeds_critical": m_val >= float(m_crit),
        "M_crit": float(m_crit),
    }
