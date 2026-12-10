"""Exact Bingham flow in a channel and a pipe, the Papanastasiou regularization, the augmented Lagrangian method in a square duct, and the Saramito model."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
from .constants_benchmarks import MOSOLOV_SQUARE_DUCT_BN_CRIT


def _dst1_1d(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """Discrete sine transform (DST-I) along `axis`, computed with an FFT of the odd extension."""
    n = arr.shape[axis]
    arr_sw = np.moveaxis(arr, axis, -1)
    m = 2 * (n + 1)
    ext = np.zeros(arr_sw.shape[:-1] + (m,), dtype=float)
    ext[..., 1 : n + 1] = arr_sw
    ext[..., n + 2 :] = -arr_sw[..., ::-1]
    spec = -0.5 * np.fft.fft(ext, axis=-1)[..., 1 : n + 1].imag
    return np.moveaxis(spec, -1, axis)


def _dst1_2d(field: np.ndarray) -> np.ndarray:
    """Two-dimensional discrete sine transform (DST-I)."""
    return _dst1_1d(_dst1_1d(field, axis=0), axis=1)


def _idst1_2d(spec: np.ndarray) -> np.ndarray:
    """Inverse of the two-dimensional discrete sine transform."""
    nx, ny = spec.shape
    scale = (2.0 / (nx + 1.0)) * (2.0 / (ny + 1.0))
    return scale * _dst1_2d(spec)


def buckingham_reiner_exact_1d(
    coord: np.ndarray,
    dpdz_neg: float = 2.0,
    H_or_R: float = 1.0,
    tau_y: float = 0.5,
    eta_p: float = 1.0,
    geometry: str = "planar",
) -> dict:
    """Exact velocity profile and flow rate of a Bingham fluid in a plane channel [-H, H] or a pipe [0, R]."""
    c = as_real_array(coord, "coord").ravel()
    dpdz_neg = as_real_float(dpdz_neg, "dpdz_neg")
    H_or_R = as_real_float(H_or_R, "H_or_R")
    tau_y = as_real_float(tau_y, "tau_y")
    eta_p = as_real_float(eta_p, "eta_p")
    if c.size == 0 or H_or_R <= 0.0 or eta_p <= 0.0 or tau_y < 0.0 or dpdz_neg < 0.0:
        raise ValueError("Require finite non-empty coord, H_or_R > 0, eta_p > 0, tau_y >= 0, and dpdz_neg >= 0.")
    if geometry not in ("planar", "pipe"):
        raise ValueError("geometry must be 'planar' or 'pipe'.")
    if geometry == "pipe" and np.any(c < -1e-12 * H_or_R):
        raise ValueError("Pipe radial coordinate must satisfy 0 <= r <= R.")

    G = dpdz_neg
    R = H_or_R
    r_abs = np.abs(c)
    if np.any(r_abs > R * (1.0 + 1e-12)):
        raise ValueError("Coordinate exceeds channel half-width / pipe radius.")

    if geometry == "planar":
        tau_w = G * R
        y_p = min(R, tau_y / G) if G > 0.0 else R
        if tau_w <= tau_y or G == 0.0:
            u = np.zeros_like(c)
            q_flux = 0.0
        else:
            y_eff = np.maximum(r_abs, y_p)
            u = (G / (2.0 * eta_p)) * (R**2 - y_eff**2) - (tau_y / eta_p) * (R - y_eff)
            xi = tau_y / tau_w
            q_flux = (2.0 * G * (R**3) / (3.0 * eta_p)) * (1.0 - 1.5 * xi + 0.5 * (xi**3))
        tau_prof = G * c
    else:
        tau_w = 0.5 * G * R
        y_p = min(R, (2.0 * tau_y) / G) if G > 0.0 else R
        if tau_w <= tau_y or G == 0.0:
            u = np.zeros_like(c)
            q_flux = 0.0
        else:
            r_eff = np.maximum(r_abs, y_p)
            u = (G / (4.0 * eta_p)) * (R**2 - r_eff**2) - (tau_y / eta_p) * (R - r_eff)
            xi = tau_y / tau_w
            q_flux = (math.pi * G * (R**4) / (8.0 * eta_p)) * (1.0 - (4.0 / 3.0) * xi + (1.0 / 3.0) * (xi**4))
        tau_prof = 0.5 * G * r_abs

    return {
        "coord": c,
        "velocity": u,
        "shear_stress": tau_prof,
        "plug_half_width": float(y_p),
        "flow_rate": float(q_flux),
        "is_yielded": r_abs > y_p + 1e-12 * R,
    }


def papanastasiou_1d_channel(
    y_grid: np.ndarray,
    dpdz_neg: float = 2.0,
    H_half: float = 1.0,
    tau_y: float = 0.5,
    eta_p: float = 1.0,
    m_reg: float = 100.0,
) -> dict:
    """Velocity profile of the Papanastasiou-regularized Bingham model in a plane channel, from a root solve at each point."""
    y = as_real_array(y_grid, "y_grid").ravel()
    dpdz_neg = as_real_float(dpdz_neg, "dpdz_neg")
    H_half = as_real_float(H_half, "H_half")
    tau_y = as_real_float(tau_y, "tau_y")
    eta_p = as_real_float(eta_p, "eta_p")
    m_reg = as_real_float(m_reg, "m_reg")
    if y.size == 0 or H_half <= 0.0 or eta_p <= 0.0 or tau_y < 0.0 or m_reg <= 0.0 or dpdz_neg < 0.0:
        raise ValueError("Invalid parameters for papanastasiou_1d_channel.")
    if np.any(np.abs(y) > H_half * (1.0 + 1e-12)):
        raise ValueError("Coordinate y exceeds channel half-width H_half.")

    tau_abs = dpdz_neg * np.abs(y)
    gdot = np.zeros_like(y)
    # Solve eta_p * g + tau_y * (1 - exp(-m * g)) == tau_abs via safeguarded Newton on each point:
    for idx, t_val in enumerate(tau_abs):
        if t_val <= 0.0:
            gdot[idx] = 0.0
            continue
        g = max(t_val / (eta_p + tau_y * m_reg), max(0.0, (t_val - tau_y) / eta_p))
        for _ in range(40):
            em = math.exp(-min(700.0, m_reg * g))
            f_val = eta_p * g + tau_y * (1.0 - em) - t_val
            df = eta_p + tau_y * m_reg * em
            step = f_val / df
            g = max(0.0, g - step)
            if abs(step) <= 1e-14 * (1.0 + g):
                break
        gdot[idx] = g

    # Integrate du/dy = -sign(y) * gdot(y) inward from walls y = +/- H_half using dense grid interpolation:
    y_dense = np.linspace(0.0, H_half, 401)
    tau_d = dpdz_neg * y_dense
    gd_dense = np.zeros_like(y_dense)
    for idx, t_val in enumerate(tau_d):
        if t_val <= 0.0:
            gd_dense[idx] = 0.0
            continue
        g = max(t_val / (eta_p + tau_y * m_reg), max(0.0, (t_val - tau_y) / eta_p))
        for _ in range(35):
            em = math.exp(-min(700.0, m_reg * g))
            g = max(0.0, g - (eta_p * g + tau_y * (1.0 - em) - t_val) / (eta_p + tau_y * m_reg * em))
        gd_dense[idx] = g
    # Cumulative integral from wall H_half inward:
    dy_d = y_dense[1] - y_dense[0]
    u_from_center = np.zeros_like(y_dense)
    u_from_center[:-1] = np.cumsum(0.5 * (gd_dense[:-1] + gd_dense[1:])[::-1])[::-1] * dy_d
    u_prof = np.interp(np.abs(y), y_dense, u_from_center)

    # Sub-yield creep rate at tau_w = 0.8 * tau_y (exact Bingham rate == 0.0):
    g_linear_08 = (0.8 * tau_y) / (eta_p + m_reg * tau_y) if tau_y > 0.0 else 0.0
    g_exact_08 = 0.0
    if tau_y > 0.0:
        t_sub = 0.8 * tau_y
        g_e = g_linear_08
        for _ in range(40):
            em = math.exp(-min(700.0, m_reg * g_e))
            step = (eta_p * g_e + tau_y * (1.0 - em) - t_sub) / (eta_p + tau_y * m_reg * em)
            g_e = max(0.0, g_e - step)
            if abs(step) <= 1e-14 * (1.0 + g_e):
                break
        g_exact_08 = g_e
    return {
        "y": y,
        "velocity": u_prof,
        "apparent_shear_rate": gdot,
        "subyield_creep_rate_at_0p8_tauy": float(g_exact_08),
        "subyield_linear_tangent_at_0p8_tauy": float(g_linear_08),
    }


def solve_2d_duct_bingham_admm(
    nx: int = 44,
    ny: int = 44,
    H_half: float = 1.0,
    dpdz_neg: float = 1.0,
    tau_y: float = 0.25,
    eta_p: float = 1.0,
    r_aug: float = 1.0,
    max_iter: int = 350,
    tol: float = 1e-7,
) -> dict:
    """Bingham flow in a square duct with the augmented Lagrangian method; the Poisson step uses the discrete sine transform."""
    nx = as_int_param(nx, "nx", minimum=8)
    ny = as_int_param(ny, "ny", minimum=8)
    max_iter = as_int_param(max_iter, "max_iter", minimum=1)
    H_half = as_real_float(H_half, "H_half")
    dpdz_neg = as_real_float(dpdz_neg, "dpdz_neg")
    tau_y = as_real_float(tau_y, "tau_y")
    eta_p = as_real_float(eta_p, "eta_p")
    r_aug = as_real_float(r_aug, "r_aug")
    tol = as_real_float(tol, "tol")
    if tol <= 0.0 or H_half <= 0.0 or eta_p <= 0.0 or tau_y < 0.0 or dpdz_neg < 0.0 or r_aug <= 0.0:
        raise ValueError("Invalid parameters for solve_2d_duct_bingham_admm.")

    # Interior nodal velocity u of shape (nx, ny) on [-H_half, +H_half]^2 with u = 0 on all 4 walls:
    hx = (2.0 * H_half) / (nx + 1.0)
    hy = (2.0 * H_half) / (ny + 1.0)
    x_nodes = -H_half + np.arange(1, nx + 1, dtype=float) * hx
    y_nodes = -H_half + np.arange(1, ny + 1, dtype=float) * hy

    # Cell-centered bilinear Q1 gradient (gx, gy) on the (nx + 1, ny + 1) elements:
    # Exact DST-I eigenvalues of -div_cell(grad_cell(u)) on interior nodes (p = 1..nx, q = 1..ny):
    th_x = math.pi * np.arange(1, nx + 1, dtype=float) / (nx + 1.0)
    th_y = math.pi * np.arange(1, ny + 1, dtype=float) / (ny + 1.0)
    sx2 = np.sin(0.5 * th_x) ** 2
    cx2 = np.cos(0.5 * th_x) ** 2
    sy2 = np.sin(0.5 * th_y) ** 2
    cy2 = np.cos(0.5 * th_y) ** 2
    eig_lap = (4.0 / (hx**2)) * (sx2[:, None] * cy2[None, :]) + (4.0 / (hy**2)) * (cx2[:, None] * sy2[None, :])
    denom_spec = (eta_p + r_aug) * eig_lap

    def _grad_cell(u_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_pad = np.pad(u_in, 1, mode="constant", constant_values=0.0)
        gx = 0.5 * ((u_pad[1:, :-1] + u_pad[1:, 1:]) - (u_pad[:-1, :-1] + u_pad[:-1, 1:])) / hx
        gy = 0.5 * ((u_pad[:-1, 1:] + u_pad[1:, 1:]) - (u_pad[:-1, :-1] + u_pad[1:, :-1])) / hy
        return gx, gy

    def _neg_div_adj(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        # Exact algebraic transpose grad_cell^T so grad_cell^T(grad_cell(u)) == -Lap_Q1(u) to 1e-16
        tx = 0.5 * ((px[:-1, :-1] + px[:-1, 1:]) - (px[1:, :-1] + px[1:, 1:])) / hx
        ty = 0.5 * ((py[:-1, :-1] + py[1:, :-1]) - (py[:-1, 1:] + py[1:, 1:])) / hy
        return tx + ty

    u = np.zeros((nx, ny), dtype=float)
    dx = np.zeros((nx + 1, ny + 1), dtype=float)
    dy = np.zeros((nx + 1, ny + 1), dtype=float)
    lam_x = np.zeros_like(dx)
    lam_y = np.zeros_like(dy)

    f_source = np.full((nx, ny), dpdz_neg, dtype=float)
    # Dimensionally consistent stopping tolerances:
    # primal residual p_res = rms(grad u - d) has dimensions of shear rate [1/s];
    # dual residual d_res = r_aug * rms(d^{k+1} - d^k) has dimensions of stress [Pa].
    rate_scale = (abs(dpdz_neg) * H_half / eta_p) if dpdz_neg != 0.0 else 1.0
    stress_scale = eta_p * rate_scale
    tol_primal = tol * rate_scale
    tol_dual = tol * stress_scale
    s_floor = 1e-30 * max(stress_scale, tau_y, 1.0)
    primal_hist: list[float] = []
    dual_hist: list[float] = []

    for _ in range(max_iter):
        # 1. Exact O(N^2 log N) spectral velocity update: (eta_p + r)*(-Lap u) = dpdz_neg - grad^T(lam - r*d)
        rhs = f_source - _neg_div_adj(lam_x - r_aug * dx, lam_y - r_aug * dy)
        u = _idst1_2d(_dst1_2d(rhs) / denom_spec)
        u = np.maximum(u, 0.0) if dpdz_neg >= 0.0 else u

        # 2. Pointwise isotropic Euclidean soft-thresholding shrinkage with Boyd over-relaxation (alpha = 1.5):
        gx, gy = _grad_cell(u)
        gx_rel = 1.5 * gx - 0.5 * dx
        gy_rel = 1.5 * gy - 0.5 * dy
        sx = lam_x + r_aug * gx_rel
        sy = lam_y + r_aug * gy_rel
        s_norm = np.hypot(sx, sy)
        shrink = np.maximum(0.0, 1.0 - tau_y / np.maximum(s_norm, s_floor)) / r_aug
        dx_new = shrink * sx
        dy_new = shrink * sy

        # 3. Consistent over-relaxed dual multiplier update:
        rx = gx - dx_new
        ry = gy - dy_new
        lam_x = lam_x + r_aug * (gx_rel - dx_new)
        lam_y = lam_y + r_aug * (gy_rel - dy_new)

        p_res = float(math.sqrt(np.mean(rx**2 + ry**2)))
        d_res = float(r_aug * math.sqrt(np.mean((dx_new - dx) ** 2 + (dy_new - dy) ** 2)))
        dx, dy = dx_new, dy_new
        primal_hist.append(p_res)
        dual_hist.append(d_res)
        if p_res < tol_primal and d_res < tol_dual:
            break

    raw_d = np.hypot(dx, dy)
    d_thresh = (rate_scale if dpdz_neg != 0.0 else 0.0) * max(tol * 10.0, 1e-8) if tau_y > 0.0 else 0.0
    d_mag = np.where(raw_d <= d_thresh, 0.0, raw_d)
    # Integrate velocity over [-H, H]^2 using exact bilinear element average:
    u_pad = np.pad(u, 1, mode="constant", constant_values=0.0)
    u_cell = 0.25 * (u_pad[:-1, :-1] + u_pad[1:, :-1] + u_pad[:-1, 1:] + u_pad[1:, 1:])
    q_flow = float(np.sum(u_cell) * hx * hy)
    bn = 0.0 if tau_y == 0.0 else (float(tau_y / (dpdz_neg * H_half)) if dpdz_neg > 0.0 else math.inf)

    return {
        "x": x_nodes,
        "y": y_nodes,
        "u": u,
        "d_mag": d_mag,
        "unyielded_mask": d_mag == 0.0,
        "unyielded_area_fraction": float(np.mean(d_mag == 0.0)),
        "flow_rate": q_flow,
        "bingham_number": bn,
        "mosolov_bn_crit": MOSOLOV_SQUARE_DUCT_BN_CRIT,
        "primal_res_hist": np.array(primal_hist),
        "dual_res_hist": np.array(dual_hist),
    }


def solve_saramito_evp_1d(
    t_grid: np.ndarray,
    forcing_fn: Callable[[float], float],
    G0: float = 100.0,
    tau_y: float = 15.0,
    eta_p: float = 5.0,
    eta_s: float = 0.5,
    mode: str = "stress_controlled",
) -> dict:
    """The elastoviscoplastic model of Saramito (2007) in homogeneous shear, with imposed stress or imposed rate."""
    t = as_real_array(t_grid, "t_grid").ravel()
    G0 = as_real_float(G0, "G0")
    tau_y = as_real_float(tau_y, "tau_y")
    eta_p = as_real_float(eta_p, "eta_p")
    eta_s = as_real_float(eta_s, "eta_s")
    if mode not in ("stress_controlled", "rate_controlled"):
        raise ValueError("mode must be 'stress_controlled' or 'rate_controlled'.")
    if (
        t.size < 2
        or np.any(np.diff(t) <= 0.0)
        or G0 <= 0.0
        or tau_y < 0.0
        or eta_p <= 0.0
        or eta_s < 0.0
        or (mode == "stress_controlled" and eta_s <= 0.0)
    ):
        raise ValueError("Require finite increasing t_grid, G0 > 0, eta_p > 0, tau_y >= 0, and eta_s > 0 (or >= 0 in rate_controlled).")

    lam = eta_p / G0
    stress_ref = max(tau_y, G0, 1e-300)
    tau_xx = 0.0
    tau_xy = 0.0
    strain = 0.0

    stress_tot = np.zeros_like(t)
    tau_p_hist = np.zeros_like(t)
    gdot_hist = np.zeros_like(t)
    strain_hist = np.zeros_like(t)
    yielded = np.zeros(t.size, dtype=bool)

    def _von_mises_3d(txx: float, txy: float) -> float:
        # 3-D deviatoric von Mises norm (Saramito 2007): tau_d = tau - (tr tau / 3) I
        # With tau_yy = tau_zz = 0, ||tau_d||_II = sqrt(0.5 * tau_d : tau_d) = sqrt(txx^2 / 3 + txy^2).
        return math.sqrt((1.0 / 3.0) * txx * txx + txy * txy)

    def _eval_forcing(t_eval: float) -> float:
        return as_real_float(forcing_fn(t_eval), "forcing_fn(t)")

    for k in range(t.size):
        tk = float(t[k])
        f_in = _eval_forcing(tk)
        gdot_cur = (f_in - tau_xy) / eta_s if mode == "stress_controlled" else f_in
        sig_cur = f_in if mode == "stress_controlled" else tau_xy + eta_s * gdot_cur
        vm = _von_mises_3d(tau_xx, tau_xy)
        stress_tot[k] = sig_cur
        tau_p_hist[k] = tau_xy
        gdot_hist[k] = gdot_cur
        strain_hist[k] = strain
        yielded[k] = vm > tau_y + 1e-12 * stress_ref

        if k == t.size - 1:
            break
        dt_tot = float(t[k + 1] - t[k])

        def _rhs(txx: float, txy: float, t_eval: float) -> tuple[float, float, float]:
            fin = _eval_forcing(t_eval)
            gd = (fin - txy) / eta_s if mode == "stress_controlled" else fin
            tnorm = _von_mises_3d(txx, txy)
            # Scale-invariant plastic yield factor: exactly 0 for tnorm <= tau_y, (tnorm - tau_y)/tnorm > 0 above yield:
            y_fac = ((tnorm - tau_y) / tnorm) if tnorm > tau_y and tnorm > 0.0 else 0.0
            d_txx = 2.0 * gd * txy - (y_fac / lam) * txx
            d_txy = G0 * gd - (y_fac / lam) * txy
            return d_txx, d_txy, gd

        # Sub-step explicit RK2 whenever dt_tot approaches the explicit RK2 stability boundary (dt * rate > 1.6):
        stiff_rate = (G0 / eta_s if mode == "stress_controlled" else 0.0) + (1.0 / lam)
        n_sub = int(math.ceil(dt_tot * stiff_rate / 0.8)) if dt_tot * stiff_rate > 1.6 else 1
        h_sub = dt_tot / float(n_sub)
        for s_i in range(n_sub):
            ts = tk + s_i * h_sub
            k1_xx, k1_xy, _ = _rhs(tau_xx, tau_xy, ts)
            k2_xx, k2_xy, g2 = _rhs(tau_xx + 0.5 * h_sub * k1_xx, tau_xy + 0.5 * h_sub * k1_xy, ts + 0.5 * h_sub)
            tau_xx += h_sub * k2_xx
            tau_xy += h_sub * k2_xy
            strain += h_sub * g2

    return {
        "t": t,
        "stress": stress_tot,
        "tau_p": tau_p_hist,
        "shear_rate": gdot_hist,
        "strain": strain_hist,
        "yielded_mask": yielded,
    }
