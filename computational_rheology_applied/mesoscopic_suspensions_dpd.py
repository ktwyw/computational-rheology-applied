"""Lees-Edwards boundaries, dissipative particle dynamics in shear, the Wyart-Cates model of shear thickening, and a frictional particle simulation."""

from __future__ import annotations

import math

import numpy as np


def lees_edwards_minimum_image(
    pos_i: np.ndarray,
    pos_j: np.ndarray,
    vel_i: np.ndarray,
    vel_j: np.ndarray,
    box_L: float,
    shear_rate: float,
    strain_gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-image displacement r_ij and relative velocity v_ij with the boundary conditions of Lees and Edwards (1972)."""
    if not (math.isfinite(box_L) and math.isfinite(shear_rate) and math.isfinite(strain_gamma)) or box_L <= 0.0:
        raise ValueError("Simulation box_L must be finite and > 0.")
    L = float(box_L)
    rij = np.asarray(pos_i, dtype=float) - np.asarray(pos_j, dtype=float)
    vij = np.asarray(vel_i, dtype=float) - np.asarray(vel_j, dtype=float)

    # Number of vertical periodic box crossings cy = round(dy / L):
    cy = np.round(rij[..., 1] / L)
    rij_le = rij.copy()
    vij_le = vij.copy()
    rij_le[..., 1] -= cy * L
    # Top/bottom image bricks are shifted horizontally by strain_gamma * L and move at shear_rate * L
    dx_shift = (float(strain_gamma) * L) % L
    rij_le[..., 0] -= cy * dx_shift
    rij_le[..., 0] -= np.round(rij_le[..., 0] / L) * L
    vij_le[..., 0] -= cy * float(shear_rate) * L
    return rij_le, vij_le


def simulate_dpd_shear_2d(
    n_particles: int = 100,
    box_L: float = 7.0,
    shear_rate: float = 0.6,
    a_rep: float = 15.0,
    gamma_diss: float = 4.5,
    kT_target: float = 1.0,
    dt: float = 0.02,
    n_steps: int = 240,
    unshifted_langevin_bug: bool = False,
    seed: int = 42,
) -> dict:
    """Dissipative particle dynamics (Espanol and Warren, 1995) in two dimensions in steady shear with Lees-Edwards boundaries."""
    if (
        n_particles < 16
        or not all(math.isfinite(v) for v in (box_L, shear_rate, a_rep, gamma_diss, kT_target, dt))
        or box_L <= 1.5
        or dt <= 0.0
        or n_steps < 10
        or gamma_diss < 0.0
        or kT_target <= 0.0
    ):
        raise ValueError("Invalid parameters for simulate_dpd_shear_2d.")

    rng = np.random.default_rng(seed)
    L = float(box_L)
    sigma_dpd = math.sqrt(2.0 * float(gamma_diss) * float(kT_target))
    r_cut = 1.0

    # Initialize positions on a jittered lattice and linear shear velocity profile vx = shear_rate * (y - L/2):
    n_side = int(math.ceil(math.sqrt(n_particles)))
    gx, gy = np.meshgrid(
        np.linspace(0.5 * L / n_side, L - 0.5 * L / n_side, n_side),
        np.linspace(0.5 * L / n_side, L - 0.5 * L / n_side, n_side),
    )
    pos = np.column_stack([gx.ravel(), gy.ravel()])[:n_particles] + rng.uniform(-0.08, 0.08, size=(n_particles, 2))
    pos = pos % L

    v_pec = rng.normal(0.0, math.sqrt(kT_target), size=(n_particles, 2))
    v_pec -= np.mean(v_pec, axis=0, keepdims=True)
    vel = v_pec.copy()
    vel[:, 0] += float(shear_rate) * (pos[:, 1] - 0.5 * L)

    def _compute_forces(p_arr: np.ndarray, v_arr: np.ndarray, gamma_st: float) -> tuple[np.ndarray, float]:
        # Vectorized all-pairs Lees-Edwards minimum image:
        dp = p_arr[:, None, :] - p_arr[None, :, :]
        dv = v_arr[:, None, :] - v_arr[None, :, :]
        cy = np.round(dp[:, :, 1] / L)
        dp[:, :, 1] -= cy * L
        dx_s = (gamma_st * L) % L
        dp[:, :, 0] -= cy * dx_s
        dp[:, :, 0] -= np.round(dp[:, :, 0] / L) * L
        dv[:, :, 0] -= cy * float(shear_rate) * L

        r = np.linalg.norm(dp, axis=2)
        mask = (r > 1e-12) & (r < r_cut)
        inv_r = np.where(mask, 1.0 / np.maximum(r, 1e-12), 0.0)
        e_hat = dp * inv_r[:, :, None]
        w_r = np.where(mask, 1.0 - r / r_cut, 0.0)

        # Conservative + pairwise dissipative + symmetric random matrix zeta_ij == zeta_ji:
        f_cons = float(a_rep) * w_r[:, :, None] * e_hat
        if unshifted_langevin_bug:
            # drag on each particle, -gamma * v_i damped toward laboratory rest
            f_tot = (
                np.sum(f_cons, axis=1)
                - float(gamma_diss) * v_arr
                + rng.normal(0.0, sigma_dpd / math.sqrt(dt), size=v_arr.shape)
            )
            vir_pair_xy = -float(np.sum(np.triu(mask, 1) * dp[:, :, 1] * f_cons[:, :, 0])) / (L * L)
            return f_tot, vir_pair_xy

        rdotv = np.sum(e_hat * dv, axis=2)
        f_diss = -float(gamma_diss) * (w_r**2)[:, :, None] * rdotv[:, :, None] * e_hat
        z_raw = rng.normal(0.0, 1.0, size=(n_particles, n_particles))
        zeta_sym = np.triu(z_raw, 1)
        zeta_sym = zeta_sym + zeta_sym.T
        f_rand = (sigma_dpd / math.sqrt(dt)) * w_r[:, :, None] * zeta_sym[:, :, None] * e_hat

        f_det = f_cons + f_diss
        f_pair = f_det + f_rand
        f_tot = np.sum(f_pair, axis=1)
        # Signed deterministic pair Irving-Kirkwood virial -(1/V) sum_{i<j} r_ij,y * (F_cons + F_diss)_ij,x
        # (omitting zero-mean O(dt^-1/2) random force noise; kinetic peculiar stress is added at full-step vel):
        vir_pair_xy = -float(np.sum(np.triu(mask, 1) * dp[:, :, 1] * f_det[:, :, 0])) / (L * L)
        return f_tot, vir_pair_xy

    strain = 0.0
    forces, vir_xy = _compute_forces(pos, vel, strain)
    temp_samples: list[float] = []
    stress_samples: list[float] = []
    n_bins = 8
    bin_vel_x = np.zeros(n_bins, dtype=float)
    bin_cnt = np.zeros(n_bins, dtype=float)

    for step in range(n_steps):
        vel_half = vel + 0.5 * dt * forces
        pos_new = pos + dt * vel_half
        strain += float(shear_rate) * dt

        # Apply Lees-Edwards particle wrap across top/bottom y-boundaries:
        wrap_y = np.floor(pos_new[:, 1] / L)
        pos_new[:, 1] -= wrap_y * L
        pos_new[:, 0] -= wrap_y * ((strain * L) % L)
        pos_new[:, 0] = pos_new[:, 0] % L
        vel_half[:, 0] -= wrap_y * float(shear_rate) * L

        pos = pos_new
        forces, vir_xy = _compute_forces(pos, vel_half, strain)
        vel = vel_half + 0.5 * dt * forces

        if step >= n_steps // 3:
            pec_x = vel[:, 0] - float(shear_rate) * (pos[:, 1] - 0.5 * L)
            pec_y = vel[:, 1]
            # 2 degrees of freedom per particle (minus 2 COM modes):
            kT_inst = float(np.sum(pec_x**2 + pec_y**2)) / (2.0 * (n_particles - 1))
            temp_samples.append(kT_inst)
            kin_xy = -float(np.sum(pec_x * pec_y)) / (L * L)
            stress_samples.append(vir_xy + kin_xy)
            b_idx = np.clip((pos[:, 1] / L * n_bins).astype(int), 0, n_bins - 1)
            for bi in range(n_bins):
                m_b = b_idx == bi
                bin_vel_x[bi] += float(np.sum(vel[m_b, 0]))
                bin_cnt[bi] += float(np.sum(m_b))

    y_bins = (np.arange(n_bins) + 0.5) * (L / n_bins)
    vx_prof = bin_vel_x / np.maximum(bin_cnt, 1.0)
    # Total peculiar momentum norm (conserved to ~1e-14 in dissipative particle dynamics):
    pec_final = vel.copy()
    pec_final[:, 0] -= float(shear_rate) * (pos[:, 1] - 0.5 * L)
    mom_drift = float(np.linalg.norm(np.sum(pec_final, axis=0)))
    mean_stress = float(np.mean(stress_samples))
    eta_eff = mean_stress / float(shear_rate) if abs(float(shear_rate)) > 1e-12 else 0.0

    return {
        "y_bins": y_bins,
        "velocity_profile_x": vx_prof,
        "expected_linear_vx": float(shear_rate) * (y_bins - 0.5 * L),
        "kinetic_temperature_mean": float(np.mean(temp_samples)),
        "momentum_drift_norm": mom_drift,
        "shear_viscosity": eta_eff,
    }


def wyart_cates_dst_flow_curve(
    stresses: np.ndarray,
    phi: float = 0.54,
    phi_0: float = 0.64,
    phi_m: float = 0.55,
    tau_star: float = 18.0,
    eta_f: float = 0.01,
) -> dict:
    """Flow curve of the model of Wyart and Cates (2014) for shear thickening."""
    tau = np.asarray(stresses, dtype=float).ravel()
    if (
        tau.size < 2
        or not np.all(np.isfinite(tau))
        or np.any(tau <= 0.0)
        or not all(math.isfinite(v) for v in (phi, phi_0, phi_m, tau_star, eta_f))
        or not (0.0 < phi < phi_0)
        or phi_m <= 0.0
        or phi_m >= phi_0
        or tau_star <= 0.0
        or eta_f <= 0.0
    ):
        raise ValueError("Invalid parameters for wyart_cates_dst_flow_curve.")

    f_frac = np.exp(-float(tau_star) / tau)
    phi_j = f_frac * float(phi_m) + (1.0 - f_frac) * float(phi_0)
    jammed = phi >= phi_j - 1e-9
    eta = np.where(jammed, math.inf, float(eta_f) * ((1.0 - phi / phi_j) ** -2.0))
    gdot = np.where(jammed, 0.0, tau / eta)
    # S-shaped DST occurs whenever d(gdot)/d(tau) < 0 along increasing stress:
    order = np.argsort(tau)
    gdot_sorted = gdot[order]
    finite_gd = gdot_sorted[np.isfinite(gdot_sorted)]
    is_dst = bool(np.any(np.diff(gdot_sorted) < -1e-12)) if finite_gd.size >= 2 else False
    return {
        "stress": tau,
        "shear_rate": gdot,
        "viscosity": eta,
        "frictional_fraction": f_frac,
        "jamming_fraction": phi_j,
        "is_s_shaped_dst": is_dst,
    }


def simulate_frictional_suspension_2d(
    shear_rates: np.ndarray,
    phi: float = 0.80,
    mu_friction: float = 1.0,
    tau_repulsive: float = 8.0,
    n_particles: int = 36,
    n_steps: int = 240,
    seed: int = 42,
) -> dict:
    """Two-dimensional simulation of a dense bidisperse suspension with pairwise squeeze lubrication and Critical Load Model Coulomb friction (Seto, Mari, Morris and Denn, 2013; Mari et al., 2014).

    Solves the linear 2N x 2N overdamped Stokes + lubrication resistance problem at each step and
    evaluates the signed Irving-Kirkwood virial stress using the identical pairwise forces that
    drive particle motion (2-D bidisperse random close packing is near phi_0 ~ 0.84, frictional
    jamming near phi_m ~ 0.77).
    """
    rates = np.asarray(shear_rates, dtype=float).ravel()
    if (
        rates.size < 1
        or not np.all(np.isfinite(rates))
        or np.any(rates <= 0.0)
        or not all(math.isfinite(v) for v in (phi, mu_friction, tau_repulsive))
        or not (0.20 <= phi <= 0.84)
        or mu_friction < 0.0
        or tau_repulsive < 0.0
        or n_particles < 12
        or n_steps < 20
    ):
        raise ValueError("Invalid parameters for simulate_frictional_suspension_2d.")

    rng = np.random.default_rng(seed)
    # Bidisperse radii (1.0 and 1.4) prevent hexagonal crystallization in 2-D:
    n_half = n_particles // 2
    radii = np.concatenate([np.ones(n_half), np.full(n_particles - n_half, 1.4)])
    area_p = float(np.sum(math.pi * (radii**2)))
    L = math.sqrt(area_p / float(phi))
    r_sum = radii[:, None] + radii[None, :]
    a_eff_mat = (radii[:, None] * radii[None, :]) / r_sum

    # Initialize on a jittered lattice and relax initial overlaps:
    n_side = int(math.ceil(math.sqrt(n_particles)))
    gx, gy = np.meshgrid(
        np.linspace(0.5 * L / n_side, L - 0.5 * L / n_side, n_side),
        np.linspace(0.5 * L / n_side, L - 0.5 * L / n_side, n_side),
    )
    pos0 = (
        np.column_stack([gx.ravel(), gy.ravel()])[:n_particles] + rng.uniform(-0.12, 0.12, size=(n_particles, 2))
    ) % L
    for _ in range(300):
        dp = pos0[:, None, :] - pos0[None, :, :]
        dp -= np.round(dp / L) * L
        dist = np.linalg.norm(dp, axis=2)
        ov = r_sum - dist
        mask = (dist > 1e-12) & (ov > 0.0)
        n_hat = np.where(mask[:, :, None], dp / np.maximum(dist[:, :, None], 1e-12), 0.0)
        pos0 = (pos0 + 0.25 * np.sum(np.where(mask[:, :, None], ov[:, :, None] * n_hat, 0.0), axis=1)) % L

    eta_0 = 1.0
    # Critical normal load F_CL proportional to tau_repulsive * a_mean^2:
    f_rep0 = float(tau_repulsive) * 6.0
    zeta_t = 6.0 * math.pi * eta_0 * radii
    zeta_r = 8.0 * math.pi * eta_0 * (radii**3)
    tri = np.triu(np.ones((n_particles, n_particles), dtype=bool), 1)
    idx_n = np.arange(n_particles)
    I2 = np.eye(2, dtype=float)[None, :, :]

    visc_rel = np.zeros_like(rates)
    n1_arr = np.zeros_like(rates)
    fric_frac = np.zeros_like(rates)

    # Fixed strain increment dgamma = gdot * dt with rate-proportional hard-sphere stiffness k_n ~ eta_0 * gdot
    # ensures exact Newtonian rate-invariance in the frictionless (mu = 0) limit:
    dgamma = 0.006
    n_run = max(int(n_steps), 200)
    n_stat = max(1, n_run // 2)

    for r_idx, gdot in enumerate(rates):
        gdot_f = float(gdot)
        pos = pos0.copy()
        strain = 0.0
        dt = dgamma / gdot_f
        k_n = 750.0 * eta_0 * gdot_f
        k_t = 600.0 * eta_0 * gdot_f
        xi_tan = np.zeros((n_particles, n_particles), dtype=float)

        stress_xy_acc = 0.0
        n1_acc = 0.0
        f_cnt_acc = 0.0
        tot_cnt_acc = 0.0

        for step in range(n_run):
            vel_aff = np.zeros_like(pos)
            vel_aff[:, 0] = gdot_f * (pos[:, 1] - 0.5 * L)

            dp = pos[:, None, :] - pos[None, :, :]
            cy = np.round(dp[:, :, 1] / L)
            dp[:, :, 1] -= cy * L
            dp[:, :, 0] -= cy * ((strain * L) % L)
            dp[:, :, 0] -= np.round(dp[:, :, 0] / L) * L
            dist = np.linalg.norm(dp, axis=2)

            inv_d = np.where(dist > 1e-12, 1.0 / np.maximum(dist, 1e-12), 0.0)
            n_hat = dp * inv_d[:, :, None]
            t_hat = np.stack([-n_hat[:, :, 1], n_hat[:, :, 0]], axis=2)
            gap = dist - r_sum

            # 1. Normal elastic contact and Critical Load Model Coulomb tangential friction:
            c_mask = (dist > 1e-12) & (gap < 0.0)
            f_norm = np.where(c_mask, k_n * (-gap), 0.0)
            fric_on = c_mask & (f_norm > f_rep0)
            xi_tan = np.where(fric_on, xi_tan, 0.0)
            max_ft = float(mu_friction) * np.where(fric_on, f_norm, 0.0)
            f_tan = np.clip(-k_t * xi_tan, -max_ft, max_ft)
            xi_tan = np.where((k_t > 0.0) & fric_on, -f_tan / k_t, 0.0)

            F_cont_pair = f_norm[:, :, None] * n_hat + f_tan[:, :, None] * t_hat
            F_cont_net = np.sum(F_cont_pair, axis=1)
            T_cont_net = -radii * np.sum(f_tan, axis=1)

            # 2. Exact overdamped Stokes + pairwise squeeze lubrication linear resistance solve:
            lub_mask = (dist > 1e-12) & (gap < 0.3 * r_sum)
            h_eff = np.maximum(gap, 0.02 * a_eff_mat)
            r_lub = np.where(lub_mask, 3.0 * math.pi * eta_0 * (a_eff_mat**2) / h_eff, 0.0)

            dv_aff = vel_aff[:, None, :] - vel_aff[None, :, :]
            dv_aff[:, :, 0] -= cy * gdot_f * L
            vn_aff = np.sum(dv_aff * n_hat, axis=2)
            F_lub_aff_pair = (-r_lub * vn_aff)[:, :, None] * n_hat
            rhs_v = (F_cont_net + np.sum(F_lub_aff_pair, axis=1)).ravel()

            nn = n_hat[:, :, :, None] * n_hat[:, :, None, :]
            R_blocks = -r_lub[:, :, None, None] * nn
            R_blocks[idx_n, idx_n] = np.sum(r_lub[:, :, None, None] * nn, axis=1) + zeta_t[:, None, None] * I2
            R_mat = R_blocks.transpose(0, 2, 1, 3).reshape(2 * n_particles, 2 * n_particles)

            v_pec = np.linalg.solve(R_mat, rhs_v).reshape(n_particles, 2)
            vel = vel_aff + v_pec
            omega = -0.5 * gdot_f + T_cont_net / zeta_r

            # Identical pairwise total force (contact + lubrication) used in dynamics and Irving-Kirkwood stress:
            dv_tot = vel[:, None, :] - vel[None, :, :]
            dv_tot[:, :, 0] -= cy * gdot_f * L
            vn_tot = np.sum(dv_tot * n_hat, axis=2)
            F_pair = F_cont_pair + (-r_lub * vn_tot)[:, :, None] * n_hat

            vt_surf = np.sum(dv_tot * t_hat, axis=2) - (radii[:, None] * omega[:, None] + radii[None, :] * omega[None, :])
            xi_tan = np.where(fric_on, xi_tan + vt_surf * dt, 0.0)

            pos = pos + dt * vel
            strain += dgamma
            wrap_y = np.floor(pos[:, 1] / L)
            pos[:, 1] -= wrap_y * L
            pos[:, 0] = (pos[:, 0] - wrap_y * ((strain * L) % L)) % L

            if step >= n_run - n_stat:
                # Signed Irving-Kirkwood virial stress + 2-D Einstein single-particle background (1 + 2 * phi):
                s_xx = -float(np.sum(tri * dp[:, :, 0] * F_pair[:, :, 0])) / (L * L)
                s_yy = -float(np.sum(tri * dp[:, :, 1] * F_pair[:, :, 1])) / (L * L)
                s_xy = -float(np.sum(tri * dp[:, :, 1] * F_pair[:, :, 0])) / (L * L)
                stress_xy_acc += eta_0 * gdot_f * (1.0 + 2.0 * phi) + s_xy
                n1_acc += s_xx - s_yy
                f_cnt_acc += float(np.sum(tri & fric_on))
                tot_cnt_acc += float(np.sum(tri & c_mask))

        visc_rel[r_idx] = (stress_xy_acc / n_stat) / (eta_0 * gdot_f)
        n1_arr[r_idx] = n1_acc / n_stat
        fric_frac[r_idx] = f_cnt_acc / max(tot_cnt_acc, 1.0)

    return {
        "shear_rates": rates,
        "viscosity_rel": visc_rel,
        "N1": n1_arr,
        "frictional_contact_fraction": fric_frac,
        "dst_jump_ratio": float(np.max(visc_rel) / max(float(np.min(visc_rel)), 1e-12)),
    }
