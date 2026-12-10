"""Regression tests locking down every scientific, numerical, and input-validation fix from the v1.3.0 audit."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from computational_rheology_applied import (
    brownian_chains,
    constants_benchmarks,
    entangled_tubes,
    mesoscopic_suspensions_dpd,
    microrheology_rheoml,
    shear_banding_instabilities,
    tensors_kinematics,
    viscoelastic_fvm_2d,
    viscoplastic_admm,
)


def test_c1_nonsquare_cavity_and_dct2_poisson_neumann():
    """C1: _dct2_poisson_neumann_2d and solve_2d_viscoelastic_cavity must support nx != ny."""
    nx, ny = 16, 22
    hx, hy = 1.0 / nx, 1.0 / ny
    x = (np.arange(nx) + 0.5) * hx
    y = (np.arange(ny) + 0.5) * hy
    p_true = np.cos(math.pi * x)[:, None] * np.cos(2.0 * math.pi * y)[None, :]
    p_true -= float(np.mean(p_true))
    eig_x = (4.0 / (hx**2)) * (math.sin(math.pi / (2.0 * nx)) ** 2)
    eig_y = (4.0 / (hy**2)) * (math.sin(2.0 * math.pi / (2.0 * ny)) ** 2)
    rhs = (eig_x + eig_y) * p_true
    p_rec = viscoelastic_fvm_2d._dct2_poisson_neumann_2d(rhs, hx, hy)
    np.testing.assert_allclose(p_rec, p_true, atol=1e-12, rtol=1e-12)

    cav = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=14, ny=18, wi=0.4, n_steps=20, dt=0.005)
    assert cav["p"].shape == (14, 18)
    assert np.all(np.isfinite(cav["p"]))
    assert cav["detC_min"] > 0.0


def test_c2_log_conformation_psi_native_rotational_equivariance():
    """C2: Rotated high-stretch Pom-Pom, Oldroyd-B, and Rolie-Poly must never fail with exp->eigh(C) crash."""
    th = 0.7
    R2 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    Psi_hi = R2 @ np.diag([20.0, -20.0]) @ R2.T
    dec = tensors_kinematics.log_conformation_decompose_psi(Psi_hi, np.zeros((2, 2)))
    assert np.all(np.isfinite(dec["dPsi_dt_kinematic"]))

    R3 = np.array(
        [
            [math.cos(th), -math.sin(th), 0.0],
            [math.sin(th), math.cos(th), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    L_axis = np.diag([3.0, -1.5, -1.5])
    L_rot = R3 @ L_axis @ R3.T
    t = np.linspace(0.0, 8.0, 161)

    pp_axis = entangled_tubes.solve_pom_pom_melt(lambda _t: L_axis, t, G0=1.0, tau_b=3.0, tau_s=0.8, q_arms=5)
    pp_rot = entangled_tubes.solve_pom_pom_melt(lambda _t: L_rot, t, G0=1.0, tau_b=3.0, tau_s=0.8, q_arms=5)
    np.testing.assert_allclose(pp_rot["lambda_stretch"], pp_axis["lambda_stretch"], rtol=1e-8)
    np.testing.assert_allclose(pp_rot["S_orientation"][-1], R3 @ pp_axis["S_orientation"][-1] @ R3.T, atol=1e-8)

    ob_axis = tensors_kinematics.integrate_homogeneous_constitutive(
        lambda _t: L_axis, np.linspace(0.0, 6.0, 121), lam=3.0, eta_p=1.0, model="oldroyd_b", formulation="log_psi"
    )
    ob_rot = tensors_kinematics.integrate_homogeneous_constitutive(
        lambda _t: L_rot, np.linspace(0.0, 6.0, 121), lam=3.0, eta_p=1.0, model="oldroyd_b", formulation="log_psi"
    )
    assert not ob_rot["blew_up"]
    np.testing.assert_allclose(ob_rot["tau_p_hist"][-1], R3 @ ob_axis["tau_p_hist"][-1] @ R3.T, rtol=1e-6)


def test_c3_h7_fenep_stiffness_product_rule_and_small_dt():
    """C3 & H7: Large-b coarse-step FENE-P must be accurate and never hang; tiny dt <= 1e-14 must integrate."""
    L_sh2 = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    r_coarse = entangled_tubes.solve_fenep_fenecr(
        lambda _t: L_sh2, np.array([0.0, 2.5, 5.0]), lam=1.0, eta_p=1.0, b_ext=5000.0, variant="fenep"
    )
    r_fine = entangled_tubes.solve_fenep_fenecr(
        lambda _t: L_sh2, np.linspace(0.0, 5.0, 201), lam=1.0, eta_p=1.0, b_ext=5000.0, variant="fenep"
    )
    np.testing.assert_allclose(r_coarse["tau_p"][-1, 0, 1], r_fine["tau_p"][-1, 0, 1], rtol=0.02)

    r_long = entangled_tubes.solve_fenep_fenecr(
        lambda _t: L_sh2, np.linspace(0.0, 20.0, 8), lam=1.0, eta_p=1.0, b_ext=5000.0, variant="fenep"
    )
    assert np.all(np.isfinite(r_long["tau_p"]))
    assert np.all(r_long["trace_C"] < 5000.0)

    # H7: sub-femtosecond grid dt = 1e-15 must not be silently skipped:
    r_tiny = entangled_tubes.solve_fenep_fenecr(
        lambda _t: L_sh2 * 1e15, np.linspace(0.0, 1e-14, 11), lam=1e-15, eta_p=1.0, b_ext=50.0, variant="fenep"
    )
    assert r_tiny["tau_p"][-1, 0, 1] > 1e15


def test_c4_fene_cubic_radial_large_y_and_no_overflow():
    """C4: solve_fene_cubic_radial must stay accurate to large Y and finite without overflow at Y = 1e105."""
    b, alpha = 49.0, 0.2
    Y_mod = np.array([0.0, 1e-8, 0.5, 50.0, 1e6, 1e9])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        R = brownian_chains.solve_fene_cubic_radial(Y_mod, b_ext=b, coeff_alpha=alpha)
        R_huge = brownian_chains.solve_fene_cubic_radial(np.array([1e105]), b_ext=b, coeff_alpha=alpha)
    assert len(rec) == 0
    assert np.all((R >= 0.0) & (R < math.sqrt(b)))
    rel_res = np.abs(R * (1.0 + alpha / (1.0 - (R**2) / b)) - Y_mod) / np.maximum(Y_mod, 1.0)
    assert float(np.max(rel_res)) < 1e-8
    assert np.isfinite(R_huge[0]) and 0.0 < R_huge[0] < math.sqrt(b)


def test_h1_m9_l1_frictional_suspension_lubrication_and_nsteps():
    """H1, M9, L1: Exact Reynolds 6*pi squeeze lubrication, symmetrized stress, and user n_steps honored."""
    rates = np.array([0.5, 5.0])
    s_short = mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d(
        rates, phi=0.78, mu_friction=0.0, n_particles=20, n_steps=30, seed=3
    )
    s_long = mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d(
        rates, phi=0.78, mu_friction=0.0, n_particles=20, n_steps=160, seed=3
    )
    assert math.isclose(s_short["dst_jump_ratio"], 1.0, rel_tol=1e-12)
    assert not math.isclose(float(s_short["viscosity_rel"][0]), float(s_long["viscosity_rel"][0]), rel_tol=1e-12)


def test_h2_m11_log_step_2d_smooth_across_2dt_and_compressed_stable():
    """H2 & M11: _log_step_2d_field must be smooth across Wi = 2*dt and damp compressed eigenvalues."""
    nx = 32
    x = np.linspace(0.0, 2.0 * math.pi, nx, endpoint=False)
    dx = x[1] - x[0]
    u = np.full((nx, 4), 2.0)
    v = np.zeros((nx, 4))
    z = np.zeros((nx, 4))
    du_dy = np.broadcast_to(np.sin(x)[:, None], (nx, 4)).copy()
    vals = []
    for wi in (0.099, 0.101):
        Pxx, Pyy, Pxy = np.zeros((nx, 4)), np.zeros((nx, 4)), np.zeros((nx, 4))
        for _ in range(300):
            Pxx, Pyy, Pxy, _, _, Cxy = viscoelastic_fvm_2d._log_step_2d_field(
                Pxx, Pyy, Pxy, u, v, z, du_dy, z, z, dx, dx, 0.05, wi, periodic_x=True
            )
        vals.append(float(Cxy[0, 1] / wi))
    assert abs(vals[1] - vals[0]) / abs(vals[0]) < 0.05

    # M11: strongly compressed initial eigenvalue psi_2 = -5 stays finite and relaxes cleanly:
    Pxx0 = np.full((8, 8), 5.0)
    Pyy0 = np.full((8, 8), -5.0)
    Pxy0 = np.zeros((8, 8))
    z8 = np.zeros((8, 8))
    Pxx1, Pyy1, Pxy1, *_ = viscoelastic_fvm_2d._log_step_2d_field(
        Pxx0, Pyy0, Pxy0, z8, z8, z8, z8, z8, z8, 0.1, 0.1, 0.05, 0.5
    )
    assert np.all(np.isfinite(Pyy1)) and float(np.min(Pyy1)) > -5.0


def test_h3_m4_supercritical_fene_bd_cv_and_large_b_equilibrium():
    """H3 & M4: Default CV must not produce NaN in supercritical extension; large-b equilibrium <Q^2> ~ 3."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bd = brownian_chains.simulate_dumbbell_bd(
            lambda _t: np.diag([5.0, -2.5, -2.5]),
            np.linspace(0.0, 20.0, 401),
            model="fene",
            b_ext=30.0,
            n_trajectories=60,
            control_variate=True,
            seed=9,
        )
    assert len(rec) == 0
    assert np.all(np.isfinite(bd["N1"])) and np.all(np.isfinite(bd["tau_xy"]))
    assert bd["overstretched_count"] == 0

    bd_large_b = brownian_chains.simulate_dumbbell_bd(
        lambda _t: np.zeros((3, 3)),
        np.array([0.0, 0.1]),
        model="fene",
        b_ext=1e7,
        n_trajectories=4000,
        control_variate=False,
        seed=4,
    )
    assert abs(float(bd_large_b["mean_Q2"][0]) - 3.0) < 0.15


def test_h4_waters_king_scaling_micro_gap_and_high_el():
    """H4: Waters-King must be unit-scale invariant, work at H = 1e-8, and be continuous across lam = 1e-14."""
    wk_ref = constants_benchmarks.waters_king_startup_poiseuille(
        np.linspace(-1.0, 1.0, 11), np.linspace(0.0, 20.0, 101), dpdx_neg=2.0, rho=1.0, eta_s=0.1, eta_p=0.9, lam=1.2
    )
    wk_sc = constants_benchmarks.waters_king_startup_poiseuille(
        np.linspace(-1.0, 1.0, 11), np.linspace(0.0, 20.0, 101), dpdx_neg=2e-12, rho=1e-12, eta_s=1e-13, eta_p=9e-13, lam=1.2
    )
    np.testing.assert_allclose(wk_sc["u_yt"], wk_ref["u_yt"], atol=1e-12, rtol=1e-12)

    wk_micro = constants_benchmarks.waters_king_startup_poiseuille(
        np.linspace(-1e-8, 1e-8, 11), np.linspace(0.0, 1e-12, 21), H_half=1e-8, dpdx_neg=1e16, rho=1.0, eta_s=0.1, eta_p=0.9, lam=0.0
    )
    assert float(np.max(wk_micro["u_yt"])) > 0.45

    wk_lo = constants_benchmarks.waters_king_startup_poiseuille(
        np.linspace(-1e-8, 1e-8, 11), np.linspace(0.0, 1e-13, 51), H_half=1e-8, dpdx_neg=1e18, rho=1e3, eta_s=5.0, eta_p=95.0, lam=9.9e-15
    )
    wk_hi = constants_benchmarks.waters_king_startup_poiseuille(
        np.linspace(-1e-8, 1e-8, 11), np.linspace(0.0, 1e-13, 51), H_half=1e-8, dpdx_neg=1e18, rho=1e3, eta_s=5.0, eta_p=95.0, lam=1.01e-14
    )
    assert abs(float(np.max(wk_lo["u_centerline"])) - float(np.max(wk_hi["u_centerline"]))) / float(np.max(wk_hi["u_centerline"])) < 0.05


def test_h5_m5_m6_djs_wlm_preset_negative_parity_and_spinodal_rationalization():
    """H5, M5, M6: dJS stability on WLM_CPYCL, negative Wi band parity, and cancellation-free spinodal."""
    wlm = constants_benchmarks.BENCHMARK_FLUIDS_DB["WLM_CPYCL"]
    beta_wlm = wlm["eta_s_Pas"] / (wlm["G0_Pa"] * wlm["lam_s"])
    r_wlm = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(
        wi_applied=3.0, beta_s=beta_wlm, xi_slip=wlm["xi_slip"], ny=32, t_end=20.0, dt=0.025
    )
    assert np.isfinite(r_wlm["total_stress_plateau"]) and np.all(np.isfinite(r_wlm["shear_rate_profile"]))

    r_pos = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=2.2, beta_s=0.05, xi_slip=0.2, ny=32, t_end=40.0)
    r_neg = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=-2.2, beta_s=0.05, xi_slip=0.2, ny=32, t_end=40.0)
    assert math.isclose(r_pos["high_rate_band_fraction"], r_neg["high_rate_band_fraction"], abs_tol=1e-12)

    js_tiny = shear_banding_instabilities.steady_johnson_segalman_curve(np.array([1.0, 2.0]), G0=1.0, lam=1.0, eta_s=1e-13, xi_slip=0.2)
    r_lo_expected = 1.0 / math.sqrt(0.2 * 1.8)
    assert math.isclose(js_tiny["spinodal_rates"][0], r_lo_expected, rel_tol=1e-11)


def test_h6_m7_admm_and_saramito_unit_scaling():
    """H6 & M7: ADMM iteration count is invariant under viscosity scaling; Saramito scales cleanly to 1e-18."""
    d1 = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=16, ny=16, H_half=1.0, dpdz_neg=1.0, tau_y=0.32, eta_p=1.0, r_aug=0.14, tol=1e-4, max_iter=300)
    d6 = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=16, ny=16, H_half=1.0, dpdz_neg=1e6, tau_y=0.32e6, eta_p=1e6, r_aug=0.14e6, tol=1e-4, max_iter=300)
    assert len(d1["primal_res_hist"]) == len(d6["primal_res_hist"])

    t_s = np.linspace(0.0, 2.0, 201)
    s_ref = viscoplastic_admm.solve_saramito_evp_1d(t_s, lambda _t: 2.0, G0=80.0, tau_y=12.0, eta_p=4.0, eta_s=0.5, mode="rate_controlled")
    sc = 1e-18
    s_tiny = viscoplastic_admm.solve_saramito_evp_1d(
        t_s, lambda _t: 2.0, G0=80.0 * sc, tau_y=12.0 * sc, eta_p=4.0 * sc, eta_s=0.5 * sc, mode="rate_controlled"
    )
    np.testing.assert_allclose(s_tiny["stress"] / sc, s_ref["stress"], rtol=1e-12)
    assert bool(s_tiny["yielded_mask"][-1]) is True


def test_h8_rolie_poly_preset_giesekus_and_1d_channel_stability():
    """H8: Rolie-Poly PS_MELT_RP at dt=1, Giesekus steady shear, and 1-D channel coarse-dt stability."""
    ps = constants_benchmarks.BENCHMARK_FLUIDS_DB["PS_MELT_RP"]
    L_sh = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rp = entangled_tubes.solve_rolie_poly(
        lambda _t: L_sh,
        np.linspace(0.0, 20.0, 21),
        G0=ps["G0_Pa"],
        tau_d=ps["tau_d_s"],
        tau_R=ps["tau_R_s"],
        beta_ccr=ps["beta_ccr"],
        delta_ccr=ps["delta_ccr"],
    )
    assert np.all(np.isfinite(rp["tau_xy"])) and float(np.min(rp["stretch_lambda"])) >= 1.0 - 1e-6

    gk = tensors_kinematics.integrate_homogeneous_constitutive(
        lambda _t: L_sh, np.linspace(0.0, 12.0, 241), lam=1.0, eta_p=1.0, model="giesekus", alpha_giesekus=0.25
    )
    tau_end = gk["tau_p_hist"][-1]
    n1 = float(tau_end[0, 0] - tau_end[1, 1])
    n2 = float(tau_end[1, 1] - tau_end[2, 2])
    assert tau_end[0, 1] / 2.0 < 0.95 and n1 > 0.0 and n2 < 0.0

    ch = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(
        ny=40, t_end=1.0, dt=0.05, eta_s=1e-4, eta_p=1.0, lam=0.05, method="oldroyd_b_pde"
    )
    assert np.all(np.isfinite(ch["u_centerline_hist"])) and float(np.max(np.abs(ch["u_centerline_hist"]))) < 5.0


def test_m1_m2_m3_m8_m10_l2_l4_fixes():
    """M1, M2, M3, M8, M10, L2, L4 regression checks."""
    # M1: Exact Fattal-Kupferman decomposition at isotropic C = I:
    L2 = np.array([[0.3, 2.0], [-0.4, -0.3]])
    dec_i = tensors_kinematics.log_conformation_decompose(np.eye(2), L2)
    np.testing.assert_allclose(dec_i["B_stretch"], 0.5 * (L2 + L2.T), atol=1e-14)
    np.testing.assert_allclose(dec_i["Omega"], 0.5 * (L2 - L2.T), atol=1e-14)
    np.testing.assert_allclose(L2 - dec_i["Omega"] - dec_i["B_stretch"], np.zeros((2, 2)), atol=1e-14)

    # M2: 3-D (0,2)/(1,2) non-objectivity caught, and omega_spin=0 rejected:
    A3 = np.array([[2.4, 0.7, -0.2], [0.7, 1.1, 0.3], [-0.2, 0.3, 0.9]])
    L3 = np.array([[0.2, 1.8, -0.4], [-0.3, -0.1, 0.5], [0.1, -0.2, -0.1]])
    dA3 = np.array([[0.3, -0.2, 0.1], [-0.2, 0.4, -0.1], [0.1, -0.1, -0.2]])

    def _bad_z_op(A, L, dA):
        W = 0.5 * (L - L.T)
        W_bad = W.copy()
        W_bad[:2, :2] = 0.0
        return tensors_kinematics.convected_derivatives(A, L, dA)["upper_convected"] + (W_bad @ A - A @ W_bad)

    aud_z = tensors_kinematics.audit_frame_indifference(_bad_z_op, A3, L3, dA3)
    assert not aud_z["objective_passed"]
    with pytest.raises(ValueError):
        tensors_kinematics.audit_frame_indifference(lambda a, vel_grad, da: da, A3, L3, dA3, omega_spin=0.0)

    # M3: High-strain simple shear Finger invariants without cancellation or singular B_inv:
    g_hi = 1.0e7
    F_hi = np.array([[1.0, g_hi, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    fcg = tensors_kinematics.finger_cauchy_green_tensors(F_hi)
    assert math.isclose(fcg["I2"], 3.0 + g_hi**2, rel_tol=1e-12)

    # M8: Scale-invariant Wyart-Cates DST & zero warning at exact phi == phi_j:
    stresses = np.logspace(-1, 4, 150)
    wc_hi_eta = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(stresses, phi=0.542, eta_f=1e14)
    assert wc_hi_eta["is_s_shaped_dst"] is True
    tau_exact_jam = -18.0 / math.log(8.0 / 9.0)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(np.array([1.0, tau_exact_jam, 100.0]), phi=0.56)
    assert len(rec) == 0

    # M10: GLE slow mode tau = 1e13 not misclassified as diffusive, and scale-safe Mason phase error:
    gle_slow = microrheology_rheoml.simulate_gle_thermal_probe(
        [(1.0, 1e13), (1.0, 2e13)], np.linspace(0.0, 1e15, 20), probe_radius_a=0.5e-6, kT=4.11e-21, eta_s=1e-3, n_probes=20, seed=1
    )
    z_s = 6.0 * math.pi * 0.5e-6 * 1e-3
    z_tot = z_s + 6.0 * math.pi * 0.5e-6 * (1.0 * 1e13 + 1.0 * 2e13)
    # Long-time slope must approach 2*kT / z_tot (bounded by asymptotic diffusive slope + finite plateau):
    slope_end = (gle_slow["msd_exact"][-1] - gle_slow["msd_exact"][-2]) / (gle_slow["t"][-1] - gle_slow["t"][-2])
    assert math.isclose(slope_end, 2.0 * 4.11e-21 / z_tot, rel_tol=1e-3)

    t_m = np.geomspace(1e-3, 1e1, 20)
    gs_big = microrheology_rheoml.mason_gser_moduli(t_m, 1e20 * (t_m**0.6))
    assert gs_big["kramers_kronig_tan_err"] < 1e-12

    # L2: Cavity u, v synchronized with returned streamfunction even at n_steps=5:
    cav5 = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=12, ny=12, wi=0.5, n_steps=5, dt=0.005)
    p_full = np.pad(cav5["streamfunction"], 1, mode="constant")
    hy = 1.0 / 13.0
    u_from_psi = (p_full[1:-1, 2:] - p_full[1:-1, :-2]) / (2.0 * hy)
    np.testing.assert_allclose(cav5["u"], u_from_psi, atol=1e-14)

    # L4: bcf_fene exact 2-D Boltzmann initialization gives small zero-mean rest stress even at small b_fene:
    bcf0 = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(
        ny=12, t_end=0.02, dt=0.01, dpdx_neg=0.0, method="bcf_fene", n_fields=2000, b_fene=4.0, seed=7
    )
    assert float(np.max(np.abs(bcf0["N1_final"]))) < 0.08


def test_systematic_input_validation_guards():
    """Reject complex arrays, booleans, asymmetric C, NaNs, negative GSER inputs, and non-integer sizes."""
    with pytest.raises(ValueError):
        tensors_kinematics.convected_derivatives(np.eye(2) + 1j * np.eye(2), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        tensors_kinematics.log_conformation_decompose(np.array([[2.0, 1.0], [0.0, 2.0]]), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        tensors_kinematics.log_conformation_decompose(np.eye(2), np.array([[np.nan, 0.0], [0.0, 0.0]]))
    with pytest.raises(ValueError):
        tensors_kinematics.exp_conformation(np.array([[np.nan, 0.0], [0.0, 0.0]]))
    with pytest.raises(ValueError):
        entangled_tubes.solve_pom_pom_melt(lambda _t: np.zeros((3, 3)), np.array([0.0, 1.0]), q_arms=float("nan"))
    with pytest.raises(ValueError):
        constants_benchmarks.waters_king_startup_poiseuille(np.linspace(-1.0, 1.0, 9), np.array([0.0, 1.0]), lam=True)
    with pytest.raises(ValueError):
        constants_benchmarks.waters_king_startup_poiseuille(np.linspace(-1.0, 1.0, 9), np.array([0.0, 1.0]), n_modes=5.5)
    with pytest.raises(ValueError):
        viscoplastic_admm.solve_2d_duct_bingham_admm(nx=10.5, ny=10)
    with pytest.raises(ValueError):
        viscoplastic_admm.solve_saramito_evp_1d(np.array([0.0, 1.0]), lambda _t: float("nan"))
    with pytest.raises(ValueError):
        mesoscopic_suspensions_dpd.lees_edwards_minimum_image([1.0], [0.0], [0.0], [0.0], 10.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        microrheology_rheoml.mason_gser_moduli(np.array([-5.0, 1.0, 2.0, 3.0, 4.0, 5.0]), np.array([1.0, 1.0, 2.0, 3.0, 4.0, 5.0]))
    with pytest.raises(ValueError):
        microrheology_rheoml.mason_gser_moduli(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]), dim=True)
    with pytest.raises(ValueError):
        microrheology_rheoml.fit_naive_component_mlp(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))


def test_josey2024_plotting_house_style():
    """Verify Josey 2024 palette, colormaps, and palette(n) helper match Trilogy house style."""
    import matplotlib as mpl
    from computational_rheology_applied.plotting import COLORS, JOSEY_COLORS, PALETTE, palette, use_style

    use_style()
    assert len(JOSEY_COLORS) == 14
    assert "josey2024" in mpl.colormaps and "josey2024_r" in mpl.colormaps
    assert mpl.rcParams["image.cmap"] == "josey2024"
    assert PALETTE["blue"] == COLORS["cobalt"]
    assert PALETTE["red"] == COLORS["crimson"]
    assert len(palette(5)) == 5
    with pytest.raises(ValueError):
        palette(0)
    with pytest.raises(ValueError):
        palette(True)
