"""Unit tests of the nine modules of computational_rheology_applied, one per lecture, and the 180 checks of scripts/validate.py."""

from __future__ import annotations

import math
import runpy
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import computational_rheology_applied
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


class AppliedCompRheoValidationTest(unittest.TestCase):
    def test_00_frame_indifference_and_convected_derivatives(self) -> None:
        self.assertEqual(computational_rheology_applied.__version__, "1.3.0")
        A = np.array([[2.0, 0.4], [0.4, 1.2]])
        L = np.array([[0.1, 1.5], [-0.2, -0.1]])
        dA = np.array([[0.2, -0.1], [-0.1, 0.1]])
        aud = tensors_kinematics.audit_frame_indifference(
            lambda a, lg, da: tensors_kinematics.convected_derivatives(a, lg, da)["upper_convected"], A, L, dA
        )
        self.assertTrue(aud["objective_passed"])

    def test_01_conformation_spd_and_free_energy(self) -> None:
        spd = tensors_kinematics.check_spd_conformation(np.diag([2.5, 0.8, 1.0]))
        self.assertTrue(spd["is_spd"])
        self.assertGreater(spd["free_energy_hookean"], 0.0)

    def test_02_fattal_kupferman_log_conformation(self) -> None:
        C = np.array([[3.2, 0.9], [0.9, 0.7]])
        L = np.array([[0.0, 2.0], [0.0, 0.0]])
        dec = tensors_kinematics.log_conformation_decompose(C, L)
        np.testing.assert_allclose(tensors_kinematics.exp_conformation(dec["Psi"]), C, atol=1e-12)

    def test_03_ottinger_cubic_fene_brownian_dumbbells(self) -> None:
        r = brownian_chains.solve_fene_cubic_radial(np.array([10.0, 100.0]), b_ext=36.0, coeff_alpha=0.25)
        self.assertTrue(np.all(r < 6.0))

    def test_04_control_variate_virial_stress_reduction(self) -> None:
        L = np.array([[0.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        bd = brownian_chains.simulate_dumbbell_bd(lambda _t: L, np.linspace(0.0, 2.0, 41), model="fene", n_trajectories=800)
        self.assertGreater(bd["variance_reduction_factor"], 10.0)

    def test_05_rpy_mobility_and_zimm_chains(self) -> None:
        pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        D = brownian_chains.rpy_mobility_tensor(pos, bead_radius_a=1.0)
        self.assertGreater(float(np.min(np.linalg.eigvalsh(D))), 0.0)

    def test_06_fenep_fenecr_and_hysteresis(self) -> None:
        L = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        fcr = entangled_tubes.solve_fenep_fenecr(lambda _t: L, np.linspace(0.0, 8.0, 161), lam=1.0, eta_p=1.5, variant="fenecr")
        self.assertAlmostEqual(fcr["tau_p"][-1, 0, 1] / 3.0, 1.5, places=2)

    def test_07_rolie_poly_and_pom_pom_tube_models(self) -> None:
        L_ext = np.diag([1.0, -0.5, -0.5])
        pp = entangled_tubes.solve_pom_pom_melt(lambda _t: L_ext, np.linspace(0.0, 5.0, 121), G0=1.0, tau_b=2.0, tau_s=0.5, q_arms=4)
        self.assertLessEqual(float(np.max(pp["lambda_stretch"])), 4.0 + 1e-12)

    def test_08_diffusive_johnson_segalman_and_vcm_banding(self) -> None:
        djs = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=3.0, ny=48, t_end=60.0)
        self.assertAlmostEqual(float(np.mean(djs["shear_rate_profile"])), 3.0, places=9)
        vcm = shear_banding_instabilities.solve_1d_vcm_wormlike_micelles(wi_applied=2.5, ny=40, t_end=25.0)
        self.assertAlmostEqual(vcm["monomer_total"], vcm["monomer_initial"], places=9)

    def test_09_buckingham_reiner_and_papanastasiou(self) -> None:
        br = viscoplastic_admm.buckingham_reiner_exact_1d(np.linspace(-1.0, 1.0, 21), dpdz_neg=2.0, H_or_R=1.0, tau_y=0.6, eta_p=1.0)
        self.assertAlmostEqual(br["plug_half_width"], 0.3, places=12)

    def test_10_admm_square_duct_mosolov_limit(self) -> None:
        admm_stop = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=28, ny=28, H_half=1.0, dpdz_neg=1.0, tau_y=0.58, max_iter=250)
        self.assertLess(admm_stop["flow_rate"], 1e-6)

    def test_11_saramito_elastoviscoplastic_recoil(self) -> None:
        t = np.linspace(0.0, 3.0, 601)
        evp = viscoplastic_admm.solve_saramito_evp_1d(t, lambda tv: 25.0 if tv < 1.5 else 0.0, G0=100.0, tau_y=15.0)
        self.assertLess(float(np.min(evp["shear_rate"][t > 1.52])), -0.5)

    def test_12_waters_king_and_bcf_channel_startup(self) -> None:
        wk = constants_benchmarks.waters_king_startup_poiseuille(np.linspace(-1.0, 1.0, 21), np.linspace(0.0, 8.0, 81), lam=1.0)
        self.assertGreater(float(np.max(wk["u_centerline"])), 1.15 * wk["u_centerline_steady"])

    def test_13_2d_devss_log_conformation_cavity(self) -> None:
        cav = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=20, ny=20, wi=0.8, n_steps=160, dt=0.005)
        self.assertGreater(cav["detC_min"], 0.0)

    def test_14_2d_wavy_channel_and_pakdel_mckinley(self) -> None:
        wavy = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=28, ny=16, constriction_eps=0.25, wi=1.0, n_steps=150)
        self.assertGreater(float(np.max(wavy["pakdel_M_field"])), 0.1)

    def test_15_lees_edwards_dpd_and_frictional_dst(self) -> None:
        dpd = mesoscopic_suspensions_dpd.simulate_dpd_shear_2d(n_particles=64, box_L=6.0, n_steps=120)
        self.assertLess(dpd["momentum_drift_norm"], 1e-10)
        wc = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(np.logspace(-0.5, 2.5, 80), phi=0.545)
        self.assertTrue(wc["is_s_shaped_dst"])

    def test_16_mason_gser_and_thermodynamic_rheoml(self) -> None:
        C_s = np.array([np.diag([2.0, 0.7, 1.0]), np.diag([3.0, 0.5, 0.9]), np.diag([1.5, 0.8, 1.1])])
        tau_s = 2.0 * (C_s - np.eye(3)[None, :, :])
        tc = microrheology_rheoml.fit_thermodynamic_tensor_rheoml(C_s, tau_s)
        self.assertTrue(tc["is_thermodynamically_admissible"])

    def test_17_all_180_validation_checks(self) -> None:
        ns = runpy.run_path(str(ROOT / "scripts" / "validate.py"))
        records = ns["RECORDS"]
        self.assertEqual(len(records), 180)
        self.assertTrue(all(r[4] for r in records))
        self.assertTrue(math.isfinite(float(records[0][4])))


if __name__ == "__main__":
    unittest.main()


def test_plotting_palette_is_applied():
    import matplotlib as mpl
    from matplotlib.colors import to_hex

    from computational_rheology_applied.plotting import PALETTE, use_style

    use_style()
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    assert cycle[:3] == [PALETTE["blue"], PALETTE["red"], PALETTE["green"]]
    assert to_hex("r").lower() == PALETTE["red"].lower()


def test_zimm_relaxation_times_follow_the_three_halves_law():
    taus = [brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=n, h_star=0.25, n_steps=1, n_chains=1, use_hi=True)
            ["relaxation_modes"][0] for n in (64, 128, 256)]
    slope = np.polyfit(np.log([64, 128, 256]), np.log(taus), 1)[0]
    assert abs(slope - 1.5) < 0.02


def test_wlc_marko_siggia_stiffness_and_radial_solver():
    x_tiny = np.array([0.0, 1e-8, 1e-5, 1e-3])
    fac = brownian_chains._wlc_spring_factor(x_tiny)
    np.testing.assert_allclose(fac[0], 1.0, atol=1e-15)
    np.testing.assert_allclose(fac[1:], 1.0 + 0.5 * x_tiny[1:], rtol=1e-5)

    b_ext, alpha = 36.0, 0.025
    Y = np.array([0.0, 1e-6, 0.5, 5.0, 50.0, 1e4])
    R = brownian_chains.solve_wlc_radial(Y, b_ext=b_ext, coeff_alpha=alpha)
    assert np.all((R >= 0.0) & (R < math.sqrt(b_ext)))
    res = R * (1.0 + alpha * brownian_chains._wlc_spring_factor(R / math.sqrt(b_ext))) - Y
    assert float(np.max(np.abs(res) / np.maximum(Y, 1.0))) < 1e-12

    bd0 = brownian_chains.simulate_dumbbell_bd(
        lambda _t: np.zeros((3, 3)), np.linspace(0.0, 3.0, 61), model="wlc", b_ext=30.0, n_trajectories=800, seed=5
    )
    assert bd0["overstretched_count"] == 0
    assert 1.8 < float(np.mean(bd0["mean_Q2"][20:])) < 2.95


def test_fenep_cross_module_consistency_and_high_wi_stability():
    L_sh = np.array([[0.0, 4.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    t_sh = np.linspace(0.0, 5.0, 101)
    r_tk = tensors_kinematics.integrate_homogeneous_constitutive(
        lambda _t: L_sh, t_sh, lam=1.0, eta_p=2.0, model="fenep", b_fenep=30.0, formulation="log_psi"
    )
    r_et = entangled_tubes.solve_fenep_fenecr(
        lambda _t: L_sh, t_sh, lam=1.0, eta_p=2.0, b_ext=30.0, variant="fenep"
    )
    np.testing.assert_allclose(r_tk["C_hist"], r_et["C"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_tk["tau_p_hist"], r_et["tau_p"], rtol=1e-12, atol=1e-12)

    L_ext = np.diag([50.0, -25.0, -25.0])
    t_ext = np.linspace(0.0, 0.25, 251)
    r_hi = entangled_tubes.solve_fenep_fenecr(lambda _t: L_ext, t_ext, lam=1.0, eta_p=1.0, b_ext=20.0, variant="fenep")
    trouton = float(r_hi["tau_p"][-1, 0, 0] - r_hi["tau_p"][-1, 1, 1]) / 50.0
    assert float(np.max(r_hi["trace_C"])) < 20.0
    assert 38.0 < trouton < 40.0


def test_saramito_3d_deviatoric_steady_state_and_zero_solvent():
    G0, tau_y, eta_p, gdot = 80.0, 12.0, 4.0, 2.5
    t_g = np.linspace(0.0, 3.0, 401)
    res = viscoplastic_admm.solve_saramito_evp_1d(
        t_g, lambda _t: gdot, G0=G0, tau_y=tau_y, eta_p=eta_p, eta_s=0.0, mode="rate_controlled"
    )
    s_ex = tau_y + eta_p * gdot
    for _ in range(30):
        s_ex = eta_p * gdot + tau_y / math.sqrt(1.0 + (4.0 * s_ex * s_ex) / (3.0 * G0 * G0))
    assert math.isclose(float(res["stress"][-1]), s_ex, rel_tol=1e-3)


def test_cavity_newtonian_invariance_pressure_dipole_and_devss_invariance():
    c1 = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=16, ny=16, wi=0.0, beta_s=0.2, re=10.0, alpha_devss=0.1, n_steps=60)
    c2 = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=16, ny=16, wi=0.0, beta_s=0.9, re=10.0, alpha_devss=0.9, n_steps=60)
    np.testing.assert_allclose(c1["u"], c2["u"], atol=1e-14)
    np.testing.assert_allclose(c1["p"], c2["p"], atol=1e-13)
    assert float(c1["p"][0, -1]) < -1.0 and float(c1["p"][-1, -1]) > 1.0

    d1 = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=18, ny=18, wi=0.55, beta_s=0.30, re=0.02, alpha_devss=0.25, n_steps=200, dt=0.007)
    d2 = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=18, ny=18, wi=0.55, beta_s=0.30, re=0.02, alpha_devss=0.95, n_steps=200, dt=0.007)
    assert float(np.sqrt(np.mean((d1["u"] - d2["u"]) ** 2))) < 1e-4


def test_frictional_suspension_2d_newtonian_baseline_and_clm_thickening():
    rates = np.array([0.2, 1.0, 5.0, 20.0])
    s0 = mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d(rates, phi=0.80, mu_friction=0.0, n_particles=28, n_steps=160, seed=10)
    s1 = mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d(rates, phi=0.80, mu_friction=1.0, n_particles=28, n_steps=160, seed=10)
    assert math.isclose(s0["dst_jump_ratio"], 1.0, rel_tol=1e-12)
    assert s1["dst_jump_ratio"] > 1.35
    assert float(s1["frictional_contact_fraction"][-1]) > 0.8


def test_rheoml_quartic_basis_global_nonnegative_dissipation():
    C_comp = np.array([0.5 * np.eye(3), np.diag([0.3, 0.7, 0.9]), np.diag([2.5, 0.6, 0.8])])
    _, T_basis = microrheology_rheoml._basis_potentials_and_stresses(C_comp)
    for n in range(C_comp.shape[0]):
        c_inv = np.linalg.inv(C_comp[n])
        for k in range(4):
            diss = float(np.sum(T_basis[n, k] * (np.eye(3) - c_inv)))
            assert diss >= -1e-13


def test_waters_king_small_lambda_newtonian_limit():
    y = np.linspace(-1.0, 1.0, 21)
    t = np.linspace(0.0, 2.0, 41)
    wk0 = constants_benchmarks.waters_king_startup_poiseuille(y, t, lam=0.0, n_modes=40)
    wk_tiny = constants_benchmarks.waters_king_startup_poiseuille(y, t, lam=1e-13, n_modes=40)
    np.testing.assert_allclose(wk_tiny["u_yt"], wk0["u_yt"], atol=1e-11)


def test_wyart_cates_unsorted_stresses_and_vcm_conservation():
    tau_unsorted = np.array([50.0, 0.5, 200.0, 5.0, 15.0, 1000.0, 2.0, 80.0])
    wc = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(tau_unsorted, phi=0.40)
    assert not wc["is_s_shaped_dst"]

    vcm = shear_banding_instabilities.solve_1d_vcm_wormlike_micelles(
        wi_applied=4.0, cA_eq=0.05, cB_eq=0.8, xi_scission=15.0, ny=28, t_end=10.0, dt=0.015
    )
    assert abs(vcm["monomer_total"] - vcm["monomer_initial"]) < 1e-12
    assert float(np.min(vcm["nA"])) > 0.0 and float(np.min(vcm["nB"])) > 0.0


def test_input_validation_guards_raise_value_error():
    import pytest

    L0 = lambda _t: np.zeros((3, 3))
    t2 = np.array([0.0, 1.0])

    with pytest.raises(ValueError):
        tensors_kinematics.integrate_homogeneous_constitutive(L0, t2, lam=1.0, eta_p=1.0, model="fenep", b_fenep=3.0)
    with pytest.raises(ValueError):
        tensors_kinematics.integrate_homogeneous_constitutive(L0, t2, lam=1.0, eta_p=1.0, model="giesekus", alpha_giesekus=1.5)
    with pytest.raises(ValueError):
        tensors_kinematics.integrate_homogeneous_constitutive(L0, t2, lam=1.0, eta_p=1.0, eta_s=-0.1)
    with pytest.raises(ValueError):
        microrheology_rheoml.fit_naive_component_mlp(np.zeros((2, 3, 3)), np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=6, h_star=0.8, n_steps=5, n_chains=2, use_hi=True)
    with pytest.raises(ValueError):
        entangled_tubes.solve_rolie_poly(L0, t2, beta_ccr=-0.2)
    with pytest.raises(ValueError):
        viscoplastic_admm.papanastasiou_1d_channel(np.array([0.0, 1.5]), H_half=1.0)
    with pytest.raises(ValueError):
        viscoplastic_admm.solve_2d_duct_bingham_admm(nx=12, ny=12, r_aug=0.0)
    with pytest.raises(ValueError):
        viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=12, ny=12, alpha_devss=-0.1)
    with pytest.raises(ValueError):
        viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=12, method="bcf_fene", b_fene=2.0)
    with pytest.raises(ValueError):
        viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=12, method="bcf_hookean", n_fields=1)
    with pytest.raises(ValueError):
        mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(np.array([1.0, 10.0]), phi=0.4, phi_m=0.0)
    with pytest.raises(ValueError):
        microrheology_rheoml.simulate_gle_thermal_probe([(-1.0, 0.2)], t2)
    with pytest.raises(ValueError):
        microrheology_rheoml.mason_gser_moduli(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(ValueError):
        microrheology_rheoml.mason_gser_moduli(np.array([1.0, 3.0, 2.0, 4.0, 5.0]), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    with pytest.raises(ValueError):
        constants_benchmarks.waters_king_startup_poiseuille(np.linspace(-1.0, 1.0, 9), t2, n_modes=0)


def test_lazy_plotting_attribute_access_without_recursion():
    import pytest

    assert hasattr(computational_rheology_applied.plotting, "use_style")
    assert callable(computational_rheology_applied.use_style)
    assert isinstance(computational_rheology_applied.PALETTE, dict)
    with pytest.raises(AttributeError):
        _ = computational_rheology_applied.nonexistent_attr_xyz


def test_saramito_coarse_grid_substepping_stability():
    t_coarse = np.linspace(0.0, 1.0, 101)  # dt = 0.01 > 2 * eta_s / G0 = 0.01
    t_fine = np.linspace(0.0, 1.0, 2001)
    sig_fn = lambda tv: 30.0 if tv < 0.5 else 0.0
    evp_c = viscoplastic_admm.solve_saramito_evp_1d(t_coarse, sig_fn, G0=100.0, tau_y=15.0, eta_p=10.0, eta_s=0.5)
    evp_f = viscoplastic_admm.solve_saramito_evp_1d(t_fine, sig_fn, G0=100.0, tau_y=15.0, eta_p=10.0, eta_s=0.5)
    assert np.all(np.isfinite(evp_c["strain"])) and np.all(np.isfinite(evp_c["tau_p"]))
    np.testing.assert_allclose(evp_c["strain"][-1], evp_f["strain"][-1], rtol=2e-2)


def test_extreme_high_wi_fenep_trace_bound_and_direct_euler_nan_tail():
    L_ext = np.diag([40.0, -20.0, -20.0])
    t_ext = np.linspace(0.0, 0.15, 31)
    fp1 = entangled_tubes.solve_fenep_fenecr(lambda _t: L_ext, t_ext, lam=1.0, eta_p=1.0, b_ext=25.0, variant="fenep")
    fp2 = tensors_kinematics.integrate_homogeneous_constitutive(
        lambda _t: L_ext, t_ext, lam=1.0, eta_p=1.0, model="fenep", b_fenep=25.0, formulation="log_psi"
    )
    assert np.all(np.isfinite(fp1["tau_p"])) and float(np.max(fp1["trace_C"])) < 25.0
    assert np.all(np.isfinite(fp2["tau_p_hist"])) and float(np.max(np.trace(fp2["C_hist"], axis1=1, axis2=2))) < 25.0

    bad = tensors_kinematics.integrate_homogeneous_constitutive(
        lambda tv: np.diag([4.0, -2.0, -2.0]) if tv < 0.5 else np.diag([-6.0, 3.0, 3.0]),
        np.linspace(0.0, 2.0, 5),
        lam=0.2,
        eta_p=1.0,
        formulation="direct_euler",
    )
    assert bad["blew_up"]
    nan_steps = np.isnan(bad["tau_p_hist"][:, 0, 0])
    assert np.any(nan_steps)
    assert np.all(np.isnan(bad["tau_p_hist"][nan_steps])) and np.all(np.isnan(bad["tau_total_hist"][nan_steps]))


def test_de_gennes_hysteresis_subcritical_and_analytical_branches():
    sub = entangled_tubes.fenep_planar_extension_hysteresis(
        np.linspace(0.05, 0.45, 25), b_ext=120.0, include_conformation_dependent_drag=True
    )
    assert sub["hysteresis_area"] == 0.0
    np.testing.assert_allclose(sub["trC_up"], sub["trC_down"], atol=1e-14)

    no_drag = entangled_tubes.fenep_planar_extension_hysteresis(
        np.linspace(0.10, 0.80, 30), b_ext=120.0, include_conformation_dependent_drag=False
    )
    assert no_drag["hysteresis_area"] == 0.0
    np.testing.assert_allclose(no_drag["trC_up"], no_drag["trC_down"], atol=1e-14)


def test_vcm_quiescent_equilibrium_and_short_species_stress_scaling():
    vcm_rest = shear_banding_instabilities.solve_1d_vcm_wormlike_micelles(
        wi_applied=0.0, cA_eq=1e-4, cB_eq=2.0, xi_scission=1.0, eps_short=0.002, ny=16, t_end=2.0, dt=0.02
    )
    np.testing.assert_allclose(vcm_rest["nA"], 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vcm_rest["nB"], math.sqrt(2.0 * 1e-4 / 2.0), rtol=1e-12, atol=1e-12)
    assert abs(vcm_rest["total_shear_stress"]) == 0.0

    vcm_e1 = shear_banding_instabilities.solve_1d_vcm_wormlike_micelles(
        wi_applied=0.2, cA_eq=0.5, cB_eq=0.5, xi_scission=0.0, eps_short=0.04, beta_s=0.1, ny=12, t_end=8.0, dt=0.01
    )
    nA_eq, nB_eq = float(np.mean(vcm_e1["nA"])), float(np.mean(vcm_e1["nB"]))
    # Coupled linear steady state at xi_scission = 0 (with B_eq = 0.5 * nB * I):
    # (1 + cA_eq)*A_xy - cB_eq*nB*B_xy = nA*Wi,  -cA_eq*A_xy + (1/eps + cB_eq*nB)*B_xy = 0.5*nB*Wi
    M_lin = np.array([[1.0 + 0.5, -0.5 * nB_eq], [-0.5, (1.0 / 0.04) + 0.5 * nB_eq]])
    A_lin, B_lin = np.linalg.solve(M_lin, np.array([nA_eq * 0.2, 0.5 * nB_eq * 0.2]))
    tau_lin = 0.1 * 0.2 + float(A_lin + 2.0 * B_lin)
    assert math.isclose(vcm_e1["total_shear_stress"], tau_lin, rel_tol=1e-3)


def test_straight_channel_and_infinite_radius_pakdel_mckinley_exact_zero():
    pm_inf = shear_banding_instabilities.pakdel_mckinley_criterion(
        speed=2.0, radius_of_curvature=np.inf, lam=0.5, tau_11=10.0, eta0_shear_rate=2.0
    )
    assert float(np.asarray(pm_inf["M_pakdel"]).item()) == 0.0 and not bool(
        np.asarray(pm_inf["exceeds_critical"]).item()
    )

    flat = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=20, ny=12, constriction_eps=0.0, wi=1.5, n_steps=60)
    assert float(np.max(flat["pakdel_M_field"])) == 0.0


def test_unit_scale_invariance_and_signed_shear_parity():
    A = np.array([[2.0, 0.5], [0.5, 1.1]])
    L = np.array([[0.1, 1.2], [-0.3, -0.1]])
    dA = np.array([[0.2, -0.1], [-0.1, 0.3]])
    for scale in (1e-6, 1.0, 1e8):
        aud_good = tensors_kinematics.audit_frame_indifference(
            lambda a, lg, da: tensors_kinematics.convected_derivatives(a, lg, da)["upper_convected"],
            scale * A,
            L,
            scale * dA,
        )
        aud_bad = tensors_kinematics.audit_frame_indifference(lambda _a, _lg, da: da, scale * A, L, scale * dA)
        assert aud_good["objective_passed"]
        assert not aud_bad["objective_passed"]

    C_near_sym = np.array([[2.0, 1.0 + 1e-13], [1.0 - 1e-13, 2.0]]) * 1e7
    assert tensors_kinematics.check_spd_conformation(C_near_sym)["is_spd"]

    C_tr = np.array([np.diag([2.0, 0.7, 1.0]), np.diag([2.8, 0.6, 0.9])])
    tau_tr = 1e8 * (C_tr - np.eye(3)[None, :, :])
    fit_mpa = microrheology_rheoml.fit_thermodynamic_tensor_rheoml(C_tr, tau_tr)
    assert fit_mpa["is_thermodynamically_admissible"]

    d_unit = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=18, ny=18, dpdz_neg=1.0, tau_y=0.32, eta_p=1.0)
    d_slow = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=18, ny=18, dpdz_neg=1e-9, tau_y=0.32e-9, eta_p=1.0)
    assert d_unit["unyielded_area_fraction"] == d_slow["unyielded_area_fraction"]

    js = shear_banding_instabilities.steady_johnson_segalman_curve(np.array([-2.5, 0.0, 2.5]))
    assert math.isclose(float(js["tau_total"][0]), -float(js["tau_total"][2]), rel_tol=1e-14)
    assert float(js["tau_total"][1]) == 0.0

    djs_p = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=2.5, ny=24, t_end=30.0)
    djs_m = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=-2.5, ny=24, t_end=30.0)
    assert math.isclose(djs_p["total_stress_plateau"], -djs_m["total_stress_plateau"], rel_tol=1e-12)


def test_waters_king_even_grid_centerline_and_odd_channel_and_small_wi_continuity():
    t = np.linspace(0.0, 3.0, 31)
    wk_even = constants_benchmarks.waters_king_startup_poiseuille(np.linspace(-1.0, 1.0, 20), t, lam=1.0)
    wk_odd = constants_benchmarks.waters_king_startup_poiseuille(np.linspace(-1.0, 1.0, 21), t, lam=1.0)
    np.testing.assert_allclose(wk_even["u_centerline"], wk_odd["u_centerline"], rtol=1e-14, atol=1e-14)

    ch_odd = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(
        ny=21, t_end=1.0, dt=0.01, method="bcf_hookean", n_fields=25, seed=3
    )
    assert ch_odd["u_final"].size == 22 and np.all(np.isfinite(ch_odd["u_centerline_hist"]))

    cav_a = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=14, ny=14, wi=2e-6, n_steps=40, dt=0.01)
    cav_b = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=14, ny=14, wi=1e-8, n_steps=40, dt=0.01)
    np.testing.assert_allclose(cav_a["u"], cav_b["u"], atol=1e-6)
    assert np.all(np.isfinite(cav_a["trC"])) and np.all(np.isfinite(cav_b["trC"]))


def test_nan_and_non_spd_guards_across_modules():
    import pytest

    with pytest.raises(ValueError):
        tensors_kinematics.convected_derivatives(np.full((2, 2), np.nan), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        tensors_kinematics.finger_cauchy_green_tensors(np.array([[np.inf, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        brownian_chains.rpy_mobility_tensor(np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]]), bead_radius_a=1.0)
    with pytest.raises(ValueError):
        brownian_chains.simulate_dumbbell_bd(lambda _t: np.zeros((3, 3)), np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        shear_banding_instabilities.pakdel_mckinley_criterion(1.0, -2.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        viscoplastic_admm.buckingham_reiner_exact_1d(np.array([-0.2, 0.5]), geometry="pipe")
    with pytest.raises(ValueError):
        microrheology_rheoml.fit_thermodynamic_tensor_rheoml(
            np.array([np.diag([-1.0, 1.0, 1.0]), np.eye(3)]), np.zeros((2, 3, 3))
        )
