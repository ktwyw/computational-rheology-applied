"""Unit tests of the nine modules of engcomprheo, one per lecture, and the 180 checks of scripts/validate.py."""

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

import engcomprheo
from engcomprheo import (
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


class EngcomprheoValidationTest(unittest.TestCase):
    def test_00_frame_indifference_and_convected_derivatives(self) -> None:
        self.assertEqual(engcomprheo.__version__, "1.0.0")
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

    def test_17_all_180_validation_checks_and_notebooks(self) -> None:
        ns = runpy.run_path(str(ROOT / "scripts" / "validate.py"))
        records = ns["RECORDS"]
        self.assertEqual(len(records), 180)
        self.assertTrue(all(r[4] for r in records))
        nb_files = sorted((ROOT / "notebooks").glob("*.ipynb"))
        sol_files = sorted((ROOT / "solutions").glob("*.ipynb"))
        if nb_files or sol_files:
            self.assertEqual(len(nb_files), 18)
            self.assertEqual(len(sol_files), 18)
        self.assertTrue(math.isfinite(float(records[0][4])))


if __name__ == "__main__":
    unittest.main()


def test_plotting_palette_is_applied():
    import matplotlib as mpl
    from matplotlib.colors import to_hex

    from engcomprheo.plotting import PALETTE, use_style

    use_style()
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    assert cycle[:3] == [PALETTE["blue"], PALETTE["red"], PALETTE["green"]]
    assert to_hex("r").lower() == PALETTE["red"].lower()


def test_zimm_relaxation_times_follow_the_three_halves_law():
    taus = [brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=n, h_star=0.25, n_steps=1, n_chains=1, use_hi=True)
            ["relaxation_modes"][0] for n in (64, 128, 256)]
    slope = np.polyfit(np.log([64, 128, 256]), np.log(taus), 1)[0]
    assert abs(slope - 1.5) < 0.02
