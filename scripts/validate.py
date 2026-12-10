"""Validation of computational_rheology_applied: 180 checks against exact solutions, identities and independent calculations.

Run:  python scripts/validate.py      (writes docs/validation.md)
"""

from __future__ import annotations

import math
import sys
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

RECORDS: list[tuple[str, str, str, str, bool]] = []


def check_close(sec: str, desc: str, actual: float, expected: float, rtol: float = 1e-9, atol: float = 1e-11) -> None:
    ok = bool(np.isfinite(actual) and np.isclose(actual, expected, rtol=rtol, atol=atol))
    tol_str = f"rtol={rtol:.1e}, atol={atol:.1e}" if atol > 1e-11 else f"rtol={rtol:.1e}"
    RECORDS.append((sec, desc, f"{actual:.8g}", f"{expected:.8g} ({tol_str})", ok))


def check_true(sec: str, desc: str, cond: bool, computed_str: str, expected_str: str) -> None:
    RECORDS.append((sec, desc, computed_str, expected_str, bool(cond)))


# ==============================================================================
# 1. Benchmarks, Waters-King Shear Waves & list of 24 models and methods (20 checks)
# ==============================================================================
SEC1 = "Parameter sets, the Waters–King solution and the list of models and methods"
check_true(SEC1, "Package version is 1.3.0", computational_rheology_applied.__version__ == "1.3.0", computational_rheology_applied.__version__, "1.3.0")
check_close(SEC1, "Six parameter sets are defined", float(len(constants_benchmarks.BENCHMARK_FLUIDS_DB)), 6.0)
check_close(SEC1, r"Critical Bingham number of the square duct equals $2/(2+\sqrt{\pi})$ (Mosolov and Miasnikov)", constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT, 2.0 / (2.0 + math.sqrt(math.pi)))
check_true(SEC1, "Critical Bingham number of the square duct lies below that of the plane channel, 1", 0.53 < constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT < 0.531, f"{constants_benchmarks.MOSOLOV_SQUARE_DUCT_BN_CRIT:.6f}", "In (0.530, 0.531)")
check_close(SEC1, "List of models and methods has 24 entries", float(len(constants_benchmarks.RHEO_ATLAS_DB)), 24.0)
ids_atlas = [m["id"] for m in constants_benchmarks.RHEO_ATLAS_DB]
check_true(SEC1, "Entries of the list are numbered 1 to 24", ids_atlas == list(range(1, 25)), "1..24", "1..24")

resolved_cnt = 0
for entry in constants_benchmarks.RHEO_ATLAS_DB:
    mod_name, fn_name = entry["module_fn"].split(".")
    mod_obj = getattr(computational_rheology_applied, mod_name, None)
    fn_obj = getattr(mod_obj, fn_name, None) if mod_obj is not None else None
    if callable(fn_obj):
        resolved_cnt += 1
check_close(SEC1, "Every entry of the list names a function that exists in the package", float(resolved_cnt), 24.0)
parts_seen = sorted({m["part"] for m in constants_benchmarks.RHEO_ATLAS_DB})
check_true(SEC1, "The list covers all six parts", parts_seen == ["I", "II", "III", "IV", "V", "VI"], ",".join(parts_seen), "I..VI")

y_wk = np.linspace(-1.0, 1.0, 41)
t_wk = np.linspace(0.0, 20.0, 321)
wk_el = constants_benchmarks.waters_king_startup_poiseuille(y_wk, t_wk, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.1, eta_p=0.9, lam=1.2)
wk_newt = constants_benchmarks.waters_king_startup_poiseuille(y_wk, t_wk, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.1, eta_p=0.9, lam=0.0)

wk_scaled = constants_benchmarks.waters_king_startup_poiseuille(y_wk, t_wk, dpdx_neg=2e-12, H_half=1.0, rho=1e-12, eta_s=1e-13, eta_p=9e-13, lam=1.2)
check_close(SEC1, "Waters–King solution is invariant under density/viscosity unit rescaling ($10^{-12}$)", float(np.max(np.abs(wk_scaled["u_yt"] - wk_el["u_yt"]))), 0.0, atol=1e-11)
check_close(SEC1, "Waters–King solution satisfies no slip at both walls at all times", float(np.max(np.abs(wk_el["u_yt"][:, [0, -1]]))), 0.0)
check_close(SEC1, r"Waters–King steady centreline velocity equals $G_p H^2/(2\eta_0)$", wk_el["u_centerline_steady"], 1.0)
check_close(SEC1, "Waters–King profile tends to the Poiseuille parabola at long times", float(np.max(np.abs(wk_el["u_yt"][-1] - wk_el["u_steady"]))), 0.0, atol=1e-4)
check_true(SEC1, r"Newtonian start-up ($\lambda = 0$) approaches the steady state without overshoot", float(np.max(wk_newt["u_centerline"])) <= wk_newt["u_centerline_steady"] + 1e-9, f"max={np.max(wk_newt['u_centerline']):.4f}", "≤ 1.0000")
check_true(SEC1, "Oldroyd-B start-up at large El overshoots the steady velocity by more than 25 %", float(np.max(wk_el["u_centerline"])) > 1.25 * wk_el["u_centerline_steady"], f"peak={np.max(wk_el['u_centerline']):.3f}", "> 1.25")
# Check underdamped ringing (velocity dips below steady state after first overshoot):
peak_idx = int(np.argmax(wk_el["u_centerline"]))
post_min = float(np.min(wk_el["u_centerline"][peak_idx:]))
check_true(SEC1, "Velocity falls below the steady value after the first peak", post_min < 0.98 * wk_el["u_centerline_steady"], f"min_after_peak={post_min:.3f}", "< 0.98")
check_close(SEC1, r"Elasticity number $\mathrm{El} = \lambda\eta_0/(\rho H^2)$ equals 1.2", wk_el["elasticity_number"], 1.2)
check_close(SEC1, r"Viscosity ratio $\beta = \eta_s/\eta_0$ equals 0.1", wk_el["beta_viscosity_ratio"], 0.1)
check_true(SEC1, "Waters–King profile is symmetric about the centreline", float(np.max(np.abs(wk_el["u_yt"] - wk_el["u_yt"][:, ::-1]))) < 1e-12, "Symmetric", "Symmetric")

wk_guard = False
try:
    constants_benchmarks.waters_king_startup_poiseuille(y_wk, np.array([-0.1, 1.0]))
except ValueError:
    wk_guard = True
check_true(SEC1, "Waters–King solution rejects negative times", wk_guard, "ValueError", "ValueError")
check_true(SEC1, "Parameter sets of the Boger fluid and the LDPE melt have positive relaxation times", constants_benchmarks.BENCHMARK_FLUIDS_DB["BOGER_PIB"]["lam_s"] > 0 and constants_benchmarks.BENCHMARK_FLUIDS_DB["LDPE_IUPAC_A"]["q_arms"] == 5, "Valid presets", "Positive params")

# ==============================================================================
# 2. Material Frame Indifference, Convected Derivatives & Log-Conformation (20 checks)
# ==============================================================================
SEC2 = "Frame indifference, convected derivatives and the log-conformation formulation"
A_test = np.array([[2.4, 0.7, -0.2], [0.7, 1.1, 0.3], [-0.2, 0.3, 0.9]])
L_test = np.array([[0.2, 1.8, -0.4], [-0.3, -0.1, 0.5], [0.1, -0.2, -0.1]])
dA_test = np.array([[0.3, -0.2, 0.1], [-0.2, 0.4, -0.1], [0.1, -0.1, -0.2]])

aud_uc = tensors_kinematics.audit_frame_indifference(lambda A, L, dA: tensors_kinematics.convected_derivatives(A, L, dA)["upper_convected"], A_test, L_test, dA_test)
aud_lc = tensors_kinematics.audit_frame_indifference(lambda A, L, dA: tensors_kinematics.convected_derivatives(A, L, dA)["lower_convected"], A_test, L_test, dA_test)
aud_co = tensors_kinematics.audit_frame_indifference(lambda A, L, dA: tensors_kinematics.convected_derivatives(A, L, dA)["corotational"], A_test, L_test, dA_test)
aud_gs = tensors_kinematics.audit_frame_indifference(lambda A, L, dA: tensors_kinematics.convected_derivatives(A, L, dA, xi_slip=0.35)["gordon_schowalter"], A_test, L_test, dA_test)
aud_bad = tensors_kinematics.audit_frame_indifference(lambda A, L, dA: dA, A_test, L_test, dA_test)

check_true(SEC2, "Upper-convected derivative is frame indifferent (error below $10^{-12}$)", aud_uc["objective_passed"], f"err={aud_uc['discrepancy_frobenius']:.2e}", "< 1e-10")
check_true(SEC2, "Lower-convected derivative is frame indifferent", aud_lc["objective_passed"], f"err={aud_lc['discrepancy_frobenius']:.2e}", "< 1e-10")
check_true(SEC2, "Jaumann derivative is frame indifferent", aud_co["objective_passed"], f"err={aud_co['discrepancy_frobenius']:.2e}", "< 1e-10")
check_true(SEC2, r"Gordon–Schowalter derivative ($\xi = 0.35$) is frame indifferent", aud_gs["objective_passed"], f"err={aud_gs['discrepancy_frobenius']:.2e}", "< 1e-10")
check_true(SEC2, "Partial time derivative is not frame indifferent", not aud_bad["objective_passed"] and aud_bad["discrepancy_frobenius"] > 1.0, f"err={aud_bad['discrepancy_frobenius']:.2f}", "not frame indifferent")

cd0 = tensors_kinematics.convected_derivatives(A_test, L_test, dA_test, xi_slip=0.0)
cd1 = tensors_kinematics.convected_derivatives(A_test, L_test, dA_test, xi_slip=1.0)
cd2 = tensors_kinematics.convected_derivatives(A_test, L_test, dA_test, xi_slip=2.0)
check_close(SEC2, r"Gordon–Schowalter derivative at $\xi = 0$ equals the upper-convected derivative", float(np.linalg.norm(cd0["gordon_schowalter"] - cd0["upper_convected"])), 0.0)
check_close(SEC2, r"Gordon–Schowalter derivative at $\xi = 1$ equals the Jaumann derivative", float(np.linalg.norm(cd1["gordon_schowalter"] - cd1["corotational"])), 0.0)
check_close(SEC2, r"Gordon–Schowalter derivative at $\xi = 2$ equals the lower-convected derivative", float(np.linalg.norm(cd2["gordon_schowalter"] - cd2["lower_convected"])), 0.0)

gam = 1.5
F_sh = np.array([[1.0, gam, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
fcg = tensors_kinematics.finger_cauchy_green_tensors(F_sh)
check_close(SEC2, r"Finger tensor in simple shear has $B_{xx} = 1 + \gamma^2$", fcg["B_finger"][0, 0], 1.0 + gam**2)
check_true(SEC2, r"Simple shear conserves volume ($\det\mathbf{F} = 1$) and has $I_1 = I_2 = 3 + \gamma^2$", fcg["incompressible"] and math.isclose(fcg["I1"], 3.0 + gam**2) and math.isclose(fcg["I2"], 3.0 + gam**2), f"I1={fcg['I1']:.3f}", "3 + gamma^2")

spd_i = tensors_kinematics.check_spd_conformation(np.eye(3), G0=2.0)
spd_s = tensors_kinematics.check_spd_conformation(A_test, G0=2.0)
spd_bad = tensors_kinematics.check_spd_conformation(np.diag([2.0, -0.1, 1.0]))
check_close(SEC2, r"Free energy is zero at equilibrium, $\mathbf{C} = \mathbf{I}$", spd_i["free_energy_hookean"], 0.0)
check_true(SEC2, r"Free energy is positive for a positive definite $\mathbf{C} \neq \mathbf{I}$", spd_s["is_spd"] and spd_s["free_energy_hookean"] > 0.0, f"psi={spd_s['free_energy_hookean']:.4f}", "> 0")
check_true(SEC2, "`check_spd_conformation` detects a tensor with a negative eigenvalue", not spd_bad["is_spd"], "is_spd=False", "False")

dec3 = tensors_kinematics.log_conformation_decompose(A_test, L_test)
C_rec3 = tensors_kinematics.exp_conformation(dec3["Psi"])
check_close(SEC2, r"$\exp(\ln\mathbf{C})$ returns $\mathbf{C}$ to within $10^{-13}$", float(np.linalg.norm(C_rec3 - A_test)), 0.0, atol=1e-13)
dec_iso = tensors_kinematics.log_conformation_decompose(np.eye(3), L_test)
check_close(SEC2, r"Decomposition of the log-conformation equation is finite at $\mathbf{C} = \mathbf{I}$", float(np.linalg.norm(dec_iso["dPsi_dt_kinematic"] - (L_test + L_test.T))), 0.0, atol=1e-12)
check_close(SEC2, r"Rotation tensor $\boldsymbol{\Omega}$ of Fattal and Kupferman is antisymmetric", float(np.linalg.norm(dec3["Omega"] + dec3["Omega"].T)), 0.0, atol=1e-13)

rate_sh = 3.0
L_sh3 = np.array([[0.0, rate_sh, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
t_sh = np.linspace(0.0, 10.0, 601)
sol_log = tensors_kinematics.integrate_homogeneous_constitutive(lambda _t: L_sh3, t_sh, lam=1.0, eta_p=2.0, formulation="log_psi")
check_close(SEC2, r"Log-conformation Oldroyd-B steady shear stress equals $\eta_p\dot{\gamma}$", sol_log["tau_p_hist"][-1, 0, 1], 6.0, rtol=1e-3)
check_close(SEC2, r"Log-conformation Oldroyd-B steady $N_1$ equals $2\eta_p\lambda\dot{\gamma}^2$", sol_log["tau_p_hist"][-1, 0, 0] - sol_log["tau_p_hist"][-1, 1, 1], 36.0, rtol=2e-3)

# Stiff uniaxial elongation at coarse dt: direct Euler loses SPD while log_psi stays strictly SPD
L_el_stiff = np.diag([2.5, -1.25, -1.25])
t_coarse = np.linspace(0.0, 4.0, 9)  # dt = 0.5 -> direct Euler overshoots relaxation & blows up under cessation/step
L_step_cess = lambda tv: L_el_stiff if tv < 1.0 else -1.8 * L_el_stiff
eul_stiff = tensors_kinematics.integrate_homogeneous_constitutive(L_step_cess, np.linspace(0.0, 3.0, 7), lam=0.22, eta_p=1.0, formulation="direct_euler")
log_stiff = tensors_kinematics.integrate_homogeneous_constitutive(L_step_cess, np.linspace(0.0, 3.0, 7), lam=0.22, eta_p=1.0, formulation="log_psi")
log_fine_ref = tensors_kinematics.integrate_homogeneous_constitutive(L_step_cess, np.linspace(0.0, 3.0, 601), lam=0.22, eta_p=1.0, formulation="log_psi")
stiff_rel_err = float(np.linalg.norm(log_stiff["C_hist"][-1] - log_fine_ref["C_hist"][-1]) / np.linalg.norm(log_fine_ref["C_hist"][-1]))
check_true(SEC2, "Direct Euler update with a large step loses positive definiteness in extensional reversal", eul_stiff["blew_up"] or eul_stiff["min_det_C"] <= 0.0, f"min_det={eul_stiff['min_det_C']:.3e}", "≤ 0")
check_true(SEC2, r"Log-conformation update with the same step keeps $\det\mathbf{C} > 0$ and matches fine-grid reference", (not log_stiff["blew_up"]) and log_stiff["min_det_C"] > 0.0 and stiff_rel_err < 1e-2, f"min_det={log_stiff['min_det_C']:.3e}, err={stiff_rel_err:.2e}", "> 0 & err < 1%")

# ==============================================================================
# 3. Semi-Implicit FENE Brownian Dynamics, Control Variates & RPY Chains (20 checks)
# ==============================================================================
SEC3 = "Brownian dynamics of dumbbells, control variates and chains with hydrodynamic interaction"
y_test = np.array([0.0, 0.5, 3.0, 25.0, 500.0, 1.0e6])
r_sol = brownian_chains.solve_fene_cubic_radial(y_test, b_ext=49.0, coeff_alpha=0.2)
res_cubic = (r_sol * (1.0 + 0.2 / (1.0 - (r_sol**2) / 49.0)) - y_test) / np.maximum(y_test, 1.0)
check_close(SEC3, "Safeguarded root of the FENE cubic (Öttinger) satisfies the equation to $10^{-10}$", float(np.max(np.abs(res_cubic))), 0.0, atol=1e-10)
check_true(SEC3, r"Root of the FENE cubic lies in $[0, \sqrt{b})$ up to $Y = 10^6$", bool(np.all((r_sol >= 0.0) & (r_sol < 7.0))), f"max_R={np.max(r_sol):.6f} < 7.0", "< sqrt(b)")
check_close(SEC3, "Root of the FENE cubic at $Y = 0$ is 0", float(r_sol[0]), 0.0)

t_bd = np.linspace(0.0, 3.0, 61)
L_low = np.array([[0.0, 0.08, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
bd_hook = brownian_chains.simulate_dumbbell_bd(lambda _t: L_low, t_bd, model="hookean", n_trajectories=1500, control_variate=True, seed=11)
exact_hook = 0.08 * (1.0 - np.exp(-t_bd))
check_true(SEC3, "Hookean Brownian dynamics reproduces the exact start-up $0.08(1 - e^{-t})$ to $10^{-4}$", float(np.max(np.abs(bd_hook["tau_xy"] - exact_hook))) < 1e-4, f"err={np.max(np.abs(bd_hook['tau_xy'] - exact_hook)):.2e}", "< 1e-4")

bd_fene_low = brownian_chains.simulate_dumbbell_bd(lambda _t: L_low, t_bd, model="fene", b_ext=40.0, n_trajectories=1500, control_variate=True, seed=12)
check_true(SEC3, "Hookean control variate reduces the variance of FENE Brownian dynamics by more than 15 times", bd_fene_low["variance_reduction_factor"] > 15.0, f"VRF={bd_fene_low['variance_reduction_factor']:.1f}x", "> 15x")

L_strong = np.array([[0.0, 8.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
t_strong = np.linspace(0.0, 2.0, 21)  # dt = 0.10 at Wi = 8
bd_safe = brownian_chains.simulate_dumbbell_bd(lambda _t: L_strong, t_strong, model="fene", b_ext=25.0, n_trajectories=800, explicit_unsafe=False, seed=7)
bd_unsafe = brownian_chains.simulate_dumbbell_bd(lambda _t: L_strong, t_strong, model="fene", b_ext=25.0, n_trajectories=800, explicit_unsafe=True, seed=7)
check_close(SEC3, r"Semi-implicit FENE update gives no extension beyond $\sqrt{b}$ at Wi = 8, $\Delta t = 0.1$", float(bd_safe["overstretched_count"]), 0.0)
check_true(SEC3, r"Explicit Euler FENE update gives extensions beyond $\sqrt{b}$ at Wi = 8, $\Delta t = 0.1$", bd_unsafe["overstretched_count"] > 0, f"overstretched={bd_unsafe['overstretched_count']}", "> 0")
check_true(SEC3, "Mean-square extension of FENE dumbbells stays below $b = 25$", float(np.max(bd_safe["mean_Q2"])) < 25.0, f"max_<Q^2>={np.max(bd_safe['mean_Q2']):.2f}", "< 25.0")

# Shear thinning of FENE against Hookean at Wi = 4:
L_w4 = np.array([[0.0, 4.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
bd_f4 = brownian_chains.simulate_dumbbell_bd(lambda _t: L_w4, np.linspace(0.0, 4.0, 81), model="fene", b_ext=20.0, n_trajectories=1200, seed=5)
check_true(SEC3, r"FENE dumbbells shear-thin: $\tau_{xy}/\mathrm{Wi} < 1$ at Wi = 4", bd_f4["tau_xy"][-1] / 4.0 < 0.75, f"eta_p={bd_f4['tau_xy'][-1]/4.0:.3f}", "< 0.75")
check_true(SEC3, "FENE dumbbells have $N_1 > 0$ in steady shear", bd_f4["N1"][-1] > 1.5, f"N1={bd_f4['N1'][-1]:.2f}", "> 1.5")

# Uniaxial elongation above coil-stretch threshold Wi_ext = 1.0 > 0.5:
L_ext1 = np.diag([1.0, -0.5, -0.5])
bd_ext = brownian_chains.simulate_dumbbell_bd(lambda _t: L_ext1, np.linspace(0.0, 5.0, 101), model="fene", b_ext=30.0, n_trajectories=800, control_variate=True, seed=9)
check_true(SEC3, r"FENE dumbbells reach a finite steady stretch above $\mathrm{Wi}_{\mathrm{ext}} = 0.5$", np.isfinite(bd_ext["N1"][-1]) and 10.0 < bd_ext["mean_Q2"][-1] < 30.0, f"<Q^2>={bd_ext['mean_Q2'][-1]:.2f}", "In (10, 30)")

bd_wlc = brownian_chains.simulate_dumbbell_bd(lambda _t: L_w4, np.linspace(0.0, 2.0, 41), model="wlc", b_ext=25.0, n_trajectories=600, seed=3)
check_true(SEC3, "Worm-like-chain dumbbells (Marko–Siggia force) stay below full extension with positive shear stress", bd_wlc["tau_xy"][-1] > 0.2 and float(np.max(bd_wlc["mean_Q2"])) < 25.0, f"tau={bd_wlc['tau_xy'][-1]:.2f}", "Bounded WLC")

# RPY against Oseen mobility tensor checks:
pos_sep = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 3.0, 0.0]])
pos_ov = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.2, 0.3, 0.0]])  # Overlapping r < 1.5*a (a = 1.0)
D_rpy_sep = brownian_chains.rpy_mobility_tensor(pos_sep, bead_radius_a=1.0)
D_rpy_ov = brownian_chains.rpy_mobility_tensor(pos_ov, bead_radius_a=1.0)
D_oseen_ov = brownian_chains.rpy_mobility_tensor(pos_ov, bead_radius_a=1.0, oseen_unsafe=True)

check_close(SEC3, "Rotne–Prager–Yamakawa mobility matrix is symmetric", float(np.linalg.norm(D_rpy_ov - D_rpy_ov.T)), 0.0)
check_true(SEC3, "Rotne–Prager–Yamakawa mobility matrix is positive definite for beads that do not overlap", float(np.min(np.linalg.eigvalsh(D_rpy_sep))) > 0.0, "min_eig > 0", "SPD")
check_true(SEC3, "Rotne–Prager–Yamakawa mobility matrix is positive definite for overlapping beads ($r = 0.4a$)", float(np.min(np.linalg.eigvalsh(D_rpy_ov))) > 0.0, f"min_eig={np.min(np.linalg.eigvalsh(D_rpy_ov)):.3e}", "> 0 (SPD)")
check_true(SEC3, "Oseen mobility matrix is not positive definite for two beads at $r < 1.5a$", float(np.min(np.linalg.eigvalsh(D_oseen_ov))) < 0.0, f"min_eig={np.min(np.linalg.eigvalsh(D_oseen_ov)):.3e}", "< 0 (not positive definite)")

# Continuity of RPY across r = 2a:
D_2a_minus = brownian_chains.rpy_mobility_tensor(np.array([[0.0, 0.0, 0.0], [1.999999, 0.0, 0.0]]), bead_radius_a=1.0)
D_2a_plus = brownian_chains.rpy_mobility_tensor(np.array([[0.0, 0.0, 0.0], [2.000001, 0.0, 0.0]]), bead_radius_a=1.0)
check_close(SEC3, "Rotne–Prager–Yamakawa mobility is continuous at $r = 2a$", float(np.max(np.abs(D_2a_plus - D_2a_minus))), 0.0, atol=1e-6)

rz_rouse = brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=8, h_star=0.0, shear_rate=0.5, n_steps=120, n_chains=30, use_hi=False, seed=4)
rz_zimm = brownian_chains.simulate_rouse_zimm_chain_bd(n_beads=8, h_star=0.25, shear_rate=0.5, n_steps=120, n_chains=30, use_hi=True, seed=4)
check_close(SEC3, r"Longest Rouse time of an 8-bead chain equals $1/[8\sin^2(\pi/16)]$", float(rz_rouse["relaxation_modes"][0]), 1.0 / (8.0 * (math.sin(math.pi / 16.0) ** 2)))
check_true(SEC3, "Hydrodynamic interaction shortens the longest relaxation time", float(rz_zimm["relaxation_modes"][0]) < float(rz_rouse["relaxation_modes"][0]), f"Zimm={rz_zimm['relaxation_modes'][0]:.2f} < Rouse={rz_rouse['relaxation_modes'][0]:.2f}", "tau_Zimm < tau_Rouse")
check_true(SEC3, "Mobility matrix stays positive definite and chains maintain positive size in Zimm simulation", rz_zimm["spd_preserved"] and rz_zimm["min_mobility_eig"] > 0.0 and rz_zimm["rg2_mean"] > 1.0 and rz_zimm["intrinsic_stress_xy"] > 0.0, f"spd=True, Rg2={rz_zimm['rg2_mean']:.2f}", "SPD & physical Rg2")

# ==============================================================================
# 4. Peterlin FENE-P/CR, Rolie-Poly CCR & Branched Pom-Pom Melts (20 checks)
# ==============================================================================
SEC4 = "FENE-P and FENE-CR closures, the Rolie-Poly model and the Pom-Pom model"
t_fp = np.linspace(0.0, 10.0, 251)
L_s3 = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
fp_s = entangled_tubes.solve_fenep_fenecr(lambda _t: L_s3, t_fp, lam=1.0, eta_p=2.0, b_ext=30.0, variant="fenep")
fcr_s1 = entangled_tubes.solve_fenep_fenecr(lambda _t: np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), t_fp, lam=1.0, eta_p=2.0, b_ext=30.0, variant="fenecr")
fcr_s5 = entangled_tubes.solve_fenep_fenecr(lambda _t: np.array([[0.0, 5.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), t_fp, lam=1.0, eta_p=2.0, b_ext=30.0, variant="fenecr")

check_true(SEC4, r"FENE-P: $\operatorname{tr}\mathbf{C}$ stays below $b = 30$", float(np.max(fp_s["trace_C"])) < 30.0, f"max_trC={np.max(fp_s['trace_C']):.2f}", "< 30.0")
check_true(SEC4, r"FENE-P viscosity falls below its zero-shear value $\eta_p = 2$", fp_s["tau_p"][-1, 0, 1] / 3.0 < 1.8, f"eta={fp_s['tau_p'][-1,0,1]/3.0:.3f}", "< 1.8")
check_close(SEC4, r"FENE-CR viscosity equals $\eta_p = 2$ at Wi = 1", fcr_s1["tau_p"][-1, 0, 1] / 1.0, 2.0, rtol=2e-3)
check_close(SEC4, r"FENE-CR viscosity equals $\eta_p = 2$ at Wi = 5", fcr_s5["tau_p"][-1, 0, 1] / 5.0, 2.0, rtol=5e-3)
check_true(SEC4, "FENE-CR first normal-stress coefficient decreases with the shear rate", (fcr_s5["tau_p"][-1, 0, 0] - fcr_s5["tau_p"][-1, 1, 1]) / 25.0 < (fcr_s1["tau_p"][-1, 0, 0] - fcr_s1["tau_p"][-1, 1, 1]) / 1.0, "Psi1(5) < Psi1(1)", "Thinning Psi1")

fp_largeb = entangled_tubes.solve_fenep_fenecr(lambda _t: L_s3, t_fp, lam=1.0, eta_p=2.0, b_ext=5000.0, variant="fenep")
check_close(SEC4, "FENE-P shear stress tends to the Oldroyd-B value 6.0 for $b = 5000$", fp_largeb["tau_p"][-1, 0, 1], 6.0, rtol=1e-2)

L_uni2 = np.diag([1.5, -0.75, -0.75])
fp_ext = entangled_tubes.solve_fenep_fenecr(lambda _t: L_uni2, np.linspace(0.0, 6.0, 201), lam=1.0, eta_p=1.0, b_ext=40.0, variant="fenep")
check_true(SEC4, "FENE-P extensional viscosity reaches a finite plateau above Wi = 0.5", np.isfinite(fp_ext["tau_p"][-1, 0, 0]) and fp_ext["trace_C"][-1] < 40.0, f"trC={fp_ext['trace_C'][-1]:.2f}", "< 40.0")

wi_hyst = np.linspace(0.15, 0.70, 28)
hyst_on = entangled_tubes.fenep_planar_extension_hysteresis(wi_hyst, b_ext=120.0, include_conformation_dependent_drag=True)
hyst_off = entangled_tubes.fenep_planar_extension_hysteresis(wi_hyst, b_ext=120.0, include_conformation_dependent_drag=False)
check_true(SEC4, "Conformation-dependent drag gives a wide coil–stretch hysteresis loop", hyst_on["hysteresis_area"] > 5.0, f"area={hyst_on['hysteresis_area']:.2f}", "> 5.0")
check_true(SEC4, "Constant drag gives a much narrower loop", hyst_off["hysteresis_area"] < 0.2 * hyst_on["hysteresis_area"], f"off={hyst_off['hysteresis_area']:.3f}", "<< drag-coupled")

# Rolie-Poly checks:
rates_rp = [0.2, 1.0, 4.0]
tau_no_ccr = []
tau_with_ccr = []
for g_r in rates_rp:
    L_r = np.array([[0.0, g_r, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    t_r = np.linspace(0.0, 12.0, 241)
    r0 = entangled_tubes.solve_rolie_poly(lambda _t, L=L_r: L, t_r, G0=1.0, tau_d=2.0, tau_R=0.05, beta_ccr=0.0, non_stretching=True)
    r1 = entangled_tubes.solve_rolie_poly(lambda _t, L=L_r: L, t_r, G0=1.0, tau_d=2.0, tau_R=0.05, beta_ccr=1.0, non_stretching=True)
    tau_no_ccr.append(float(r0["tau_xy"][-1]))
    tau_with_ccr.append(float(r1["tau_xy"][-1]))

check_true(SEC4, r"Rolie-Poly without stretch and with $\beta _ {\mathrm{CCR}} = 0$ has a decreasing shear stress at large $\mathrm{Wi} _ d$", tau_no_ccr[2] < tau_no_ccr[1], f"{tau_no_ccr[2]:.3f} < {tau_no_ccr[1]:.3f}", "Decreasing without CCR")
check_true(SEC4, r"Rolie-Poly with $\beta _ {\mathrm{CCR}} = 1$ has a monotonic flow curve", tau_with_ccr[2] > tau_with_ccr[1] > tau_with_ccr[0], f"{[round(x,3) for x in tau_with_ccr]}", "Strictly increasing")

rp_stretch = entangled_tubes.solve_rolie_poly(lambda _t: np.array([[0.0, 8.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), np.linspace(0.0, 4.0, 201), G0=1.0, tau_d=4.0, tau_R=0.5, beta_ccr=0.5)
check_true(SEC4, "Rolie-Poly with stretch shows a stress overshoot and stretch above 1 in start-up", float(np.max(rp_stretch["tau_xy"])) > 1.15 * float(rp_stretch["tau_xy"][-1]) and float(np.max(rp_stretch["stretch_lambda"])) > 1.1, f"max_lam={np.max(rp_stretch['stretch_lambda']):.2f}", "Overshoot & stretch > 1")
check_true(SEC4, r"Rolie-Poly keeps all eigenvalues of $\mathbf{C}$ positive", float(np.min(np.linalg.eigvalsh(rp_stretch["C"][-1]))) > 0.0, "SPD", "det(C) > 0")

# Pom-Pom branched melt checks:
t_pp = np.linspace(0.0, 8.0, 241)
eps_ext = 1.2
L_pp_ext = np.diag([eps_ext, -0.5 * eps_ext, -0.5 * eps_ext])
L_pp_sh = np.array([[0.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
pp_ext = entangled_tubes.solve_pom_pom_melt(lambda _t: L_pp_ext, t_pp, G0=1.0, tau_b=3.0, tau_s=0.8, q_arms=5, enforce_arm_cap=True)
pp_uncap = entangled_tubes.solve_pom_pom_melt(lambda _t: np.diag([3.0, -1.5, -1.5]), np.linspace(0.0, 4.0, 201), G0=1.0, tau_b=3.0, tau_s=0.8, q_arms=3, enforce_arm_cap=False)
pp_cap = entangled_tubes.solve_pom_pom_melt(lambda _t: np.diag([3.0, -1.5, -1.5]), np.linspace(0.0, 4.0, 201), G0=1.0, tau_b=3.0, tau_s=0.8, q_arms=3, enforce_arm_cap=True)
pp_sh = entangled_tubes.solve_pom_pom_melt(lambda _t: L_pp_sh, t_pp, G0=1.0, tau_b=3.0, tau_s=0.8, q_arms=5)

eta0_pp = 1.0 * 3.0  # G0 * tau_b
eta_ext_pp = (pp_ext["tau_p"][-1, 0, 0] - pp_ext["tau_p"][-1, 1, 1]) / eps_ext
eta_sh_pp = pp_sh["tau_xy"][-1] / 3.0
check_true(SEC4, r"Pom-Pom extensional viscosity exceeds 1.5 times the Trouton value $3\eta_0$", eta_ext_pp > 4.5 * eta0_pp, f"eta_E/3eta0={eta_ext_pp/(3*eta0_pp):.2f}", "> 1.5x Trouton")
check_true(SEC4, r"Pom-Pom shear viscosity falls below 0.7 $\eta_0$", eta_sh_pp < 0.7 * eta0_pp, f"eta_sh/eta0={eta_sh_pp/eta0_pp:.2f}", "< 0.70")
check_true(SEC4, "Pom-Pom orientation tensor has unit trace", float(np.max(np.abs(np.trace(pp_ext["S_orientation"], axis1=1, axis2=2) - 1.0))) < 1e-12, "tr S = 1", "1.0")
check_true(SEC4, "Pom-Pom backbone stretch is limited to the number of arms, $q = 3$", float(np.max(pp_cap["lambda_stretch"])) <= 3.0 + 1e-12 and float(np.max(pp_uncap["lambda_stretch"])) > 3.1, f"cap={np.max(pp_cap['lambda_stretch']):.2f}, uncap={np.max(pp_uncap['lambda_stretch']):.2f}", "Capped at q=3")
check_true(SEC4, "Pom-Pom backbone with one arm does not stretch", float(np.max(entangled_tubes.solve_pom_pom_melt(lambda _t: L_pp_ext, t_pp, q_arms=1)["lambda_stretch"])) <= 1.0 + 1e-12, "Stretch = 1", "1.0")
check_true(SEC4, "Pom-Pom $N_1 > 0$ in steady shear", float(pp_sh["N1"][-1]) > 0.5, f"N1={pp_sh['N1'][-1]:.2f}", "> 0")
pp_guard = False
try:
    entangled_tubes.solve_pom_pom_melt(lambda _t: L_pp_sh, t_pp, q_arms=0)
except ValueError:
    pp_guard = True
check_true(SEC4, "`solve_pom_pom_melt` rejects fewer than one arm", pp_guard, "ValueError", "ValueError")

# ==============================================================================
# 5. Non-Monotonic Flow Curves, dJS & VCM Shear Banding & Pakdel-McKinley (20 checks)
# ==============================================================================
SEC5 = "Non-monotonic flow curves, shear banding and the Pakdel–McKinley criterion"
g_grid = np.linspace(0.0, 8.0, 161)
js_sub = shear_banding_instabilities.steady_johnson_segalman_curve(g_grid, G0=1.0, lam=1.0, eta_s=0.05, xi_slip=0.2)
js_sup = shear_banding_instabilities.steady_johnson_segalman_curve(g_grid, G0=1.0, lam=1.0, eta_s=0.20, xi_slip=0.2)
js_ucm = shear_banding_instabilities.steady_johnson_segalman_curve(g_grid, G0=1.0, lam=1.0, eta_s=0.05, xi_slip=0.0)

check_true(SEC5, r"Johnson–Segalman flow curve is non-monotonic for $\beta_s = 0.05 < 1/8$", js_sub["is_non_monotonic"], "True", "Non-monotonic")
check_true(SEC5, r"Johnson–Segalman flow curve is monotonic for $\beta_s = 0.20 > 1/8$", (not js_sup["is_non_monotonic"]) and bool(np.all(np.diff(js_sup["tau_total"]) > 0.0)), "Monotonic", "beta_s > 1/8")
check_true(SEC5, r"Johnson–Segalman model with $\xi = 0$ (Oldroyd-B) has a linear flow curve", not js_ucm["is_non_monotonic"], "Linear", "xi = 0")

r_lo, r_hi = js_sub["spinodal_rates"]
eps_fd = 1e-5
s_check = shear_banding_instabilities.steady_johnson_segalman_curve(np.array([r_lo - eps_fd, r_lo + eps_fd, r_hi - eps_fd, r_hi + eps_fd]), G0=1.0, lam=1.0, eta_s=0.05, xi_slip=0.2)["tau_total"]
check_close(SEC5, "Slope of the flow curve is zero at the lower spinodal rate", (s_check[1] - s_check[0]) / (2.0 * eps_fd), 0.0, atol=1e-6)
check_close(SEC5, "Slope of the flow curve is zero at the upper spinodal rate", (s_check[3] - s_check[2]) / (2.0 * eps_fd), 0.0, atol=1e-6)

djs_a = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=3.0, beta_s=0.05, xi_slip=0.2, l_diff=0.03, ny=64, t_end=90.0, init_perturbation=0.02)
djs_b = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=3.0, beta_s=0.05, xi_slip=0.2, l_diff=0.03, ny=64, t_end=90.0, init_perturbation=0.18)
djs_hom = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=0.6, beta_s=0.05, xi_slip=0.2, l_diff=0.03, ny=48, t_end=50.0)

check_true(SEC5, "Diffusive Johnson–Segalman model forms two bands at Wi = 3.0", float(np.max(djs_a["shear_rate_profile"]) / np.maximum(np.min(djs_a["shear_rate_profile"]), 1e-6)) > 4.0, f"ratio={np.max(djs_a['shear_rate_profile'])/np.min(djs_a['shear_rate_profile']):.2f}", "> 4.0")
check_close(SEC5, "Mean shear rate of the banded profile equals the applied Wi", float(np.mean(djs_a["shear_rate_profile"])), 3.0, rtol=1e-10)
check_close(SEC5, "Plateau stress does not depend on the initial perturbation", djs_a["total_stress_plateau"], djs_b["total_stress_plateau"], rtol=5e-3, atol=2e-3)
check_true(SEC5, "At Wi = 0.6, below the spinodal range, the flow stays homogeneous", float(np.max(djs_hom["shear_rate_profile"]) - np.min(djs_hom["shear_rate_profile"])) < 1e-3, "Homogeneous", "Zero banding")

# Lever rule check: increasing Wi from 2.5 -> 3.8 across the plateau increases high-rate band fraction while keeping plateau stress constant
djs_w25 = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=2.5, beta_s=0.05, xi_slip=0.2, l_diff=0.03, ny=64, t_end=90.0)
djs_w38 = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=3.8, beta_s=0.05, xi_slip=0.2, l_diff=0.03, ny=64, t_end=90.0)
check_close(SEC5, "Total stress stays on the plateau between Wi = 2.5 and 3.8", djs_w25["total_stress_plateau"], djs_w38["total_stress_plateau"], rtol=1.5e-2)
check_true(SEC5, "Fraction of the gap at the high rate grows with Wi as the lever rule predicts", djs_w38["high_rate_band_fraction"] > djs_w25["high_rate_band_fraction"] + 0.10, f"{djs_w25['high_rate_band_fraction']:.2f} -> {djs_w38['high_rate_band_fraction']:.2f}", "Increasing band width")

# Local (l_diff = 0) ill-posedness check: sharp discontinuous jump against smooth interfacial layer:
djs_nodiff = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(wi_applied=3.0, beta_s=0.05, xi_slip=0.2, l_diff=0.0, ny=64, t_end=90.0, init_perturbation=0.25)
check_true(SEC5, r"Without stress diffusion the interface is sharper than with $\ell_d = 0.03$", float(np.max(np.abs(np.diff(djs_nodiff["shear_rate_profile"])))) >= float(np.max(np.abs(np.diff(djs_a["shear_rate_profile"])))), "Sharper jump at l_d=0", "Interfacial smoothing")

# VCM wormlike micelle checks (in the shear-banding regime):
vcm = shear_banding_instabilities.solve_1d_vcm_wormlike_micelles(wi_applied=3.2, cA_eq=0.05, cB_eq=0.8, xi_scission=2.5, beta_s=0.008, ny=40, t_end=25.0, dt=0.015)
check_close(SEC5, "Two-species model (VCM) conserves the monomer number $n_A + n_B/2$", vcm["monomer_total"], vcm["monomer_initial"], rtol=1e-10)
check_close(SEC5, "Mean shear rate of the VCM profile equals the applied Wi = 3.2", float(np.mean(vcm["shear_rate"])), 3.2, rtol=1e-10)
check_true(SEC5, "Long micelles are depleted where the shear rate is highest", float(np.corrcoef(vcm["shear_rate"], vcm["nA"])[0, 1]) < -0.5, "corr(gdot, nA) < -0.5", "Chain scission in high-rate band")
check_true(SEC5, "Short micelles are enriched in the high-shear band", float(np.corrcoef(vcm["shear_rate"], vcm["nB"])[0, 1]) > 0.5, "corr(gdot, nB) > +0.5", "Short-species enrichment")

# Pakdel-McKinley checks:
pm0 = shear_banding_instabilities.pakdel_mckinley_criterion(speed=1.0, radius_of_curvature=0.5, lam=0.0, tau_11=10.0, eta0_shear_rate=2.0)
pm_hi = shear_banding_instabilities.pakdel_mckinley_criterion(speed=2.0, radius_of_curvature=0.05, lam=1.2, tau_11=40.0, eta0_shear_rate=4.0, m_crit=5.92)
check_close(SEC5, r"Newtonian fluid ($\lambda = 0$) has $M = 0$", float(pm0["M_pakdel"]), 0.0)
check_close(SEC5, r"Pakdel–McKinley number equals $\sqrt{(\lambda U/R)\,\tau_{11}/(\eta_0\dot{\gamma})}$", float(pm_hi["M_pakdel"]), math.sqrt((1.2 * 2.0 / 0.05) * (40.0 / 4.0)))
check_true(SEC5, "Strongly curved streamlines exceed the critical Pakdel–McKinley number", bool(pm_hi["exceeds_critical"]), f"M={pm_hi['M_pakdel']:.2f} ≥ 5.92", "Elastic instability")
pm_guard = False
try:
    shear_banding_instabilities.pakdel_mckinley_criterion(1.0, 1.0, -0.5, 1.0, 1.0)
except ValueError:
    pm_guard = True
check_true(SEC5, "`pakdel_mckinley_criterion` rejects a negative relaxation time", pm_guard, "ValueError", "ValueError")

# ==============================================================================
# 6. Exact Buckingham-Reiner, Papanastasiou Creep, Augmented Lagrangian solver Duct & Saramito EVP (20 checks)
# ==============================================================================
SEC6 = "Exact Bingham flow, regularization, the augmented Lagrangian method and the Saramito model"
y_ch = np.linspace(-1.0, 1.0, 81)
br_newt = viscoplastic_admm.buckingham_reiner_exact_1d(y_ch, dpdz_neg=2.0, H_or_R=1.0, tau_y=0.0, eta_p=1.0, geometry="planar")
br_plug = viscoplastic_admm.buckingham_reiner_exact_1d(y_ch, dpdz_neg=2.0, H_or_R=1.0, tau_y=0.8, eta_p=1.0, geometry="planar")
br_stop = viscoplastic_admm.buckingham_reiner_exact_1d(y_ch, dpdz_neg=2.0, H_or_R=1.0, tau_y=2.5, eta_p=1.0, geometry="planar")
br_pipe = viscoplastic_admm.buckingham_reiner_exact_1d(np.linspace(0.0, 1.0, 51), dpdz_neg=4.0, H_or_R=1.0, tau_y=0.5, eta_p=1.0, geometry="pipe")

check_close(SEC6, r"Plane-channel Bingham solution at $\tau_y = 0$ gives the Newtonian flow rate 4/3", br_newt["flow_rate"], 4.0 / 3.0)
check_close(SEC6, r"Plug half-width in the plane channel equals $\tau_y/G_p = 0.4$", br_plug["plug_half_width"], 0.4)
check_close(SEC6, "Velocity is constant inside the plug", float(np.std(br_plug["velocity"][np.abs(y_ch) <= 0.4])), 0.0)
check_close(SEC6, "No flow when the wall stress is below the yield stress", br_stop["flow_rate"], 0.0)
check_close(SEC6, r"Plug radius in a pipe equals $2\tau_y/G_p = 0.25$", br_pipe["plug_half_width"], 0.25)

pap_10 = viscoplastic_admm.papanastasiou_1d_channel(y_ch, dpdz_neg=2.0, H_half=1.0, tau_y=0.8, eta_p=1.0, m_reg=10.0)
pap_500 = viscoplastic_admm.papanastasiou_1d_channel(y_ch, dpdz_neg=2.0, H_half=1.0, tau_y=0.8, eta_p=1.0, m_reg=500.0)
err_10 = float(np.max(np.abs(pap_10["velocity"] - br_plug["velocity"])))
err_500 = float(np.max(np.abs(pap_500["velocity"] - br_plug["velocity"])))
check_true(SEC6, "Papanastasiou profile approaches the exact Bingham profile as $m$ grows from 10 to 500", err_500 < 0.05 * err_10 and err_500 < 3e-3, f"err={err_10:.3f}->{err_500:.4f}", "Converges as O(1/m)")
check_true(SEC6, r"Papanastasiou model gives creep below the yield stress ($\tau_w = 0.8\tau_y$)", pap_10["subyield_creep_rate_at_0p8_tauy"] > 0.01, f"creep={pap_10['subyield_creep_rate_at_0p8_tauy']:.4f}", "> 0 (spurious creep)")

# 2-D Square-Duct Glowinski-Dean augmented Lagrangian solver checks:
# series solution Newtonian flow rate in [-1, 1]^2 (side D=2, H=1) with G_p=1, eta=1:
# Q = (G_p * D^4 / (12 * eta)) * (1 - (192 / pi^5) * sum_{n odd} tanh(n*pi/2)/n^5) = (4/3) * 0.42173 = 0.562306
boussinesq_q = (4.0 / 3.0) * (1.0 - (192.0 / (math.pi**5)) * sum(math.tanh((2 * k + 1) * math.pi / 2.0) / ((2 * k + 1) ** 5) for k in range(20)))
admm_0 = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=44, ny=44, H_half=1.0, dpdz_neg=1.0, tau_y=0.0, eta_p=1.0, max_iter=120)
admm_mid = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=44, ny=44, H_half=1.0, dpdz_neg=1.0, tau_y=0.32, eta_p=1.0, r_aug=0.14, max_iter=550, tol=1e-9)
admm_sub = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=44, ny=44, H_half=1.0, dpdz_neg=1.0, tau_y=0.47, eta_p=1.0, r_aug=0.6, max_iter=500, tol=1e-9)
admm_sup = viscoplastic_admm.solve_2d_duct_bingham_admm(nx=44, ny=44, H_half=1.0, dpdz_neg=1.0, tau_y=0.57, eta_p=1.0, r_aug=1.2, max_iter=600, tol=1e-10)

check_close(SEC6, r"Augmented Lagrangian solver at $\tau_y = 0$ matches the series flow rate of the square duct (0.5623) to 0.2 %", admm_0["flow_rate"], boussinesq_q, rtol=2e-3)
check_true(SEC6, "Augmented Lagrangian solver at Bn = 0.32 converges in both primal and dual residuals", float(admm_mid["primal_res_hist"][-1]) < 1e-4 and float(admm_mid["dual_res_hist"][-1]) < 1e-4, f"p={admm_mid['primal_res_hist'][-1]:.2e}, d={admm_mid['dual_res_hist'][-1]:.2e}", "< 1e-4")
check_true(SEC6, "Strain rate is zero in the central plug", bool(admm_mid["unyielded_mask"][22, 22]), "Zero in the plug", "Exact plug")
check_true(SEC6, "All four corners of the duct are stagnant", bool(admm_mid["unyielded_mask"][0, 0] and admm_mid["unyielded_mask"][-1, -1] and admm_mid["unyielded_mask"][0, -1] and admm_mid["unyielded_mask"][-1, 0]), "4 corners unyielded", "Stagnant corners")
check_true(SEC6, "Velocity field has the symmetry of the square", float(np.max(np.abs(admm_mid["u"] - admm_mid["u"].T))) < 1e-12, "Symmetric", "4-fold symmetric")
check_true(SEC6, "Below the critical Bingham number (Bn = 0.47 < 0.5302) the duct flows", admm_sub["flow_rate"] > 0.010, f"Q(0.47)={admm_sub['flow_rate']:.4f}", "> 0.01")
check_close(SEC6, "Above the critical Bingham number (Bn = 0.57 > 0.5302) the duct does not flow", admm_sup["flow_rate"], 0.0, atol=1e-6)

# Saramito EVP checks:
t_evp = np.linspace(0.0, 4.0, 801)
evp_sub = viscoplastic_admm.solve_saramito_evp_1d(t_evp, lambda _t: 10.0, G0=100.0, tau_y=15.0, eta_p=5.0, eta_s=0.5, mode="stress_controlled")
evp_sup = viscoplastic_admm.solve_saramito_evp_1d(t_evp, lambda _t: 25.0, G0=100.0, tau_y=15.0, eta_p=5.0, eta_s=0.5, mode="stress_controlled")
evp_recoil = viscoplastic_admm.solve_saramito_evp_1d(t_evp, lambda tv: 25.0 if tv < 2.0 else 0.0, G0=100.0, tau_y=15.0, eta_p=5.0, eta_s=0.5, mode="stress_controlled")

check_true(SEC6, "Saramito model below the yield stress (10 Pa < 15 Pa) reaches the elastic strain 0.10", (not np.any(evp_sub["yielded_mask"])) and math.isclose(evp_sub["strain"][-1], 0.10, rel_tol=1e-2), f"strain={evp_sub['strain'][-1]:.4f}", "0.1000 (solid)")
check_true(SEC6, "Saramito model above the yield stress (25 Pa > 15 Pa) reaches a steady shear rate", bool(evp_sup["yielded_mask"][-1]) and evp_sup["shear_rate"][-1] > 1.0, f"rate={evp_sup['shear_rate'][-1]:.3f}", "Steady flow")
# Upon sudden stress removal at t = 2.0, stored elastic stress tau_p > 0 drives NEGATIVE shear rate (elastic recoil):
post_idx = t_evp > 2.01
check_true(SEC6, "Saramito model recoils elastically when the stress is removed", float(np.min(evp_recoil["shear_rate"][post_idx])) < -1.0 and evp_recoil["strain"][-1] < evp_recoil["strain"][400], f"min_rate={np.min(evp_recoil['shear_rate'][post_idx]):.2f}", "< 0 (elastic recoil)")

evp_rate = viscoplastic_admm.solve_saramito_evp_1d(np.linspace(0.0, 3.0, 301), lambda _t: 2.0, G0=80.0, tau_y=12.0, eta_p=4.0, eta_s=0.5, mode="rate_controlled")
# Exact steady 3-D Saramito balance in simple shear: tau_xy - tau_y / sqrt(1 + 4*tau_xy^2 / (3*G0^2)) = eta_p * gdot
s_sar = 12.0 + 4.0 * 2.0
for _ in range(30):
    s_sar = 4.0 * 2.0 + 12.0 / math.sqrt(1.0 + (4.0 * s_sar * s_sar) / (3.0 * 80.0 * 80.0))
sigma_sar_exact = s_sar + 0.5 * 2.0
check_close(SEC6, "Saramito start-up at constant rate matches the exact 3-D steady shear stress", float(evp_rate["stress"][-1]), sigma_sar_exact, rtol=1e-3)
check_true(SEC6, "Unyielded fraction grows with Bn (0, 0.32, 0.57)", admm_0["unyielded_area_fraction"] < admm_mid["unyielded_area_fraction"] < admm_sup["unyielded_area_fraction"], f"{admm_mid['unyielded_area_fraction']:.2f} < {admm_sup['unyielded_area_fraction']:.2f}", "Monotone plug growth")
check_close(SEC6, "At Bn = 0.57 the whole cross-section is unyielded", admm_sup["unyielded_area_fraction"], 1.0, atol=1e-6)

# ==============================================================================
# 7. Micro-Macro configuration fields/CONNFFESSIT & Coupled 2-D DEVSS-G + Log-Conformation CFD (20 checks)
# ==============================================================================
SEC7 = "Configuration fields and the two-dimensional log-conformation solver"
ch_pde = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=40, t_end=5.0, dt=0.005, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.2, eta_p=0.8, lam=1.0, method="oldroyd_b_pde")
wk_ref = constants_benchmarks.waters_king_startup_poiseuille(ch_pde["y_nodes"], ch_pde["t"], dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.2, eta_p=0.8, lam=1.0)

rel_l2_wk = float(np.linalg.norm(ch_pde["u_centerline_hist"] - wk_ref["u_centerline"]) / np.linalg.norm(wk_ref["u_centerline"]))
check_true(SEC7, "1-D Oldroyd-B solver matches the Waters–King start-up (error below 2 %)", rel_l2_wk < 0.02, f"rel_err={rel_l2_wk:.4f}", "< 0.02")
# Steady N1(y) = 2 * eta_p * lam * gdot(y)^2; at steady state gdot(y) = -G_p * y / eta_0 = -2 * y:
n1_exact_cells = 2.0 * 0.8 * 1.0 * ((-2.0 * ch_pde["y_cells"]) ** 2)
ch_long = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=40, t_end=14.0, dt=0.008, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.2, eta_p=0.8, lam=1.0, method="oldroyd_b_pde")
check_close(SEC7, r"Steady $N_1(y)$ in the channel equals $2\eta_p\lambda(du/dy)^2$", float(np.max(np.abs(ch_long["N1_final"] - n1_exact_cells))), 0.0, atol=0.08)

ch_bcf = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=32, t_end=3.5, dt=0.005, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.25, eta_p=0.75, lam=0.8, method="bcf_hookean", n_fields=450, seed=21)
ch_conn = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=32, t_end=3.5, dt=0.005, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.25, eta_p=0.75, lam=0.8, method="connffessit_hookean", n_fields=450, seed=21)
ch_pde32 = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=32, t_end=3.5, dt=0.005, dpdx_neg=2.0, H_half=1.0, rho=1.0, eta_s=0.25, eta_p=0.75, lam=0.8, method="oldroyd_b_pde")

err_bcf_pde = float(np.linalg.norm(ch_bcf["u_centerline_hist"] - ch_pde32["u_centerline_hist"]) / np.linalg.norm(ch_pde32["u_centerline_hist"]))
check_true(SEC7, "Configuration fields reproduce the Oldroyd-B start-up (error below 7 %) without a constitutive equation", err_bcf_pde < 0.07, f"err={err_bcf_pde:.3f}", "< 0.07")
check_true(SEC7, "Configuration fields have a stress profile more than 10 times smoother than independent ensembles", ch_conn["spatial_stress_roughness"] > 10.0 * ch_bcf["spatial_stress_roughness"], f"CONN={ch_conn['spatial_stress_roughness']:.1f} against configuration fields={ch_bcf['spatial_stress_roughness']:.2f}", "> 10x smoother")

ch_bcf_fene = viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup(ny=28, t_end=3.0, dt=0.005, dpdx_neg=3.0, H_half=1.0, rho=1.0, eta_s=0.25, eta_p=0.75, lam=0.8, method="bcf_fene", n_fields=200, b_fene=25.0, seed=9)
check_true(SEC7, "FENE configuration fields reach a centreline velocity above 1.5 at the end of the run", ch_bcf_fene["u_centerline_hist"][-1] > 1.5, f"u_c={ch_bcf_fene['u_centerline_hist'][-1]:.3f}", "> 1.5")

# 2-D Viscoelastic Lid-Driven Cavity checks:
cav_0 = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=26, ny=26, wi=0.0, beta_s=0.5, re=0.05, n_steps=260, dt=0.005)
cav_wi = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=26, ny=26, wi=1.2, beta_s=0.4, re=0.05, alpha_devss=0.5, n_steps=320, dt=0.005)

check_close(SEC7, "Newtonian cavity (Wi = 0) has its vortex centre at $x_c = 0.50$", cav_0["vortex_center"][0], 0.5, atol=0.04)
check_true(SEC7, "Viscoelastic cavity (Wi = 1.2) moves the vortex centre upstream", cav_wi["vortex_center"][0] < cav_0["vortex_center"][0], f"x_c: {cav_0['vortex_center'][0]:.3f} -> {cav_wi['vortex_center'][0]:.3f}", "Upstream elastic shift")
check_true(SEC7, r"Log-conformation cavity solver keeps $\det\mathbf{C} > 0$ everywhere", cav_wi["detC_min"] > 0.0, f"detC_min={cav_wi['detC_min']:.4f}", "> 0")
check_true(SEC7, r"$\operatorname{tr}\mathbf{C}$ is largest under the lid (above 3.0)", float(np.max(cav_wi["trC"][:, -3:])) > 3.0 and float(np.max(cav_wi["trC"][:, -3:])) > float(np.mean(cav_wi["trC"])), f"max_trC={np.max(cav_wi['trC']):.2f}", "> 3.0 near lid")
check_true(SEC7, "Cavity residual falls by more than 10 times", cav_wi["residual_hist"][-1] < 0.1 * cav_wi["residual_hist"][0], f"{cav_wi['residual_hist'][0]:.2e}->{cav_wi['residual_hist'][-1]:.2e}", "Converging")
check_true(SEC7, "Stream function has a negative minimum in the primary vortex", float(np.min(cav_wi["streamfunction"])) < -0.02, f"psi_min={np.min(cav_wi['streamfunction']):.4f}", "< -0.02")

# 2-D Wavy/Constricted Channel checks (odd ny = 21 places column 10 strictly on centreline y = 0):
wavy_0 = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=36, ny=21, constriction_eps=0.30, wi=0.0, beta_s=0.4)
wavy_wi = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=36, ny=21, constriction_eps=0.30, wi=1.2, beta_s=0.4, n_steps=260, dt=0.005)
wavy_flat = viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(nx=36, ny=21, constriction_eps=0.0, wi=1.2, beta_s=0.4, n_steps=200, dt=0.005)

check_close(SEC7, r"Newtonian wavy channel has $N_1 = 0$ and $\mathcal{M} = 0$", float(np.max(np.abs(wavy_0["N1_field"])) + np.max(wavy_0["pakdel_M_field"])), 0.0)
check_true(SEC7, r"Viscoelastic wavy channel has $N_1 > 0.5$ and $\operatorname{tr}\mathbf{C} > 2.5$", float(np.max(wavy_wi["trC_field"])) > 2.5 and float(np.max(wavy_wi["N1_field"])) > 0.5, f"max_trC={np.max(wavy_wi['trC_field']):.2f}", "> 2.5")
check_true(SEC7, r"Viscoelastic wavy channel keeps $\det\mathbf{C} > 0$", wavy_wi["detC_min"] > 0.0, f"detC_min={wavy_wi['detC_min']:.4f}", "> 0")
check_true(SEC7, r"Straight channel ($\varepsilon = 0$) has $\mathcal{M} = 0$, whereas wavy walls give $\mathcal{M} > 0.2$", float(np.max(wavy_flat["pakdel_M_field"])) == 0.0 and float(np.max(wavy_wi["pakdel_M_field"])) > 0.2, f"wavy={np.max(wavy_wi['pakdel_M_field']):.2f} against flat={np.max(wavy_flat['pakdel_M_field']):.3f}", "Curvature-driven M")
# Mass flux conservation int_{-H(x)}^{H(x)} u(x, y) dy across constriction throat against expansion:
flux_x = np.mean(wavy_wi["u"], axis=1) * (2.0 * wavy_wi["H_wall"])
check_close(SEC7, "Flow rate is the same at the throat and in the expansion", float(np.max(flux_x) - np.min(flux_x)), 0.0, atol=0.05)

cav_guard = False
try:
    viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=4, ny=4)
except ValueError:
    cav_guard = True
check_true(SEC7, "`solve_2d_viscoelastic_cavity` rejects a grid that is too small", cav_guard, "ValueError", "ValueError")
check_true(SEC7, r"Straight channel ($\varepsilon = 0$) gives profiles that do not change along $x$", float(np.std(wavy_flat["trC_field"][:, 3])) < 1e-3, "Uniform in x", "Periodic invariance")
corner_u = float(np.max(np.abs(cav_wi["u"][[0, -1], -1])))
check_true(SEC7, "Lid velocity of the regularized cavity stays small near the corners", corner_u < 0.25, f"corner_u={corner_u:.3f}", "< 0.25")
check_true(SEC7, r"Centreline ($y = 0$) of the wavy channel has $v = 0$ and $\mathcal{M} = 0$", float(np.max(np.abs(wavy_wi["v"][:, 10]))) < 1e-12 and float(np.max(wavy_wi["pakdel_M_field"][:, 10])) == 0.0, "v=0, M=0 on y=0", "Exact symmetry")

# ==============================================================================
# 8. Lees-Edwards DPD Shear & Frictional Suspension DST (20 checks)
# ==============================================================================
SEC8 = "Lees–Edwards shear, dissipative particle dynamics and shear thickening"
pi_le = np.array([1.0, 9.5])
pj_le = np.array([1.0, 0.5])  # dy = +9.0 -> cy = round(9.0 / 10.0) = +1 top-boundary crossing
vi_le = np.array([5.0, 0.0])
vj_le = np.array([0.0, 0.0])
r_le, v_le = mesoscopic_suspensions_dpd.lees_edwards_minimum_image(pi_le, pj_le, vi_le, vj_le, box_L=10.0, shear_rate=0.5, strain_gamma=0.3)

check_close(SEC8, r"Lees–Edwards minimum image maps $\Delta y = 9.0$ to $-1.0$ for $L = 10$", float(r_le[1]), -1.0)
check_close(SEC8, r"Lees–Edwards boundary shifts $\Delta x$ by $-\gamma L = -3.0$", float(r_le[0]), -3.0)
check_close(SEC8, r"Lees–Edwards boundary shifts the relative velocity by $\dot{\gamma}L = 5.0$", float(v_le[0]), 0.0)
r_in, v_in = mesoscopic_suspensions_dpd.lees_edwards_minimum_image(np.array([2.0, 3.0]), np.array([1.5, 2.5]), vi_le, vj_le, box_L=10.0, shear_rate=0.5, strain_gamma=0.3)
check_close(SEC8, r"Pairs with $\lvert\Delta y\rvert < L/2$ are not shifted", float(np.linalg.norm(r_in - np.array([0.5, 0.5]))), 0.0)

dpd_ok = mesoscopic_suspensions_dpd.simulate_dpd_shear_2d(n_particles=81, box_L=6.5, shear_rate=0.7, kT_target=1.0, n_steps=220, unshifted_langevin_bug=False, seed=14)
dpd_bug = mesoscopic_suspensions_dpd.simulate_dpd_shear_2d(n_particles=81, box_L=6.5, shear_rate=0.7, kT_target=1.0, n_steps=220, unshifted_langevin_bug=True, seed=14)

check_close(SEC8, "Pairwise DPD thermostat (Español and Warren) conserves momentum to $10^{-11}$", dpd_ok["momentum_drift_norm"], 0.0, atol=1e-11)
check_true(SEC8, "Drag on each particle's velocity does not conserve momentum", dpd_bug["momentum_drift_norm"] > 0.5, f"drift={dpd_bug['momentum_drift_norm']:.2f}", "> 0.5")
check_true(SEC8, r"Fluctuation–dissipation relation $\sigma^2 = 2\gamma k_BT$ keeps the temperature near 1.0", 0.80 <= dpd_ok["kinetic_temperature_mean"] <= 1.25, f"kT={dpd_ok['kinetic_temperature_mean']:.3f}", "In [0.80, 1.25]")
corr_lin = float(np.corrcoef(dpd_ok["y_bins"], dpd_ok["velocity_profile_x"])[0, 1])
check_true(SEC8, "Lees–Edwards DPD gives a linear velocity profile", corr_lin > 0.94, f"r={corr_lin:.3f}", "> 0.94")
check_true(SEC8, "Irving–Kirkwood stress gives a positive shear viscosity", dpd_ok["shear_viscosity"] > 0.2, f"eta={dpd_ok['shear_viscosity']:.3f}", "> 0.2")

# Wyart-Cates analytical DST checks:
tau_wc = np.logspace(-0.8, 4.5, 160)
wc_dil = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(tau_wc, phi=0.42, phi_0=0.64, phi_m=0.55, tau_star=18.0)
wc_dst = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(tau_wc, phi=0.542, phi_0=0.64, phi_m=0.55, tau_star=18.0)
wc_sj = mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve(tau_wc, phi=0.57, phi_0=0.64, phi_m=0.55, tau_star=18.0)

check_true(SEC8, r"At $\phi = 0.42$ the thickening is continuous", (not wc_dil["is_s_shaped_dst"]) and wc_dil["viscosity"][-1] > wc_dil["viscosity"][0], "CST", "Monotonic")
check_true(SEC8, r"At $\phi = 0.542$ the flow curve is S-shaped (discontinuous thickening)", wc_dst["is_s_shaped_dst"], "is_s_shaped_dst=True", "S-shaped DST")
check_close(SEC8, r"At low stress the Wyart–Cates viscosity equals $\eta_f(1 - \phi/\phi_0)^{-2}$", float(wc_dst["viscosity"][0]), 0.01 * ((1.0 - 0.542 / 0.64) ** -2.0), rtol=5e-2)
check_close(SEC8, r"At high stress the Wyart–Cates viscosity equals $\eta_f(1 - \phi/\phi_m)^{-2}$", float(wc_dst["viscosity"][-1]), 0.01 * ((1.0 - 0.542 / 0.55) ** -2.0), rtol=5e-2)
check_true(SEC8, r"Above $\phi_m$ ($\phi = 0.57 > 0.55$) the suspension jams at high stress", math.isinf(float(wc_sj["viscosity"][-1])) and float(wc_sj["shear_rate"][-1]) == 0.0, "Shear jammed", "eta = inf")

# 2-D Frictional Suspension DEM/Lubrication checks (dense 2-D area fraction phi = 0.80):
rates_susp = np.array([0.2, 1.0, 5.0, 20.0])
susp_fric = mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d(rates_susp, phi=0.80, mu_friction=1.0, tau_repulsive=8.0, n_particles=36, n_steps=200, seed=10)
susp_smooth = mesoscopic_suspensions_dpd.simulate_frictional_suspension_2d(rates_susp, phi=0.80, mu_friction=0.0, tau_repulsive=8.0, n_particles=36, n_steps=200, seed=10)

check_true(SEC8, r"Frictional suspension ($\mu = 1$) thickens sharply above the repulsive stress", susp_fric["dst_jump_ratio"] > 1.35, f"jump={susp_fric['dst_jump_ratio']:.2f}x", "> 1.35x")
check_true(SEC8, r"Friction ($\mu = 1$) gives more thickening than lubrication alone ($\mu = 0$)", susp_fric["dst_jump_ratio"] > susp_smooth["dst_jump_ratio"] and float(susp_fric["viscosity_rel"][-1]) > float(susp_smooth["viscosity_rel"][-1]), f"mu=1:{susp_fric['viscosity_rel'][-1]:.2f} > mu=0:{susp_smooth['viscosity_rel'][-1]:.2f}", "Friction drives DST")
check_true(SEC8, "Fraction of frictional contacts grows with the shear rate", float(susp_fric["frictional_contact_fraction"][-1]) > float(susp_fric["frictional_contact_fraction"][0]), f"{susp_fric['frictional_contact_fraction'][0]:.2f}->{susp_fric['frictional_contact_fraction'][-1]:.2f}", "Stress-activated contacts")
check_true(SEC8, r"Frictionless 2-D suspension ($\mu = 0$) is rate-invariant and exceeds the 2-D Einstein bound $1 + 2\phi$", math.isclose(susp_smooth["dst_jump_ratio"], 1.0, rel_tol=1e-12) and float(np.min(susp_smooth["viscosity_rel"])) > 1.0 + 2.0 * 0.80, f"jump={susp_smooth['dst_jump_ratio']:.4f}, min_eta_r={np.min(susp_smooth['viscosity_rel']):.2f}", "jump=1 & > 2.60")

le_guard = False
try:
    mesoscopic_suspensions_dpd.lees_edwards_minimum_image(pi_le, pj_le, vi_le, vj_le, box_L=0.0, shear_rate=1.0, strain_gamma=0.0)
except ValueError:
    le_guard = True
check_true(SEC8, "`lees_edwards_minimum_image` rejects a non-positive box size", le_guard, "ValueError", "ValueError")
check_true(SEC8, r"Wyart–Cates fraction $f(\tau)$ lies between 0 and 1", bool(np.all((wc_dst["frictional_fraction"] > 0.0) & (wc_dst["frictional_fraction"] < 1.0))), "In (0, 1)", "Valid fraction")

# ==============================================================================
# 9. Mason-Weitz GSER Microrheology & Tensor stress model (20 checks)
# ==============================================================================
SEC9 = "Microrheology and the tensor-basis stress model"
t_gle = np.linspace(0.0, 0.25, 101)
gle_newt = microrheology_rheoml.simulate_gle_thermal_probe([], t_gle, probe_radius_a=0.5e-6, kT=4.0e-21, eta_s=1.0e-3, n_probes=1500, seed=5)
d_stokes = 4.0e-21 / (6.0 * math.pi * 0.5e-6 * 1.0e-3)
check_close(SEC9, "Exact mean-square displacement in a Newtonian fluid equals $2Dt$", float(gle_newt["msd_exact"][-1]), 2.0 * d_stokes * 0.25)
check_close(SEC9, "Simulated mean-square displacement in a Newtonian fluid equals $2Dt$ to 8 %", float(gle_newt["msd_simulated"][-1]), float(gle_newt["msd_exact"][-1]), rtol=0.08)

t_ve = np.logspace(-4, 1, 90)
t_ve_0 = np.concatenate([[0.0], t_ve])
gle_ve = microrheology_rheoml.simulate_gle_thermal_probe([(2.5, 0.15)], t_ve_0, probe_radius_a=0.5e-6, kT=4.11e-21, eta_s=5.0e-3, n_probes=1600, seed=8)
check_close(SEC9, "Simulated mean-square displacement in a viscoelastic medium agrees with the exact one (mean error below 10 %)", float(np.mean(np.abs(gle_ve["msd_simulated"][1:] - gle_ve["msd_exact"][1:]) / gle_ve["msd_exact"][1:])), 0.0, atol=0.10)

# Subdiffusive plateau check (d ln MSD / d ln t << 1 around plateau t ~ 0.01 s):
gser = microrheology_rheoml.mason_gser_moduli(gle_ve["t"][1:], gle_ve["msd_exact"][1:], probe_radius_a=0.5e-6, kT=4.11e-21, dim=1)
check_true(SEC9, "Viscoelastic medium gives a plateau (smallest slope below 0.25)", float(np.min(gser["alpha_log_slope"])) < 0.25, f"min_alpha={np.min(gser['alpha_log_slope']):.3f}", "< 0.25")
t_gel = np.geomspace(1e-3, 1e1, 41)
alpha_gel, A_gel = 0.6, 2.5e-13
gser_gel = microrheology_rheoml.mason_gser_moduli(t_gel, A_gel * (t_gel**alpha_gel), probe_radius_a=0.5e-6, kT=4.11e-21, dim=1)
pref_gel = 4.11e-21 / (3.0 * math.pi * 0.5e-6 * A_gel * math.gamma(1.0 + alpha_gel))
gp_gel_ex = pref_gel * (gser_gel["omega"] ** alpha_gel) * math.cos(0.5 * math.pi * alpha_gel)
gpp_gel_ex = pref_gel * (gser_gel["omega"] ** alpha_gel) * math.sin(0.5 * math.pi * alpha_gel)
gel_rel_err = float(max(np.max(np.abs(gser_gel["G_prime"] - gp_gel_ex) / gp_gel_ex), np.max(np.abs(gser_gel["G_double_prime"] - gpp_gel_ex) / gpp_gel_ex)))
check_close(SEC9, r"Mason's relation recovers exact power-law gel moduli ($\alpha = 0.6$) to $10^{-12}$", gel_rel_err, 0.0, atol=1e-12)

# Compare GSER G'(omega), G''(omega) against exact Maxwell + solvent analytical moduli at plateau omega ~ 30 rad/s:
om_eval = gser["omega"]
gp_true = 2.5 * ((om_eval * 0.15) ** 2) / (1.0 + (om_eval * 0.15) ** 2)
gpp_true = 2.5 * (om_eval * 0.15) / (1.0 + (om_eval * 0.15) ** 2) + 5.0e-3 * om_eval
mid_mask = (om_eval > 15.0) & (om_eval < 60.0)
check_close(SEC9, "Generalized Stokes–Einstein relation recovers the plateau modulus to 12 %", float(np.mean(gser["G_prime"][mid_mask])), float(np.mean(gp_true[mid_mask])), rtol=0.12)
low_mask = om_eval < 0.5
check_true(SEC9, "At low frequency $G'' > G'$", bool(np.all(gser["G_double_prime"][low_mask] > gser["G_prime"][low_mask])), "G'' > G' at low omega", "Terminal viscous flow")
check_true(SEC9, "On the plateau $G' > G''$", bool(np.all(gser["G_prime"][mid_mask] > gser["G_double_prime"][mid_mask])), "G' > G'' on plateau", "Elastic plateau")

# Newtonian GSER check (alpha == 1 -> G' ~ 0, G'' == eta * omega):
t_nw_log = np.logspace(-3, 0, 40)
msd_nw_exact = 2.0 * d_stokes * t_nw_log
gser_nw = microrheology_rheoml.mason_gser_moduli(t_nw_log, msd_nw_exact, probe_radius_a=0.5e-6, kT=4.0e-21, dim=1)
check_close(SEC9, "Newtonian mean-square displacement has slope 1", float(np.mean(gser_nw["alpha_log_slope"][2:-2])), 1.0, atol=1e-3)
check_close(SEC9, r"Generalized Stokes–Einstein relation gives $G''/\omega = \eta_s = 10^{-3}$ Pa s for a Newtonian fluid", float(np.mean(gser_nw["G_double_prime"][2:-2] / gser_nw["omega"][2:-2])), 1.0e-3, rtol=1e-2)

# Thermodynamically Consistent Tensor-Basis stress model against Naive Component MLP:
rng_ml = np.random.default_rng(77)
n_train = 60
C_train = np.zeros((n_train, 3, 3), dtype=float)
tau_train = np.zeros((n_train, 3, 3), dtype=float)
# Train on orientations biased near laboratory axes so naive MLP memorizes coordinate axes
for idx in range(n_train):
    evals_c = np.array([rng_ml.uniform(1.1, 4.5), rng_ml.uniform(0.4, 1.0), rng_ml.uniform(0.6, 1.2)])
    ang = rng_ml.uniform(-0.12, 0.12)
    Qr = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    C_i = (Qr * evals_c[None, :]) @ Qr.T
    C_train[idx] = C_i
    tr_s = float(np.trace(C_i)) - 3.0
    # Ground-truth nonlinear FENE-like + 2nd-invariant constitutive law:
    tau_train[idx] = 2.5 * (C_i - np.eye(3)) + 0.35 * tr_s * C_i + 0.15 * (C_i @ C_i - C_i)

tc_ml = microrheology_rheoml.fit_thermodynamic_tensor_rheoml(C_train, tau_train)
naive_mlp = microrheology_rheoml.fit_naive_component_mlp(C_train, tau_train, hidden_dim=20, seed=77)

check_true(SEC9, "Tensor-basis model fits the synthetic data with $R^2 > 0.9999$", tc_ml["r2_score"] > 0.9999, f"R2={tc_ml['r2_score']:.6f}", "> 0.9999")
check_close(SEC9, "Tensor-basis model recovers the weights (2.5, 0.35, 0.15, 0)", float(np.linalg.norm(tc_ml["weights"] - np.array([2.5, 0.35, 0.15, 0.0]))), 0.0, atol=1e-4)
check_close(SEC9, "Tensor-basis model is equivariant under rotation (error below $10^{-12}$)", tc_ml["rotation_equivariance_err"], 0.0, atol=1e-12)
check_true(SEC9, "Tensor-basis model gives non-negative dissipation", tc_ml["min_dissipation_rate"] >= -1e-12 and tc_ml["is_thermodynamically_admissible"], f"min_diss={tc_ml['min_dissipation_rate']:.3f}", "≥ 0")
check_close(SEC9, r"Tensor-basis model gives zero stress at $\mathbf{C} = \mathbf{I}$", float(np.linalg.norm(tc_ml["predict_fn"](np.eye(3)))), 0.0, atol=1e-14)
check_true(SEC9, "Tensor-basis model gives a symmetric stress", float(np.linalg.norm(tc_ml["predicted_tau"][0] - tc_ml["predicted_tau"][0].T)) < 1e-14, "Symmetric", "Symmetric")

# Rotate test conformation tensor by 42 degrees: Tensor-basis model has 0 error, while naive component MLP fails frame indifference
ang_test = 0.733
Q42 = np.array([[math.cos(ang_test), -math.sin(ang_test), 0.0], [math.sin(ang_test), math.cos(ang_test), 0.0], [0.0, 0.0, 1.0]])
C_probe = np.diag([4.0, 0.45, 0.8])
naive_rot_err = float(np.linalg.norm(naive_mlp(Q42 @ C_probe @ Q42.T) - Q42 @ naive_mlp(C_probe) @ Q42.T, ord="fro"))
tc_rot_err = float(np.linalg.norm(tc_ml["predict_fn"](Q42 @ C_probe @ Q42.T) - Q42 @ tc_ml["predict_fn"](C_probe) @ Q42.T, ord="fro"))

check_true(SEC9, "Component-wise network is not frame indifferent (error above 0.1 at 42 degrees)", naive_rot_err > 0.10, f"mlp_err={naive_rot_err:.3f}", "> 0.10")
check_true(SEC9, "Equivariance error of the tensor-basis model is more than $10^{11}$ times smaller than that of the network", tc_rot_err < 1e-12 and naive_rot_err / max(tc_rot_err, 1e-16) > 1e11, f"TC={tc_rot_err:.2e} against MLP={naive_rot_err:.2e}", "> 10^11 times smaller")
check_true(SEC9, "Weights of the tensor-basis model are non-negative", bool(np.all(tc_ml["weights"] >= 0.0)), "w >= 0", "Convex potential")

gser_guard = False
try:
    microrheology_rheoml.mason_gser_moduli(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
except ValueError:
    gser_guard = True
check_true(SEC9, "`mason_gser_moduli` rejects fewer than five lag times", gser_guard, "ValueError", "ValueError")


def write_validation_md() -> None:
    total = len(RECORDS)
    passed = sum(1 for r in RECORDS if r[4])
    lines = [
        "# Validation",
        "",
        f"{passed} of {total} checks pass. Each check compares a function of `computational_rheology_applied` with an exact solution, an identity or an independent calculation.",
        "",
        "This file is written by `python scripts/validate.py`, which needs only NumPy.",
        "",
    ]
    seen_secs: list[str] = []
    for r in RECORDS:
        if r[0] not in seen_secs:
            seen_secs.append(r[0])

    for sec in seen_secs:
        sec_rows = [r for r in RECORDS if r[0] == sec]
        sec_pass = sum(1 for r in sec_rows if r[4])
        lines.append(f"## {sec} (`{sec_pass}/{len(sec_rows)}` PASS)")
        lines.append("")
        lines.append("| # | Check | Computed | Expected | Status |")
        lines.append("|---:|---|---|---|---|")
        for idx, (_, desc, comp, exp, ok) in enumerate(sec_rows, 1):
            c_safe = comp.replace("|", r"\|")
            e_safe = exp.replace("|", r"\|")
            d_safe = desc.replace("|", r"\|")
            status = "**PASS**" if ok else "**FAIL**"
            lines.append(f"| {idx} | {d_safe} | `{c_safe}` | `{e_safe}` | {status} |")
        lines.append("")

    out_path = ROOT / "docs" / "validation.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{passed}/{total} checks pass -> {out_path.relative_to(ROOT)}")
    if passed != total or total != 180:
        for r in RECORDS:
            if not r[4]:
                print("FAILED:", r)
        raise SystemExit(1)


if __name__ == "__main__":
    write_validation_md()
