"""Assumed parameter sets, the Waters-King start-up solution, the critical Bingham number of a square duct, and the list of the 24 models and methods."""

from __future__ import annotations

import math

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float

# Exact Mosolov & Miasnikov (1965) critical Bingham number in a 2-D square duct [-H, H]^2 (half-width H):
# Flow vanishes identically across the entire duct iff Bn = tau_y / (|-dp/dz| * H) >= 2 / (2 + sqrt(pi)).
MOSOLOV_SQUARE_DUCT_BN_CRIT: float = 2.0 / (2.0 + math.sqrt(math.pi))

# Six canonical benchmark materials spanning dilute elastic solutions, linear/branched melts, micelles & yield gels:
BENCHMARK_FLUIDS_DB: dict[str, dict] = {
    "BOGER_PIB": {
        "description": "Constant-viscosity polyisobutylene/polybutene Boger elastic fluid at 25 C",
        "model": "Oldroyd-B",
        "eta_s_Pas": 1.20,
        "eta_p_Pas": 1.80,
        "lam_s": 0.45,
        "rho_kgm3": 890.0,
    },
    "PS_MELT_RP": {
        "description": "Monodisperse entangled polystyrene melt at 170 C (Rolie-Poly)",
        "model": "Rolie-Poly",
        "G0_Pa": 2.0e5,
        "tau_d_s": 12.0,
        "tau_R_s": 0.35,
        "beta_ccr": 0.50,
        "delta_ccr": -0.50,
        "Z_entanglements": 34,
    },
    "LDPE_IUPAC_A": {
        "description": "Long-chain branched LDPE IUPAC Melt A benchmark mode at 150 C (Pom-Pom)",
        "model": "Pom-Pom",
        "G0_Pa": 1.5e4,
        "tau_b_s": 4.0,
        "tau_s_s": 0.60,
        "q_arms": 5,
    },
    "WLM_CPYCL": {
        "description": "Wormlike micellar CPyCl/NaSal (100/60 mM) shear-banding solution at 25 C (dJS / two-species scission)",
        "model": "dJS / two-species scission",
        "G0_Pa": 32.0,
        "lam_s": 0.65,
        "eta_s_Pas": 0.04,
        "xi_slip": 0.20,
        "l_diff_m": 3.5e-5,
    },
    "CARBOPOL_EVP": {
        "description": "Carbopol 940 elastoviscoplastic yield-stress microgel at 25 C",
        "model": "Saramito EVP / Herschel-Bulkley",
        "tau_y_Pa": 45.0,
        "G0_Pa": 380.0,
        "K_hb_Pasn": 12.0,
        "n_hb": 0.42,
        "eta_s_Pas": 0.50,
    },
    "SILICA_DST": {
        "description": "Concentrated frictional silica/cornstarch suspension exhibiting DST",
        "model": "Wyart-Cates / Frictional Lubrication",
        "phi": 0.54,
        "phi_0_frictionless": 0.64,
        "phi_m_frictional": 0.55,
        "tau_star_Pa": 18.0,
        "eta_f_Pas": 0.01,
    },
}

# The 24 models and methods listed in docs/atlas.md:
RHEO_ATLAS_DB: list[dict] = [
    {
        "id": 1,
        "part": "I",
        "name": "Frame indifference",
        "lecture": "00",
        "module_fn": "tensors_kinematics.audit_frame_indifference",
        "groups": "Wi, De",
        "invariant": "Q(t) T(t) Q(t)^T invariant under rigid-body spin W_frame",
    },
    {
        "id": 2,
        "part": "I",
        "name": "Convected derivatives",
        "lecture": "00",
        "module_fn": "tensors_kinematics.convected_derivatives",
        "groups": "Wi, xi",
        "invariant": "N2 / N1 = -xi / 2 in steady simple shear",
    },
    {
        "id": 3,
        "part": "I",
        "name": "Positive-definite conformation and free energy",
        "lecture": "01",
        "module_fn": "tensors_kinematics.check_spd_conformation",
        "groups": "Wi",
        "invariant": "det(C) > 0 and psi(C) = (G_0/2)(tr C - ln det C - d) >= 0",
    },
    {
        "id": 4,
        "part": "I",
        "name": "Log-conformation decomposition",
        "lecture": "02",
        "module_fn": "tensors_kinematics.log_conformation_decompose",
        "groups": "Wi >> 1",
        "invariant": "L = Omega + B + N C^-1 guarantees C = exp(Psi) is strictly SPD",
    },
    {
        "id": 5,
        "part": "II",
        "name": "Semi-implicit FENE step",
        "lecture": "03",
        "module_fn": "brownian_chains.solve_fene_cubic_radial",
        "groups": "Wi, b = Q0^2/(kT/H)",
        "invariant": "Unique cubic root R in [0, sqrt(b)) prevents Q >= Q0 for all dt > 0",
    },
    {
        "id": 6,
        "part": "II",
        "name": "Control variate for the stress",
        "lecture": "04",
        "module_fn": "brownian_chains.simulate_dumbbell_bd",
        "groups": "Wi << 1",
        "invariant": "Coupled Wiener noise cancels O(1) thermal stress fluctuations",
    },
    {
        "id": 7,
        "part": "II",
        "name": "Rotne–Prager–Yamakawa mobility",
        "lecture": "05",
        "module_fn": "brownian_chains.rpy_mobility_tensor",
        "groups": "h* = a / sqrt(pi kT / H)",
        "invariant": "Symmetric positive-definite 3N x 3N mobility for all distinct r_ij > 0 (PSD at overlap)",
    },
    {
        "id": 8,
        "part": "II",
        "name": "Rouse and Zimm relaxation times",
        "lecture": "05",
        "module_fn": "brownian_chains.simulate_rouse_zimm_chain_bd",
        "groups": "De_1, h*",
        "invariant": "tau_1 scales from N^2 (free-draining Rouse) to N^(3/2) (Zimm HI)",
    },
    {
        "id": 9,
        "part": "III",
        "name": "FENE-P and FENE-CR closures",
        "lecture": "06",
        "module_fn": "entangled_tubes.solve_fenep_fenecr",
        "groups": "Wi, b",
        "invariant": "Pre-averaging f(tr C) creates transient overshoot against exact FENE BD",
    },
    {
        "id": 10,
        "part": "III",
        "name": "Coil–stretch hysteresis",
        "lecture": "06",
        "module_fn": "entangled_tubes.fenep_planar_extension_hysteresis",
        "groups": "Wi_ext, b >> 1",
        "invariant": "Bistable coil and stretched states near Wi_crit = 1/2",
    },
    {
        "id": 11,
        "part": "III",
        "name": "Rolie-Poly model",
        "lecture": "07",
        "module_fn": "entangled_tubes.solve_rolie_poly",
        "groups": "Wi_d = rate*tau_d, Wi_R = rate*tau_R, beta_CCR",
        "invariant": "CCR restores monotonic shear stress when Wi_d > 1, Wi_R < 1",
    },
    {
        "id": 12,
        "part": "III",
        "name": "Pom-Pom model",
        "lecture": "07",
        "module_fn": "entangled_tubes.solve_pom_pom_melt",
        "groups": "Wi_b, Wi_s, q",
        "invariant": "Backbone stretch caps at q arms: extensional hardening + shear thinning",
    },
    {
        "id": 13,
        "part": "III",
        "name": "Diffusive Johnson–Segalman model",
        "lecture": "08",
        "module_fn": "shear_banding_instabilities.solve_1d_diffusive_johnson_segalman",
        "groups": "Wi, beta, xi, l_d/H",
        "invariant": "Curvature diffusion l_d^2 d^2(tau)/dy^2 selects unique plateau stress",
    },
    {
        "id": 14,
        "part": "III",
        "name": "Two-species micelle scission model",
        "lecture": "08",
        "module_fn": "shear_banding_instabilities.solve_1d_vcm_wormlike_micelles",
        "groups": "Wi, xi_sciss, l_d/H",
        "invariant": "Conserved monomer n_A + n_B/2 = const under flow-induced scission",
    },
    {
        "id": 15,
        "part": "IV",
        "name": "Regularized Bingham flow",
        "lecture": "09",
        "module_fn": "viscoplastic_admm.papanastasiou_1d_channel",
        "groups": "Bn = tau_y / (G H), m tau_y / eta_p",
        "invariant": "Regularized viscosity creeps at O(1/m) below yield; exact Bn plug has d=0",
    },
    {
        "id": 16,
        "part": "IV",
        "name": "Augmented Lagrangian for Bingham flow",
        "lecture": "10",
        "module_fn": "viscoplastic_admm.solve_2d_duct_bingham_admm",
        "groups": "Bn = tau_y / (G H)",
        "invariant": "Exact arrest at Bn_crit = 2/(2 + sqrt(pi)) with dead corners + core plug",
    },
    {
        "id": 17,
        "part": "IV",
        "name": "Saramito model",
        "lecture": "11",
        "module_fn": "viscoplastic_admm.solve_saramito_evp_1d",
        "groups": "Wi, Bn",
        "invariant": "Kelvin–Voigt solid below tau_y; stored elastic strain drives negative recoil",
    },
    {
        "id": 18,
        "part": "V",
        "name": "Waters–King start-up solution",
        "lecture": "12",
        "module_fn": "constants_benchmarks.waters_king_startup_poiseuille",
        "groups": "El = Wi / Re, beta",
        "invariant": "Underdamped modes overshoot the steady velocity",
    },
    {
        "id": 19,
        "part": "V",
        "name": "Brownian configuration fields",
        "lecture": "12",
        "module_fn": "viscoelastic_fvm_2d.solve_1d_channel_viscoelastic_startup",
        "groups": "Wi, El, N_f",
        "invariant": "Spatially correlated dW_k(t) makes div(tau_p) smooth against CONNFFESSIT",
    },
    {
        "id": 20,
        "part": "V",
        "name": "DEVSS-G with log-conformation",
        "lecture": "13",
        "module_fn": "viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity",
        "groups": "Wi, Re, beta_s",
        "invariant": "Elliptic velocity-gradient split stabilizes coupled 2-D streamfunction-biharmonic flow at small beta_s",
    },
    {
        "id": 21,
        "part": "V",
        "name": "Pakdel–McKinley criterion",
        "lecture": "14",
        "module_fn": "shear_banding_instabilities.pakdel_mckinley_criterion",
        "groups": "M = sqrt((lam U / R) * (tau_11 / (eta_0 * rate)))",
        "invariant": "Purely elastic instability at Re -> 0 when M >= M_crit",
    },
    {
        "id": 22,
        "part": "VI",
        "name": "Lees–Edwards dissipative particle dynamics",
        "lecture": "15",
        "module_fn": "mesoscopic_suspensions_dpd.simulate_dpd_shear_2d",
        "groups": "Pe, sigma^2 = 2 gamma kT",
        "invariant": "Pairwise antisymmetric forces conserve momentum & Galilean shear",
    },
    {
        "id": 23,
        "part": "VI",
        "name": "Wyart–Cates model",
        "lecture": "15",
        "module_fn": "mesoscopic_suspensions_dpd.wyart_cates_dst_flow_curve",
        "groups": "tau / tau*, phi",
        "invariant": "Stress-activated friction shifts jamming phi_0 -> phi_m, triggering DST",
    },
    {
        "id": 24,
        "part": "VI",
        "name": "Tensor-basis stress model",
        "lecture": "16",
        "module_fn": "microrheology_rheoml.fit_thermodynamic_tensor_rheoml",
        "groups": "De(omega), I_1, det C",
        "invariant": "tau_p = 2 C d(psi)/dC guarantees SO(d) equivariance & dissipation >= 0",
    },
]


def waters_king_startup_poiseuille(
    y_grid: np.ndarray,
    t_vals: np.ndarray,
    dpdx_neg: float = 2.0,
    H_half: float = 1.0,
    rho: float = 1.0,
    eta_s: float = 0.2,
    eta_p: float = 0.8,
    lam: float = 0.8,
    n_modes: int = 80,
) -> dict:
    """Start-up of plane Poiseuille flow of an Oldroyd-B fluid: the series solution of Waters and King (1970)."""
    y = as_real_array(y_grid, "y_grid").ravel()
    t = as_real_array(t_vals, "t_vals").ravel()
    dpdx_neg = as_real_float(dpdx_neg, "dpdx_neg")
    H_half = as_real_float(H_half, "H_half")
    rho = as_real_float(rho, "rho")
    eta_s = as_real_float(eta_s, "eta_s")
    eta_p = as_real_float(eta_p, "eta_p")
    lam = as_real_float(lam, "lam")
    n_modes = as_int_param(n_modes, "n_modes", minimum=1)
    if (
        y.size == 0
        or t.size == 0
        or H_half <= 0.0
        or rho <= 0.0
        or eta_s < 0.0
        or eta_p < 0.0
        or (eta_s + eta_p) <= 0.0
        or lam < 0.0
    ):
        raise ValueError("Require finite H_half > 0, rho > 0, n_modes >= 1, non-negative viscosities with eta_0 > 0, and lam >= 0.")
    if np.any(t < 0.0) or np.any(np.abs(y) > H_half * (1.0 + 1e-12)):
        raise ValueError("Require t >= 0 and y in [-H_half, +H_half].")

    eta_0 = eta_s + eta_p
    el_num = (lam * eta_0) / (rho * (H_half**2))
    u_steady = (dpdx_neg / (2.0 * eta_0)) * (H_half**2 - y**2)

    n_idx = np.arange(n_modes, dtype=float)
    k_n = (2.0 * n_idx + 1.0) * math.pi / (2.0 * H_half)  # (M,)
    sign_n = np.where((np.arange(n_modes) % 2) == 0, 1.0, -1.0)
    a_fourier = 2.0 * sign_n / (H_half * (k_n**3))  # Fourier coeffs of (H^2 - y^2)/2
    w0_n = (dpdx_neg / eta_0) * a_fourier
    dw0_n = -(eta_0 * (k_n**2) / rho) * w0_n

    # Mode amplitude matrix W_modes of shape (T, M); use dimensionless elasticity check for Newtonian limit:
    w_modes = np.zeros((t.size, k_n.size), dtype=float)
    if lam == 0.0 or el_num <= 1e-15:
        decay = (eta_0 * (k_n**2)) / rho
        w_modes = w0_n[None, :] * np.exp(-t[:, None] * decay[None, :])
    else:
        a_c = rho * lam
        b_c = rho + (lam * eta_s) * (k_n**2)
        c_c = eta_0 * (k_n**2)
        disc = b_c**2 - 4.0 * a_c * c_c
        gamma_damp = b_c / (2.0 * a_c)

        for m in range(k_n.size):
            gm = gamma_damp[m]
            w0 = w0_n[m]
            v0 = dw0_n[m]
            dm = disc[m]
            dm_scale = max(b_c[m] ** 2, 4.0 * abs(a_c * c_c[m]), 1e-300)
            dm_rel = dm / dm_scale
            if dm_rel > 1e-14:
                om = math.sqrt(dm) / (2.0 * a_c)
                # Rationalized slow root avoids catastrophic cancellation in (-gm + om) when lam -> 0 or k_n >> 1:
                r_fast = -(gm + om)
                r_slow = -(c_c[m] / a_c) / (gm + om)
                c1 = (v0 - r_fast * w0) / (r_slow - r_fast)
                c2 = (r_slow * w0 - v0) / (r_slow - r_fast)
                w_modes[:, m] = c1 * np.exp(np.maximum(r_slow * t, -745.0)) + c2 * np.exp(np.maximum(r_fast * t, -745.0))
            elif dm_rel < -1e-14:
                om = math.sqrt(-dm) / (2.0 * a_c)
                w_modes[:, m] = np.exp(np.maximum(-gm * t, -745.0)) * (
                    w0 * np.cos(om * t) + ((v0 + gm * w0) / om) * np.sin(om * t)
                )
            else:
                w_modes[:, m] = np.exp(np.maximum(-gm * t, -745.0)) * (w0 + (v0 + gm * w0) * t)

    cos_ky = np.cos(k_n[:, None] * y[None, :])  # (M, Y)
    u_yt = u_steady[None, :] - (w_modes @ cos_ky)  # (T, Y)
    # Enforce exact t == 0 zero velocity and wall no-slip using scale-relative wall tolerance:
    u_yt[t == 0.0, :] = 0.0
    u_yt[:, np.isclose(np.abs(y), H_half, rtol=1e-12, atol=0.0)] = 0.0

    u_steady_0 = float(dpdx_neg * (H_half**2) / (2.0 * eta_0))
    u_center = u_steady_0 - np.sum(w_modes, axis=1)
    u_center[t == 0.0] = 0.0

    beta_ratio = float(eta_s / eta_0)
    return {
        "y": y,
        "t": t,
        "u_yt": u_yt,
        "u_steady": u_steady,
        "u_centerline": u_center,
        "u_centerline_steady": u_steady_0,
        "elasticity_number": el_num,
        "beta_viscosity_ratio": beta_ratio,
    }
