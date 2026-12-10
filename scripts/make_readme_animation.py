"""Animations for README.md and docs/intro.md (Josey 2024 palette, 256-colour GIFs).

Writes three physics-in-motion GIFs into ``docs/images/``:

1. ``cavity_and_duct.gif`` (hero banner, Parts IV–V):
   Left: log10(tr C) and streamlines of an Oldroyd-B fluid in a lid-driven cavity as Wi
   ramps from 0 to 1.4, showing upstream vortex migration (Lectures 13–14).
   Right: axial velocity of a Bingham fluid in a square duct as Bn ramps toward the
   exact arrest limit 2 / (2 + sqrt(pi)) ≈ 0.530, with unyielded plug and dead corners
   hatched (Lecture 10).

2. ``shear_banding_couette.gif`` (Part III, Lecture 8):
   Left: non-monotonic Johnson–Segalman homogeneous flow curve and the constant selected
   stress plateau Sigma_plat ≈ 0.805 as the applied average shear rate Wi_bar crosses
   the spinodal threshold.
   Right: spatial shear-rate profile and kinked Couette velocity profile as the
   high-rate band nucleates and widens across the gap by the lever rule.

3. ``wavy_channel_elastic.gif`` (Part V, Lecture 14):
   Left: first normal stress difference N1(x, y) in a periodic wavy contraction channel
   as Wi ramps from 0.05 to 1.80.
   Right: local Pakdel–McKinley criterion M(x, y) lighting up along curved streamlines
   near the channel throats and crossing the illustration threshold M = 0.38.

Run from the repository root:  python scripts/make_readme_animation.py
"""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from computational_rheology_applied import (  # noqa: E402
    shear_banding_instabilities,
    viscoelastic_fvm_2d,
    viscoplastic_admm,
)
from computational_rheology_applied.plotting import COLORS, use_style  # noqa: E402

OUT_DIR = ROOT / "docs" / "images"


def _capture_frame(fig: plt.Figure, dpi: int = 100) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").quantize(
        colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )


def _save_gif(frames: list[Image.Image], out: Path, step_ms: int = 150, hold_ms: int = 1400) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    durations = [step_ms] * (len(frames) - 1) + [hold_ms]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return out


def make_cavity_and_duct() -> Path:
    """Hero GIF: Oldroyd-B lid-driven cavity alongside Bingham square-duct arrest."""
    use_style()
    n_frames = 30
    wi_values = np.linspace(0.0, 1.4, n_frames)
    bn_values = np.linspace(0.02, 0.56, n_frames)
    bn_crit = 2.0 / (2.0 + math.sqrt(math.pi))

    vortex_trail_x: list[float] = []
    vortex_trail_y: list[float] = []
    frames: list[Image.Image] = []

    for wi, bn in zip(wi_values, bn_values):
        cavity = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(
            nx=25, ny=25, wi=float(wi), beta_s=0.35, re=0.01, alpha_devss=0.5, n_steps=180, dt=0.008
        )
        duct = viscoplastic_admm.solve_2d_duct_bingham_admm(
            nx=36, ny=36, tau_y=float(bn), r_aug=0.25 if bn < 0.48 else 2.2, max_iter=280
        )
        vx, vy = cavity["vortex_center"]
        vortex_trail_x.append(vx)
        vortex_trail_y.append(vy)

        with plt.rc_context({"hatch.color": "#eef3f7", "hatch.linewidth": 0.7}):
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.65), layout="constrained")
            x_grid, y_grid = np.meshgrid(cavity["x"], cavity["y"], indexing="xy")

            # Left: Oldroyd-B lid-driven cavity
            log_trc = np.log10(np.maximum(cavity["trC"].T, 1.0))
            im1 = ax1.imshow(
                log_trc,
                extent=[0, 1, 0, 1],
                origin="lower",
                cmap="josey2024",
                vmin=0.0,
                vmax=1.4,
                aspect="equal",
                interpolation="bilinear",
            )
            ax1.contour(
                x_grid,
                y_grid,
                cavity["streamfunction"].T,
                levels=9,
                colors="#ffffff",
                linewidths=1.0,
                linestyles="solid",
                alpha=0.90,
            )
            ax1.plot(vortex_trail_x, vortex_trail_y, "--", color="#fbe5d8", lw=1.2, alpha=0.9)
            ax1.plot(vx, vy, "o", color=COLORS["salmon"], mec="#1f2933", mew=1.1, ms=7.2, zorder=5)
            cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
            cb1.set_label(r"$\log_{10}(\operatorname{tr}\,\mathbf{C})$", fontsize=8.8)
            ax1.text(
                0.03,
                0.04,
                rf"vortex $x_c = {vx:.3f}$" + "\n" + rf"$\max\,\operatorname{{tr}}\,\mathbf{{C}} = {cavity['trC'].max():.1f}$",
                transform=ax1.transAxes,
                fontsize=8.2,
                color="#1f2933",
                va="bottom",
                ha="left",
                bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": COLORS["cobalt"], "alpha": 0.90},
            )
            ax1.set_title(rf"Oldroyd-B cavity ($\mathrm{{Wi}} = {wi:.2f}$, $\beta_s = 0.35$)")
            ax1.set_xlabel("$x / L$")
            ax1.set_ylabel("$y / L$")

            # Right: Bingham square duct
            u_pad = np.pad(duct["u"], 1, mode="constant")
            u_cell = 0.25 * (u_pad[:-1, :-1] + u_pad[1:, :-1] + u_pad[:-1, 1:] + u_pad[1:, 1:])
            im2 = ax2.imshow(
                u_cell.T,
                extent=[-1, 1, -1, 1],
                origin="lower",
                cmap="josey2024",
                vmin=0.0,
                vmax=0.29,
                aspect="equal",
                interpolation="bilinear",
            )
            mask = duct["unyielded_mask"].T.astype(float)
            coords = -1.0 + (np.arange(mask.shape[0]) + 0.5) * (2.0 / mask.shape[0])
            if mask.mean() > 0.0:
                ax2.contourf(coords, coords, mask, levels=[0.5, 1.5], colors=[(0.12, 0.16, 0.20, 0.22)], hatches=["///"])
            if 0.0 < mask.mean() < 1.0:
                ax2.contour(coords, coords, mask, levels=[0.5], colors="#ffffff", linewidths=1.45)
            cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
            cb2.set_label(r"axial velocity $u$", fontsize=8.8)

            arrested = bn >= bn_crit
            badge_edge = COLORS["crimson"] if arrested else COLORS["cobalt"]
            status_line = (
                rf"arrested ($\mathrm{{Bn}} > {bn_crit:.3f}$)"
                if arrested
                else rf"unyielded: {100.0 * float(mask.mean()):.0f} %"
            )
            ax2.text(
                0.03,
                0.04,
                rf"$Q = {duct['flow_rate']:.4f}$" + "\n" + status_line,
                transform=ax2.transAxes,
                fontsize=8.2,
                color=COLORS["crimson"] if arrested else "#1f2933",
                fontweight="bold" if arrested else "normal",
                va="bottom",
                ha="left",
                bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": badge_edge, "alpha": 0.92},
            )
            ax2.set_title(rf"Bingham square duct ($\mathrm{{Bn}} = {bn:.2f}$)")
            ax2.set_xlabel("$x / H$")
            ax2.set_ylabel("$y / H$")

            frames.append(_capture_frame(fig, dpi=100))

    return _save_gif(frames, OUT_DIR / "cavity_and_duct.gif", step_ms=160, hold_ms=1500)


def make_shear_banding_couette() -> Path:
    """Part III (Lecture 8): diffusive Johnson-Segalman stress plateau and widening shear band."""
    use_style()
    beta_s, xi_slip, l_diff = 0.05, 0.20, 0.03
    rates_hom = np.linspace(0.05, 14.0, 400)
    hom = shear_banding_instabilities.steady_johnson_segalman_curve(
        rates_hom, G0=1.0, lam=1.0, eta_s=beta_s, xi_slip=xi_slip
    )
    g1_spin, g2_spin = hom["spinodal_rates"]
    sig_hom = hom["tau_total"]

    # Sweep smoothly up the low-rate homogeneous branch, cross the spinodal, and march along the plateau:
    wi_sweep = np.concatenate([
        np.linspace(0.55, 1.75, 6),
        np.linspace(2.00, 6.60, 22),
    ])

    frames: list[Image.Image] = []
    for wi in wi_sweep:
        res = shear_banding_instabilities.solve_1d_diffusive_johnson_segalman(
            wi_applied=float(wi),
            beta_s=beta_s,
            xi_slip=xi_slip,
            l_diff=l_diff,
            ny=64,
            t_end=95.0,
            dt=0.04,
            init_perturbation=0.06,
        )
        y = res["y"]
        gdot = res["shear_rate_profile"]
        vel = res["velocity_profile"]
        sig = float(res["total_stress_plateau"])
        frac = float(res["high_rate_band_fraction"])
        banded = frac > 0.01

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.45), layout="constrained")

        # Left: homogeneous constitutive curve + selected stress plateau
        ax1.axvspan(g1_spin, g2_spin, color=COLORS["peach"], alpha=0.55, label="spinodal window")
        stable_lo = rates_hom <= g1_spin
        unstable = (rates_hom >= g1_spin) & (rates_hom <= g2_spin)
        stable_hi = rates_hom >= g2_spin
        ax1.plot(rates_hom[stable_lo], sig_hom[stable_lo], color=COLORS["cobalt"], lw=2.2, label="homogeneous branch")
        ax1.plot(rates_hom[stable_hi], sig_hom[stable_hi], color=COLORS["cobalt"], lw=2.2)
        ax1.plot(rates_hom[unstable], sig_hom[unstable], "--", color=COLORS["crimson"], lw=1.8, label=r"unstable ($d\Sigma/d\dot\gamma < 0$)")

        if banded:
            g_lo, g_hi = float(gdot.min()), float(gdot.max())
            ax1.axhline(sig, color=COLORS["indigo"], ls=":", lw=1.35, alpha=0.85)
            ax1.plot([g_lo, g_hi], [sig, sig], "-", color=COLORS["crimson"], lw=2.4, zorder=4, label=r"selected plateau $\Sigma_{\mathrm{plat}}$")
            ax1.plot([g_lo, g_hi], [sig, sig], "D", color=COLORS["plum"], mec="white", mew=0.9, ms=6.8, zorder=5)
        ax1.plot(
            wi,
            sig,
            "o",
            color=COLORS["crimson"] if banded else COLORS["cobalt"],
            mec="#1f2933",
            mew=1.1,
            ms=8.2,
            zorder=6,
            label=r"applied $(\overline{\mathrm{Wi}}, \Sigma)$",
        )
        ax1.set_xlim(0.0, 13.5)
        ax1.set_ylim(0.35, 1.05)
        ax1.set_xlabel(r"Shear rate $\dot{\gamma}\lambda$")
        ax1.set_ylabel(r"Total shear stress $\Sigma / G_0$")
        ax1.set_title(rf"Constitutive curve & stress selection ($\overline{{\mathrm{{Wi}}}} = {wi:.2f}$)")
        ax1.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.92)

        # Right: spatial shear-rate bands & kinked Couette velocity profile
        if banded:
            mid_g = 0.5 * (float(gdot.min()) + float(gdot.max()))
            ax2.fill_between(
                y,
                0.0,
                gdot,
                where=(gdot > mid_g),
                color=COLORS["apricot"],
                alpha=0.55,
                label="high-rate band",
            )
        ax2.plot(y, gdot, color=COLORS["crimson"], lw=2.4, label=r"local rate $\dot{\gamma}(y)$")
        ax2.axhline(wi, color="#5b6570", ls=":", lw=1.2, label=rf"average $\overline{{\mathrm{{Wi}}}} = {wi:.2f}$")
        ax2.set_xlim(0.0, 1.0)
        ax2.set_ylim(0.0, 13.0)
        ax2.set_xlabel(r"Gap coordinate $y / H$")
        ax2.set_ylabel(r"Local shear rate $\dot{\gamma}(y)\lambda$", color=COLORS["crimson"])
        ax2.tick_params(axis="y", colors=COLORS["crimson"])

        ax2_r = ax2.twinx()
        u_norm = vel / max(wi, 1e-12)
        ax2_r.plot(y, y, ":", color=COLORS["cobalt"], lw=1.1, alpha=0.55)
        ax2_r.plot(y, u_norm, "--", color=COLORS["cobalt"], lw=2.1, label=r"velocity $u(y)/U$")
        ax2_r.set_ylim(-0.02, 1.08)
        ax2_r.set_ylabel(r"Normalized velocity $u(y) / U$", color=COLORS["cobalt"])
        ax2_r.tick_params(axis="y", colors=COLORS["cobalt"])
        ax2_r.spines["right"].set_visible(True)

        state_txt = (
            rf"banded: $\alpha_{{\mathrm{{high}}}} = {100.0 * frac:.0f}\%$" + "\n" + rf"$\Sigma = {sig:.3f}$"
            if banded
            else r"homogeneous flow" + "\n" + rf"$\Sigma = {sig:.3f}$"
        )
        ax2.text(
            0.04,
            0.95,
            state_txt,
            transform=ax2.transAxes,
            fontsize=8.3,
            color=COLORS["crimson"] if banded else COLORS["cobalt"],
            fontweight="bold",
            va="top",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "white",
                "edgecolor": COLORS["crimson"] if banded else COLORS["cobalt"],
                "alpha": 0.94,
            },
            zorder=8,
        )
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(
            h1 + h2,
            l1 + l2,
            fontsize=7.6,
            loc="upper left",
            bbox_to_anchor=(0.02, 0.78),
            frameon=True,
            framealpha=0.94,
        )
        ax2.set_title(r"Couette gap: shear-rate bands & kinked velocity")

        frames.append(_capture_frame(fig, dpi=100))

    return _save_gif(frames, OUT_DIR / "shear_banding_couette.gif", step_ms=160, hold_ms=1500)


def make_wavy_channel_elastic() -> Path:
    """Part V (Lecture 14): ramping Wi in a wavy contraction channel (N1 and Pakdel-McKinley M)."""
    use_style()
    n_frames = 28
    wi_values = np.linspace(0.05, 1.80, n_frames)
    eps_w = 0.32
    m_thresh = 0.38

    # Precompute all frames with sufficient relaxation horizon so N1 and M grow cleanly across Wi:
    results = [
        viscoelastic_fvm_2d.solve_2d_wavy_contraction_channel(
            nx=36, ny=23, constriction_eps=eps_w, wi=float(wi), beta_s=0.45, n_steps=420, dt=0.005
        )
        for wi in wi_values
    ]
    n1_vmax = max(float(np.percentile(r["N1_field"], 99.5)) for r in results)
    m_vmax = max(0.55, max(float(np.max(r["pakdel_M_field"])) for r in results) * 1.04)

    x_env = np.linspace(0.0, 2.0 * math.pi, 180)
    h_env = 1.0 - eps_w * np.cos(x_env)

    frames: list[Image.Image] = []
    for wi, res in zip(wi_values, results):
        # Periodic x-wrap + exact wall padding so color fields meet the black wavy walls with zero white seam:
        x_in = res["x_grid"]
        y_in = res["y_grid"]
        h_in = res["H_wall"]
        n1_in = res["N1_field"]
        m_in = res["pakdel_M_field"]

        def _pad_periodic_walls(
            field: np.ndarray,
            x_arr: np.ndarray = x_in,
            y_arr: np.ndarray = y_in,
            h_arr: np.ndarray = h_in,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xp = np.hstack([x_arr[:, :1], x_arr, x_arr[:, -1:]])
            yp = np.hstack([-h_arr[:, None], y_arr, h_arr[:, None]])
            fp = np.hstack([field[:, :1], field, field[:, -1:]])
            # Add left x=0 and right x=2*pi boundary columns by periodic midpoint averaging:
            x0 = np.zeros((1, xp.shape[1]))
            x2 = np.full((1, xp.shape[1]), 2.0 * math.pi)
            y_b = 0.5 * (yp[0:1, :] + yp[-1:, :])
            f_b = 0.5 * (fp[0:1, :] + fp[-1:, :])
            return (
                np.vstack([x0, xp, x2]),
                np.vstack([y_b, yp, y_b]),
                np.vstack([f_b, fp, f_b]),
            )

        X_p, Y_p, N1_p = _pad_periodic_walls(n1_in)
        _, _, M_p = _pad_periodic_walls(m_in)
        m_max = float(np.max(m_in))
        n1_max = float(np.max(n1_in))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.45), layout="constrained")

        for ax, field, vmin, vmax, cbar_lbl, title_txt in (
            (
                ax1,
                N1_p,
                0.0,
                n1_vmax,
                r"$N_1$ (dimensionless)",
                rf"First normal stress $N_1(x, y)$ ($\mathrm{{Wi}} = {wi:.2f}$)",
            ),
            (
                ax2,
                M_p,
                0.0,
                m_vmax,
                r"Pakdel–McKinley $\mathcal{M}$",
                rf"Pakdel–McKinley $\mathcal{{M}}(x, y)$ ($\varepsilon = {eps_w:.2f}$)",
            ),
        ):
            # Subtle wall shading outside the channel
            ax.fill_between(x_env, h_env, 1.48, color="#eef3f7", zorder=0)
            ax.fill_between(x_env, -1.48, -h_env, color="#eef3f7", zorder=0)
            mesh = ax.pcolormesh(
                X_p, Y_p, field, cmap="josey2024", shading="gouraud", vmin=vmin, vmax=vmax, zorder=1
            )
            # Draw 5 streamlines (constant eta curves) on N1 panel
            if ax is ax1:
                for eta_s in (-0.65, -0.35, 0.0, 0.35, 0.65):
                    ax.plot(x_env, eta_s * h_env, color="#ffffff", lw=0.75, alpha=0.55, zorder=2)
            else:
                if m_max >= m_thresh:
                    ax.contour(X_p, Y_p, M_p, levels=[m_thresh], colors="#1f2933", linestyles="--", linewidths=1.55, zorder=3)
            ax.plot(x_env, h_env, "k-", lw=2.0, zorder=4)
            ax.plot(x_env, -h_env, "k-", lw=2.0, zorder=4)
            ax.set_xlim(0.0, 2.0 * math.pi)
            ax.set_ylim(-1.45, 1.45)
            ax.set_xticks([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi, 2.0 * math.pi])
            ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
            ax.set_xlabel("Axial coordinate $x$")
            ax.set_ylabel("Transverse coordinate $y$")
            ax.set_title(title_txt)
            cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label(cbar_lbl, fontsize=8.8)

        ax1.text(
            0.03,
            0.96,
            rf"$\max\,N_1 = {n1_max:.1f}$",
            transform=ax1.transAxes,
            fontsize=8.3,
            color="#1f2933",
            ha="left",
            va="top",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": COLORS["cobalt"], "alpha": 0.94},
            zorder=10,
        )
        above = m_max >= m_thresh
        ax2.text(
            0.03,
            0.96,
            rf"$\mathcal{{M}}_{{\max}} = {m_max:.2f}$" + (rf" ($\geq {m_thresh:.2f}$)" if above else rf" ($< {m_thresh:.2f}$)"),
            transform=ax2.transAxes,
            fontsize=8.3,
            color=COLORS["crimson"] if above else COLORS["cobalt"],
            fontweight="bold" if above else "normal",
            ha="left",
            va="top",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": COLORS["crimson"] if above else COLORS["cobalt"],
                "alpha": 0.94,
            },
            zorder=10,
        )

        frames.append(_capture_frame(fig, dpi=100))

    return _save_gif(frames, OUT_DIR / "wavy_channel_elastic.gif", step_ms=155, hold_ms=1500)


def make_all_animations() -> list[Path]:
    return [
        make_cavity_and_duct(),
        make_shear_banding_couette(),
        make_wavy_channel_elastic(),
    ]


if __name__ == "__main__":
    for p in make_all_animations():
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)", flush=True)
