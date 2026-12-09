"""Animation at the top of README.md.

Left: the trace of the conformation tensor and the streamlines of an Oldroyd-B fluid in a
lid-driven cavity as the Weissenberg number increases (log-conformation solver of Lecture 13).
Right: the axial velocity of a Bingham fluid in a square duct as the Bingham number increases
towards the limit 2 / (2 + sqrt(pi)), with the unyielded regions hatched (Lecture 10).

Run from the repository root:  python scripts/make_readme_animation.py
(writes docs/images/cavity_and_duct.gif)
"""

from __future__ import annotations

import io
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

from computational_rheology_applied import viscoelastic_fvm_2d, viscoplastic_admm  # noqa: E402
from computational_rheology_applied.plotting import PALETTE, use_style  # noqa: E402

N_FRAMES = 30


def make_animation() -> Path:
    use_style()
    wi_values = np.linspace(0.0, 1.4, N_FRAMES)
    bn_values = np.linspace(0.02, 0.56, N_FRAMES)
    frames = []
    for wi, bn in zip(wi_values, bn_values):
        cavity = viscoelastic_fvm_2d.solve_2d_viscoelastic_cavity(nx=25, ny=25, wi=float(wi), beta_s=0.35, re=0.01,
                                                                  alpha_devss=0.5, n_steps=180, dt=0.008)
        duct = viscoplastic_admm.solve_2d_duct_bingham_admm(
            nx=36, ny=36, tau_y=float(bn), r_aug=0.22 if bn < 0.5 else 2.2, max_iter=260
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.6))
        x_grid, y_grid = np.meshgrid(cavity["x"], cavity["y"], indexing="xy")
        ax1.imshow(np.log10(np.maximum(cavity["trC"].T, 1.0)), extent=[0, 1, 0, 1], origin="lower", cmap="cividis",
                   vmin=0.0, vmax=1.4, aspect="equal")
        ax1.contour(x_grid, y_grid, cavity["streamfunction"].T, levels=9, colors="w", linewidths=1.0, linestyles="solid")
        ax1.plot(*cavity["vortex_center"], "o", color=PALETTE["gold"], mec="k", ms=8)
        ax1.set_title(rf"Oldroyd-B fluid in a cavity, $\mathrm{{Wi}} = {wi:.2f}$")
        ax1.set_xlabel("$x/L$")
        ax1.set_ylabel("$y/L$")

        u_pad = np.pad(duct["u"], 1, mode="constant")
        u_cell = 0.25 * (u_pad[:-1, :-1] + u_pad[1:, :-1] + u_pad[:-1, 1:] + u_pad[1:, 1:])
        ax2.imshow(u_cell.T, extent=[-1, 1, -1, 1], origin="lower", cmap="viridis", vmin=0.0, vmax=0.29, aspect="equal")
        mask = duct["unyielded_mask"].T.astype(float)
        coords = -1.0 + (np.arange(mask.shape[0]) + 0.5) * (2.0 / mask.shape[0])
        if mask.mean() > 0.0:
            ax2.contourf(coords, coords, mask, levels=[0.5, 1.5], colors="none", hatches=["///"])
        if 0.0 < mask.mean() < 1.0:
            ax2.contour(coords, coords, mask, levels=[0.5], colors="w", linewidths=1.2)
        ax2.set_title(rf"Bingham fluid in a square duct, $\mathrm{{Bn}} = {bn:.2f}$, $Q = {duct['flow_rate']:.3f}$")
        ax2.set_xlabel("$x/H$")
        ax2.set_ylabel("$y/H$")

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=80)
        plt.close(fig)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("RGB").quantize(colors=64, dither=Image.Dither.NONE))

    out = ROOT / "docs" / "images" / "cavity_and_duct.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=[160] * (N_FRAMES - 1) + [1500], loop=0)
    return out


if __name__ == "__main__":
    print(f"wrote {make_animation().relative_to(ROOT)}")
