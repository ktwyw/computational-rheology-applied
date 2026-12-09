"""computational_rheology_applied: constitutive models, mesoscopic simulation, and flow solvers for computational rheology, written in NumPy."""

from . import (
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

__all__ = [
    "constants_benchmarks",
    "tensors_kinematics",
    "brownian_chains",
    "entangled_tubes",
    "shear_banding_instabilities",
    "viscoplastic_admm",
    "viscoelastic_fvm_2d",
    "mesoscopic_suspensions_dpd",
    "microrheology_rheoml",
    "plotting",
]

__version__ = "1.1.0"

_PLOTTING_EXPORTS = {"PALETTE", "use_style", "panel_label", "label_panels", "log_ticks"}


def __getattr__(name: str):
    if name == "plotting":
        from . import plotting

        return plotting
    if name in _PLOTTING_EXPORTS:
        from . import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
