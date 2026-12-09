"""computational_rheology_applied: constitutive models, mesoscopic simulation, and flow solvers for computational rheology, written in NumPy."""

import importlib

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

__version__ = "1.2.0"

_PLOTTING_EXPORTS = {"PALETTE", "use_style", "panel_label", "label_panels", "log_ticks"}


def __getattr__(name: str):
    if name == "plotting":
        mod = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = mod
        return mod
    if name in _PLOTTING_EXPORTS:
        mod = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = mod
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
