"""engcomprheo: models and numerical methods of computational rheology, written in NumPy."""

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
]

__version__ = "1.0.0"
