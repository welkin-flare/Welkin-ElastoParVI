"""Stage 2: Dimensionless scaling, 2D plane-stress PDE/BC operators, and SymPy MMS."""

from elasto_parvi.physics.elasticity_pde import (
    bc_residuals_normalized,
    compute_stress_normalized,
    compute_stress_physical,
    pde_residual_normalized,
    pde_residual_physical,
)
from elasto_parvi.physics.mms import MMSCase, build_default_mms_case
from elasto_parvi.physics.scaling import (
    COORD_SCALE,
    ScalingParams,
    denormalize_coords,
    denormalize_displacement,
    log_modulus_to_physical,
    normalize_coords,
    normalize_displacement,
    physical_modulus_to_log,
)

__all__ = [
    "COORD_SCALE",
    "MMSCase",
    "ScalingParams",
    "bc_residuals_normalized",
    "build_default_mms_case",
    "compute_stress_normalized",
    "compute_stress_physical",
    "denormalize_coords",
    "denormalize_displacement",
    "log_modulus_to_physical",
    "normalize_coords",
    "normalize_displacement",
    "pde_residual_normalized",
    "pde_residual_physical",
    "physical_modulus_to_log",
]