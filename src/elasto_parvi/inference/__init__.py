"""Inference and training loops (Stage 2 deterministic baseline, Stage 3 fParVI/SVGD)."""

from elasto_parvi.inference.gp_prior import gp_prior_grad_z, matern32_kernel
from elasto_parvi.inference.likelihood import (
    ensemble_phys_log_likelihood_grad,
    obs_log_likelihood_grad_f,
)
from elasto_parvi.inference.svgd import (
    compute_svgd_function_direction,
    median_heuristic_bandwidth,
    pairwise_sq_distances,
    rbf_kernel_and_repulsion,
    svgd_annealing_scale,
    vjp_function_to_params,
)
from elasto_parvi.inference.trainer import (
    DeterministicTrainConfig,
    DeterministicTrainResult,
    FParVITrainConfig,
    FParVITrainResult,
    train_deterministic_pinn,
    train_fparvi_pinn,
)

__all__ = [
    "DeterministicTrainConfig",
    "DeterministicTrainResult",
    "FParVITrainConfig",
    "FParVITrainResult",
    "compute_svgd_function_direction",
    "ensemble_phys_log_likelihood_grad",
    "gp_prior_grad_z",
    "matern32_kernel",
    "median_heuristic_bandwidth",
    "obs_log_likelihood_grad_f",
    "pairwise_sq_distances",
    "rbf_kernel_and_repulsion",
    "svgd_annealing_scale",
    "train_deterministic_pinn",
    "train_fparvi_pinn",
    "vjp_function_to_params",
]