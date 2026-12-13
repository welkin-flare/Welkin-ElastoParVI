"""Function-space SVGD kernel, off-diagonal Median Heuristic bandwidth, and VJP projection.

实现剔除对角线零元素（仅取 1 <= i < j <= M 上三角）的 Median Heuristic 自适应带宽、
RBF 核及其解析排斥梯度、退火调度，以及单次前向的块对角 jax.vjp 批量反传。
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp


def pairwise_sq_distances(f_all: jax.Array) -> jax.Array:
    """Compute pairwise squared L2 distance matrix D_{ji} = ||f_j - f_i||_2^2 of shape (M, M)."""
    diff = f_all[:, None, :] - f_all[None, :, :]
    return jnp.sum(jnp.square(diff), axis=-1)


def median_heuristic_bandwidth(
    sq_dists: jax.Array,
    eps_h: float = 1e-6,
) -> jax.Array:
    """Compute Median Heuristic bandwidth h_t using strictly off-diagonal upper triangle i < j."""
    m_particles = sq_dists.shape[0]
    if m_particles <= 1:
        return jnp.asarray(1.0, dtype=sq_dists.dtype)

    triu_i, triu_j = jnp.triu_indices(m_particles, k=1)
    off_diag = sq_dists[triu_i, triu_j]
    med = jnp.median(off_diag)
    return med / jnp.log(jnp.asarray(m_particles, dtype=sq_dists.dtype)) + eps_h


def rbf_kernel_and_repulsion(
    f_all: jax.Array,
    eps_h: float = 1e-6,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute function-space RBF kernel K_{ji} = k(f_j, f_i) and summed repulsion force.

    For k(f_j, f_i) = exp(-||f_j - f_i||_2^2 / h_t):
        grad_{f_j} k(f_j, f_i) = (2 / h_t) * k(f_j, f_i) * (f_i - f_j)

    Returns:
        k_mat: Shape (M, M), kernel values K_{ji}.
        repulsion_sum: Shape (M, D), entry i equals sum_j grad_{f_j} k(f_j, f_i).
        h_t: Scalar adaptive bandwidth.
    """
    sq_dists = pairwise_sq_distances(f_all)
    h_t = median_heuristic_bandwidth(sq_dists, eps_h=eps_h)
    k_mat = jnp.exp(-sq_dists / h_t)

    # sum_j K_{ji} * (f_i - f_j) = (sum_j K_{ji}) * f_i - sum_j K_{ji} * f_j
    sum_k_col = jnp.sum(k_mat, axis=0)  # (M,)
    repulsion_sum = (2.0 / h_t) * (sum_k_col[:, None] * f_all - k_mat.T @ f_all)
    return k_mat, repulsion_sum, h_t


def svgd_annealing_scale(
    step: int,
    warmup_steps: int,
    repulsion_init: float = 0.1,
    repulsion_final: float = 1.0,
) -> float:
    """Smoothly ramp SVGD repulsion scale during early fitting to prevent instability."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return float(repulsion_final)
    frac = max(0.0, min(1.0, step / float(warmup_steps)))
    return float(repulsion_init + frac * (repulsion_final - repulsion_init))


def compute_svgd_function_direction(
    f_all: jax.Array,
    score_fn: jax.Array,
    repulsion_scale: float | jax.Array = 1.0,
    eps_h: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Compute function-space SVGD update phi_fn(f_i) for all M particles.

    phi_fn(f_i) = (1 / M) * sum_j [ k(f_j, f_i) * score_fn(f_j)
                                    + repulsion_scale * grad_{f_j} k(f_j, f_i) ]
    """
    m_particles = f_all.shape[0]
    k_mat, repulsion_sum, h_t = rbf_kernel_and_repulsion(f_all, eps_h=eps_h)
    attraction = k_mat.T @ score_fn
    phi_fn = (attraction + repulsion_scale * repulsion_sum) / float(m_particles)
    return phi_fn, h_t


def vjp_function_to_params(
    forward_fn: Callable[[jax.Array], jax.Array],
    params: jax.Array,
    phi_fn: jax.Array,
) -> jax.Array:
    """Project function-space updates phi_fn (M, D) back to particle parameter PyTree via VJP."""
    _, vjp_fn = jax.vjp(forward_fn, params)
    (grads_params,) = vjp_fn(jax.lax.stop_gradient(phi_fn))
    return grads_params