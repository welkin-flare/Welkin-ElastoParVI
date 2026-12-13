"""Function-space Matern-3/2 Gaussian Process prior on log-modulus field z(x).
在物理坐标 X_eval in [0, 1]^2 上构建 Matérn-3/2 核矩阵 K_prior + epsilon I，
统一采用 jax.scipy.linalg.cho_factor / cho_solve 
一次性批量求解全部 M 个粒子的先验对数梯度 
Dz log p(z) = -K_prior^{-1} z。

"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve


def matern32_kernel(
    coords_phys: jax.Array,
    alpha: float = 0.8,
    lengthscale: float = 0.15,
    jitter: float = 1e-4,
) -> jax.Array:
    """Build Matern-3/2 covariance matrix K_prior + jitter * I on physical coords (N, 2)."""
    if alpha <= 0.0:
        raise ValueError(f"GP amplitude alpha must be positive, got {alpha}.")
    if lengthscale <= 0.0:
        raise ValueError(f"GP lengthscale must be positive, got {lengthscale}.")
    if jitter < 0.0:
        raise ValueError(f"GP jitter must be non-negative, got {jitter}.")

    diff = coords_phys[:, None, :] - coords_phys[None, :, :]
    sq_dist = jnp.sum(jnp.square(diff), axis=-1)
    # Safe Euclidean distance preserving exact zero on diagonal
    dist = jnp.sqrt(jnp.maximum(sq_dist, 0.0))
    scaled = (jnp.sqrt(3.0) / lengthscale) * dist
    k_mat = (alpha * alpha) * (1.0 + scaled) * jnp.exp(-scaled)

    n_pts = coords_phys.shape[0]
    eye = jnp.eye(n_pts, dtype=coords_phys.dtype)
    return k_mat + jitter * eye


def gp_prior_grad_z(
    z_eval: jax.Array,
    coords_phys: jax.Array,
    alpha: float = 0.8,
    lengthscale: float = 0.15,
    jitter: float = 1e-4,
) -> jax.Array:
    """Compute grad_z log p(z) = -K_prior^{-1} z via Cholesky solve.

    Supports single particle z_eval of shape (N,) or M-particle batch of shape (M, N).
    """
    k_mat = matern32_kernel(coords_phys, alpha=alpha, lengthscale=lengthscale, jitter=jitter)
    c_and_lower = cho_factor(k_mat, lower=True)

    if z_eval.ndim == 1:
        return -cho_solve(c_and_lower, z_eval)
    if z_eval.ndim == 2:
        # Solve K @ X = Z^T in a single batched Cholesky back-substitution
        sol = cho_solve(c_and_lower, z_eval.T)
        return -sol.T
    raise ValueError(f"Expected z_eval of rank 1 or 2, got shape {z_eval.shape}.")