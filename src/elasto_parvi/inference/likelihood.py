"""Physics-informed log-likelihood gradients: function-space obs term + param-space PDE/BC term.
落实 Protocol.md 附录 A.3–A.4 与 ARCHITECTURE.md 第 3.4 节的解耦设计：obs_log_likelihood_grad_f：
计算显式依赖于 f_j 的观测对数似然梯度 D_{f_j} log p(D_{obs} | f_j)；
ensemble_phys_log_likelihood_grad：并行计算各粒子自身的 PDE 与 Neumann 边界对数似然梯度 
D_{theta_i} log p_{phys}(D_{PDE},D_{BC} | theta_i)。
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from elasto_parvi.models import (
    ElasticityPINN,
    pack_function_vector,
    static_vmap_axes,
    unpack_function_vector,
)
from elasto_parvi.physics import bc_residuals_normalized, pde_residual_normalized


def obs_log_likelihood_grad_f(
    f_all: jax.Array,
    obs_u_tilde: jax.Array,
    n_eval: int,
    sigma_obs: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute grad_f log p(D_obs | f) for all particles assuming X_eval[:N_obs] == X_obs.

    Args:
        f_all: Joint particle outputs of shape (M, 3 * n_eval).
        obs_u_tilde: Normalized displacement observations of shape (N_obs, 2).
        n_eval: Number of evaluation points in X_eval.
        sigma_obs: Dimensionless observation noise standard deviation.

    Returns:
        grad_f_obs: Shape (M, 3 * n_eval), non-zero only on the first N_obs displacement entries.
        obs_mse: Mean squared displacement residual across particles and observation points.
    """
    if sigma_obs <= 0.0:
        raise ValueError(f"sigma_obs must be positive, got {sigma_obs}.")

    n_obs = obs_u_tilde.shape[0]
    u_eval, z_eval = unpack_function_vector(f_all, n_eval)  # (M, N_eval, 2), (M, N_eval)
    diff = u_eval[:, :n_obs, :] - obs_u_tilde[None, :, :]  # (M, N_obs, 2)
    obs_mse = jnp.mean(jnp.sum(jnp.square(diff), axis=-1))

    inv_var = 1.0 / (sigma_obs * sigma_obs)
    grad_u = jnp.zeros_like(u_eval)
    grad_u = grad_u.at[:, :n_obs, :].set(-inv_var * diff)
    grad_z = jnp.zeros_like(z_eval)

    grad_f_obs = jax.vmap(pack_function_vector)(grad_u, grad_z)
    return grad_f_obs, obs_mse


def _single_phys_log_likelihood(
    params_i: ElasticityPINN,
    static_i: ElasticityPINN,
    x_col: jax.Array,
    x_top: jax.Array,
    x_left: jax.Array,
    x_right: jax.Array,
    nu: float,
    p_tilde: float,
    sigma_pde: float,
    sigma_bc: float,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """Compute log p_phys(D_PDE, D_BC | theta_i) and diagnostic MSEs for one particle."""
    model_i = eqx.combine(params_i, static_i)

    pde_res = pde_residual_normalized(
        model_i.predict_u_tilde, model_i.predict_z, x_col, nu, scale_invariant=True
    )
    pde_sq_sum = jnp.sum(jnp.square(pde_res))
    pde_mse = jnp.mean(jnp.sum(jnp.square(pde_res), axis=-1))

    top_res, left_res, right_res = bc_residuals_normalized(
        model_i.predict_u_tilde,
        model_i.predict_z,
        x_top,
        x_left,
        x_right,
        nu,
        p_tilde,
        scale_invariant_homogeneous=True,
    )
    bc_sq_sum = (
        jnp.sum(jnp.square(top_res))
        + jnp.sum(jnp.square(left_res))
        + jnp.sum(jnp.square(right_res))
    )
    bc_mse = (
        jnp.mean(jnp.sum(jnp.square(top_res), axis=-1))
        + jnp.mean(jnp.sum(jnp.square(left_res), axis=-1))
        + jnp.mean(jnp.sum(jnp.square(right_res), axis=-1))
    )

    log_p_phys = -0.5 * pde_sq_sum / (sigma_pde * sigma_pde) - 0.5 * bc_sq_sum / (
        sigma_bc * sigma_bc
    )
    return log_p_phys, (pde_mse, bc_mse)


def ensemble_phys_log_likelihood_grad(
    params: ElasticityPINN,
    static: ElasticityPINN,
    x_col: jax.Array,
    x_top: jax.Array,
    x_left: jax.Array,
    x_right: jax.Array,
    nu: float,
    p_tilde: float,
    sigma_pde: float,
    sigma_bc: float,
) -> tuple[ElasticityPINN, jax.Array, jax.Array]:
    """Compute grad_{theta_i} log p_phys(D_PDE, D_BC | theta_i) in parallel across M particles."""
    if sigma_pde <= 0.0 or sigma_bc <= 0.0:
        raise ValueError(f"sigma_pde and sigma_bc must be positive, got {sigma_pde}, {sigma_bc}.")

    s_axes = static_vmap_axes(static)

    def _grad_one(
        p_i: ElasticityPINN,
        s_i: ElasticityPINN,
    ) -> tuple[ElasticityPINN, tuple[jax.Array, jax.Array]]:
        (_, aux), grad_i = jax.value_and_grad(_single_phys_log_likelihood, has_aux=True)(
            p_i, s_i, x_col, x_top, x_left, x_right, nu, p_tilde, sigma_pde, sigma_bc
        )
        return grad_i, aux

    grads_phys, (pde_mses, bc_mses) = jax.vmap(_grad_one, in_axes=(0, s_axes))(params, static)
    return grads_phys, jnp.mean(pde_mses), jnp.mean(bc_mses)