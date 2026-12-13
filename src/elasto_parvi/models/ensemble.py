"""Vectorized M-particle PyTree ensemble container using eqx.filter_vmap."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from elasto_parvi.models.networks import ElasticityPINN


def static_vmap_axes(static: Any) -> Any:
    """Build vmap in_axes matching static PyTree leaves (0 for array leaves, None otherwise)."""
    return jax.tree_util.tree_map(lambda x: 0 if eqx.is_array(x) else None, static)


def create_particle_ensemble(
    n_particles: int = 16,
    *,
    disp_width: int = 64,
    disp_depth: int = 4,
    mod_width: int = 64,
    mod_depth: int = 4,
    activation: str = "tanh",
    disp_activation: str | None = None,
    disp_use_rff: bool = False,
    disp_rff_features: int = 24,
    disp_rff_sigma: float = 0.45,
    use_rff: bool = True,
    rff_features: int = 32,
    rff_sigma: float = 0.6,
    z_clip: float | None = 5.0,
    key: jax.Array,
) -> ElasticityPINN:
    """Initialize M independent ElasticityPINN particles stacked along axis 0."""
    if n_particles < 1:
        raise ValueError(f"n_particles must be >= 1, got {n_particles}.")
    keys = jax.random.split(key, n_particles)

    def _init_single(k: jax.Array) -> ElasticityPINN:
        return ElasticityPINN(
            disp_width=disp_width,
            disp_depth=disp_depth,
            mod_width=mod_width,
            mod_depth=mod_depth,
            activation=activation,
            disp_activation=disp_activation,
            disp_use_rff=disp_use_rff,
            disp_rff_features=disp_rff_features,
            disp_rff_sigma=disp_rff_sigma,
            use_rff=use_rff,
            rff_features=rff_features,
            rff_sigma=rff_sigma,
            z_clip=z_clip,
            key=k,
        )

    return eqx.filter_vmap(_init_single)(keys)


def extract_particle(ensemble: ElasticityPINN, index: int) -> ElasticityPINN:
    """Slice a single particle ElasticityPINN from a stacked M-particle ensemble."""
    return jax.tree_util.tree_map(
        lambda x: x[index] if eqx.is_array(x) else x,
        ensemble,
    )


def pack_function_vector(u_eval: jax.Array, z_eval: jax.Array) -> jax.Array:
    """Pack single-particle outputs u_eval (N, 2) and z_eval (N,) into f in R^{3N}."""
    return jnp.concatenate([u_eval.reshape(-1), z_eval.reshape(-1)], axis=0)


def unpack_function_vector(f_vec: jax.Array, n_eval: int) -> tuple[jax.Array, jax.Array]:
    """Unpack f in R^{3N} (or (M, 3N)) back into u_eval (..., N, 2) and z_eval (..., N)."""
    u_part = f_vec[..., : 2 * n_eval]
    z_part = f_vec[..., 2 * n_eval :]
    u_eval = u_part.reshape(*f_vec.shape[:-1], n_eval, 2)
    return u_eval, z_part


def eval_single_particle_function(
    params_i: ElasticityPINN,
    static_i: ElasticityPINN,
    coords_tilde: jax.Array,
) -> jax.Array:
    """Evaluate single particle joint output f_i = [u_tilde(X), z(X)] in R^{3N}."""
    model_i = eqx.combine(params_i, static_i)
    u_eval = model_i.predict_u_tilde_batch(coords_tilde)
    z_eval = model_i.predict_z_batch(coords_tilde)
    return pack_function_vector(u_eval, z_eval)


def ensemble_function_outputs(
    params: ElasticityPINN,
    static: ElasticityPINN,
    coords_tilde: jax.Array,
) -> jax.Array:
    """Evaluate all M particles in parallel, returning F of shape (M, 3 * N_eval)."""
    s_axes = static_vmap_axes(static)
    return jax.vmap(eval_single_particle_function, in_axes=(0, s_axes, None))(
        params, static, coords_tilde
    )


def ensemble_predict_fields(
    params: ElasticityPINN,
    static: ElasticityPINN,
    coords_tilde: jax.Array,
    e0: float,
    u0: float,
) -> tuple[jax.Array, jax.Array]:
    """Predict physical modulus E (M, N) and displacement u (M, N, 2) for all M particles."""
    s_axes = static_vmap_axes(static)

    def _pred_one(p_i: ElasticityPINN, s_i: ElasticityPINN) -> tuple[jax.Array, jax.Array]:
        m_i = eqx.combine(p_i, s_i)
        e_i = m_i.predict_modulus_batch(coords_tilde, e0)
        u_i = m_i.predict_u_tilde_batch(coords_tilde) * u0
        return e_i, u_i

    return jax.vmap(_pred_one, in_axes=(0, s_axes))(params, static)