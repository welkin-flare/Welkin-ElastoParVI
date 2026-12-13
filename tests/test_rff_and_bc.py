"""Stage 2 unit tests: hard bottom Dirichlet BC, positive modulus E > 0, and frozen RFF matrix."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from elasto_parvi.models import ElasticityPINN, partition_trainable
from elasto_parvi.physics import normalize_coords


def test_hard_bottom_dirichlet_bc_is_identically_zero() -> None:
    """Verify u(x, y=0) == 0 across all x in [0, 1] under normalized coordinates y_tilde = -1."""
    model = ElasticityPINN(key=jax.random.PRNGKey(0))
    xs = jnp.linspace(0.0, 1.0, 128)
    bottom_phys = jnp.stack([xs, jnp.zeros_like(xs)], axis=1)
    bottom_tilde = normalize_coords(bottom_phys)

    u_bottom = model.predict_u_tilde_batch(bottom_tilde)
    np.testing.assert_array_equal(np.asarray(u_bottom), 0.0)


def test_modulus_is_strictly_positive_and_finite() -> None:
    """Verify E(x, y) = E0 * exp(z) > 0 everywhere for both RFF and plain-MLP modes."""
    coords = jax.random.uniform(jax.random.PRNGKey(1), shape=(256, 2), minval=-1.0, maxval=1.0)
    for use_rff in (True, False):
        model = ElasticityPINN(use_rff=use_rff, key=jax.random.PRNGKey(2))
        e_vals = np.asarray(model.predict_modulus_batch(coords, e0=10.0))
        assert np.all(np.isfinite(e_vals))
        assert np.all(e_vals > 0.0)


def test_rff_matrix_is_frozen_under_partition_and_optax_updates() -> None:
    """Verify RFF matrix B resides in static partition, gets zero grad, and never mutates."""
    model = ElasticityPINN(use_rff=True, rff_features=24, rff_sigma=2.0, key=jax.random.PRNGKey(3))
    assert model.mod_net.rff is not None
    b_init = np.asarray(model.mod_net.rff.B).copy()

    # 1. Check eqx.partition isolates B into static PyTree
    params, static = partition_trainable(model)
    assert params.mod_net.rff.B is None
    assert static.mod_net.rff.B is not None

    # 2. Check direct filter_grad also yields zero gradient on B (stop_gradient guard)
    pts = jax.random.uniform(jax.random.PRNGKey(4), shape=(32, 2), minval=-1.0, maxval=1.0)
    direct_grads = eqx.filter_grad(lambda m: jnp.mean(m.predict_z_batch(pts) ** 2))(model)
    np.testing.assert_array_equal(np.asarray(direct_grads.mod_net.rff.B), 0.0)

    # 3. Run multiple Optax updates and verify MLP weights change while B stays identical
    w_init = np.asarray(params.mod_net.mlp.layers[0].weight).copy()
    optimizer = optax.adam(1e-2)
    opt_state = optimizer.init(params)

    def loss_fn(p: ElasticityPINN) -> jax.Array:
        m = eqx.combine(p, static)
        z = m.predict_z_batch(pts)
        u = m.predict_u_tilde_batch(pts)
        return jnp.mean((z - 1.0) ** 2) + jnp.mean(u**2)

    for _ in range(5):
        grads = jax.grad(loss_fn)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    updated = eqx.combine(params, static)
    assert updated.mod_net.rff is not None
    np.testing.assert_array_equal(np.asarray(updated.mod_net.rff.B), b_init)
    assert not np.allclose(np.asarray(updated.mod_net.mlp.layers[0].weight), w_init)


def test_disp_rff_preserves_hard_bc_and_stays_frozen() -> None:
    """Verify optional DisplacementNet RFF preserves u(x, y=0) == 0 and remains frozen."""
    model = ElasticityPINN(
        disp_activation="gelu",
        disp_use_rff=True,
        disp_rff_features=16,
        disp_rff_sigma=0.45,
        key=jax.random.PRNGKey(9),
    )
    assert model.disp_net.rff is not None
    b_disp_init = np.asarray(model.disp_net.rff.B).copy()

    xs = jnp.linspace(0.0, 1.0, 64)
    bottom_tilde = normalize_coords(jnp.stack([xs, jnp.zeros_like(xs)], axis=1))
    np.testing.assert_array_equal(np.asarray(model.predict_u_tilde_batch(bottom_tilde)), 0.0)

    params, static = partition_trainable(model)
    assert params.disp_net.rff.B is None
    assert static.disp_net.rff.B is not None

    pts = jax.random.uniform(jax.random.PRNGKey(10), shape=(32, 2), minval=-1.0, maxval=1.0)
    direct_grads = eqx.filter_grad(lambda m: jnp.mean(m.predict_u_tilde_batch(pts) ** 2))(model)
    np.testing.assert_array_equal(np.asarray(direct_grads.disp_net.rff.B), 0.0)
    np.testing.assert_array_equal(np.asarray(static.disp_net.rff.B), b_disp_init)