"""Stage 3 unit tests: 16-particle vmap/VJP equivalence, SVGD kernel/bandwidth, and GP prior.
1. 16 粒子 vmap 前向传播与单粒子串行循环严格一致；
2. 16 粒子块对角 jax.vjp 反向梯度与单粒子串行 jax.vjp 严格一致；
3. Median Heuristic 严格剔除对角线零距离项，且解析排斥力与 jax.grad 自动微分核梯度完全一致；
4. float64 下 Matérn-3/2 Cholesky 先验梯度与显式稠密线性求解一致；
5. 完整多粒子 fParVI 训练循环在短步冒烟下数值有限，且全部粒子的 RFF 矩阵 B 保持逐位冻结。
"""

from __future__ import annotations

from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from elasto_parvi.forward import (
    DatasetSpec,
    build_phantom,
    generate_observation_dataset,
    solve_plane_stress_fem,
)
from elasto_parvi.inference import (
    FParVITrainConfig,
    gp_prior_grad_z,
    matern32_kernel,
    median_heuristic_bandwidth,
    pairwise_sq_distances,
    rbf_kernel_and_repulsion,
    train_fparvi_pinn,
)
from elasto_parvi.models import (
    create_particle_ensemble,
    ensemble_function_outputs,
    eval_single_particle_function,
    extract_particle,
    partition_trainable,
)


@pytest.fixture
def enable_x64() -> Iterator[None]:
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_vmap_16_particles_forward_and_vjp_match_serial() -> None:
    """Verify 16-particle parallel forward and block-diagonal VJP match serial per-particle loop."""
    n_particles = 16
    n_eval = 24
    # Disable TF32 truncation on Ampere+ GPUs so batched vmap GEMM matches serial GEMM at float32.
    with jax.default_matmul_precision("highest"):
        ensemble = create_particle_ensemble(
            n_particles=n_particles,
            disp_width=16,
            disp_depth=2,
            mod_width=16,
            mod_depth=2,
            use_rff=True,
            rff_features=8,
            rff_sigma=0.6,
            key=jax.random.PRNGKey(10),
        )
        coords_tilde = jax.random.uniform(
            jax.random.PRNGKey(11), shape=(n_eval, 2), minval=-1.0, maxval=1.0
        )
        phi_all = jax.random.normal(jax.random.PRNGKey(12), shape=(n_particles, 3 * n_eval))

        params, static = partition_trainable(ensemble)

        # Parallel forward + single block-diagonal VJP
        f_parallel, vjp_fn = jax.vjp(
            lambda p: ensemble_function_outputs(p, static, coords_tilde), params
        )
        (grads_parallel,) = vjp_fn(phi_all)

        # Serial loop over all 16 particles
        for idx in range(n_particles):
            single_model = extract_particle(ensemble, idx)
            p_i, s_i = partition_trainable(single_model)

            f_i, vjp_i = jax.vjp(
                lambda p: eval_single_particle_function(p, s_i, coords_tilde), p_i
            )
            (grad_i,) = vjp_i(phi_all[idx])

            np.testing.assert_allclose(
                np.asarray(f_parallel[idx]), np.asarray(f_i), rtol=1e-5, atol=1e-5
            )
            par_leaves = jax.tree_util.tree_leaves(grads_parallel)
            ser_leaves = jax.tree_util.tree_leaves(grad_i)
            for par_leaf, ser_leaf in zip(par_leaves, ser_leaves):
                np.testing.assert_allclose(
                    np.asarray(par_leaf[idx]), np.asarray(ser_leaf), rtol=1e-4, atol=1e-5
                )


def test_median_heuristic_excludes_diagonal_zeros() -> None:
    """Verify Median Heuristic uses strictly upper-triangular distances (1 <= i < j <= M)."""
    # Construct 3 points in 1D with pairwise squared distances: 1, 4, 9 (median = 4.0)
    # If diagonal zeros (three 0s) were included, median over 9 entries would drop to 1.0.
    f_pts = jnp.array([[0.0], [1.0], [3.0]], dtype=jnp.float32)
    sq_d = pairwise_sq_distances(f_pts)
    h_t = float(median_heuristic_bandwidth(sq_d, eps_h=0.0))
    expected = 4.0 / np.log(3.0)
    assert np.isclose(h_t, expected, rtol=1e-6)


def test_svgd_repulsion_matches_autodiff_kernel_gradient(enable_x64: None) -> None:
    """Verify analytical repulsion sum_j grad_{f_j} k(f_j, f_i) matches JAX autodiff."""
    f_all = jax.random.normal(jax.random.PRNGKey(20), shape=(8, 12), dtype=jnp.float64)
    k_mat, rep_analytical, h_t = rbf_kernel_and_repulsion(f_all, eps_h=1e-8)

    # Compute grad_{f_j} k(f_j, f_i) explicitly via jax.grad with fixed h_t
    def kernel_scalar(fj: jax.Array, fi: jax.Array) -> jax.Array:
        return jnp.exp(-jnp.sum(jnp.square(fj - fi)) / h_t)

    grad_fj_k = jax.grad(kernel_scalar, argnums=0)
    rep_ad = jnp.zeros_like(f_all)
    for i in range(f_all.shape[0]):
        acc = jnp.zeros_like(f_all[i])
        for j in range(f_all.shape[0]):
            acc = acc + grad_fj_k(f_all[j], f_all[i])
        rep_ad = rep_ad.at[i].set(acc)

    np.testing.assert_allclose(np.asarray(k_mat), np.asarray(k_mat.T), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(rep_analytical), np.asarray(rep_ad), rtol=1e-10, atol=1e-10
    )


def test_matern32_cholesky_grad_matches_dense_solve(enable_x64: None) -> None:
    """Verify batched Matern-3/2 Cholesky GP prior gradient matches explicit -K^{-1} z."""
    coords = jax.random.uniform(jax.random.PRNGKey(30), shape=(32, 2), dtype=jnp.float64)
    z_batch = jax.random.normal(jax.random.PRNGKey(31), shape=(6, 32), dtype=jnp.float64)

    k_mat = matern32_kernel(coords, alpha=0.8, lengthscale=0.15, jitter=1e-6)
    grad_cho = gp_prior_grad_z(z_batch, coords, alpha=0.8, lengthscale=0.15, jitter=1e-6)

    grad_dense = -np.linalg.solve(np.asarray(k_mat), np.asarray(z_batch).T).T
    np.testing.assert_allclose(np.asarray(grad_cho), grad_dense, rtol=1e-9, atol=1e-9)


def test_fparvi_short_smoke_run_preserves_frozen_rff() -> None:
    """Verify short end-to-end fParVI training produces finite posteriors and keeps RFF frozen."""
    phantom = build_phantom("shallow_single", background_modulus=10.0)
    fem_res = solve_plane_stress_fem(phantom, nx=16, ny=16, nu=0.45, pressure=1.0)
    dataset = generate_observation_dataset(
        phantom, fem_res, DatasetSpec(n_obs=25, noise_level=0.05, seed=1)
    )

    ensemble = create_particle_ensemble(
        n_particles=4,
        disp_width=16,
        disp_depth=2,
        mod_width=16,
        mod_depth=2,
        use_rff=True,
        rff_features=8,
        rff_sigma=0.6,
        key=jax.random.PRNGKey(40),
    )
    assert ensemble.mod_net.rff is not None
    b_init = np.asarray(ensemble.mod_net.rff.B).copy()

    cfg = FParVITrainConfig(
        n_particles=4,
        steps=5,
        n_col=32,
        n_gp_col=16,
        n_bc_top=8,
        n_bc_side=8,
        log_every=5,
        seed=41,
    )
    res = train_fparvi_pinn(dataset, ensemble, cfg, verbose=False)

    assert res.ensemble.mod_net.rff is not None
    np.testing.assert_array_equal(np.asarray(res.ensemble.mod_net.rff.B), b_init)
    assert np.all(np.isfinite(res.mean_grid_E))
    assert np.all(res.mean_grid_E > 0.0)
    assert np.all(np.isfinite(res.std_grid_E))
    assert np.all(res.std_grid_E >= 0.0)