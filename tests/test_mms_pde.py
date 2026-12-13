"""Stage 2 unit tests: SymPy MMS verification of JAX 2D variable-coefficient elasticity PDE."""

from __future__ import annotations

from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from elasto_parvi.physics import (
    ScalingParams,
    bc_residuals_normalized,
    build_default_mms_case,
    compute_stress_physical,
    denormalize_coords,
    normalize_coords,
    pde_residual_normalized,
    pde_residual_physical,
)


@pytest.fixture
def enable_x64() -> Iterator[None]:
    """Temporarily enable float64 in JAX for high-precision MMS verification."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _mms_u_physical(x: jax.Array) -> jax.Array:
    ux = jnp.sin(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1])
    uy = jnp.cos(jnp.pi * x[0]) * jnp.sin(jnp.pi * x[1])
    return jnp.stack([ux, uy])


def _mms_e_physical(x: jax.Array) -> jax.Array:
    return 10.0 + 5.0 * jnp.sin(2.0 * jnp.pi * x[0])


def test_mms_physical_pde_and_stress_match_sympy(enable_x64: None) -> None:
    """Verify JAX AD PDE residual and stress match SymPy exact expressions (< 1e-5)."""
    nu = 0.45
    mms = build_default_mms_case(nu=nu)

    rng = np.random.default_rng(2026)
    pts_np = rng.uniform(0.05, 0.95, size=(64, 2)).astype(np.float64)
    pts_jax = jnp.asarray(pts_np, dtype=jnp.float64)

    jax_stress = np.asarray(
        compute_stress_physical(_mms_u_physical, _mms_e_physical, pts_jax, nu)
    )
    sym_stress = mms.eval_stress(pts_np[:, 0], pts_np[:, 1])
    assert np.max(np.abs(jax_stress - sym_stress)) < 1e-11

    jax_res = np.asarray(pde_residual_physical(_mms_u_physical, _mms_e_physical, pts_jax, nu))
    sym_res = mms.eval_residual(pts_np[:, 0], pts_np[:, 1])
    max_err = float(np.max(np.abs(jax_res - sym_res)))
    assert max_err < 1e-5
    assert max_err < 1e-10


def test_mms_normalized_chain_rule_matches_sympy(enable_x64: None) -> None:
    """Verify dimensionless PDE operator on [-1, 1]^2 with chain-rule factor 2.0 matches SymPy."""
    nu = 0.45
    scaling = ScalingParams(E0=10.0, u0=0.25, pressure=1.5, nu=nu)
    mms = build_default_mms_case(nu=nu)

    def u_tilde_fn(x_tilde: jax.Array) -> jax.Array:
        x_phys = denormalize_coords(x_tilde)
        return _mms_u_physical(x_phys) / scaling.u0

    def z_fn(x_tilde: jax.Array) -> jax.Array:
        x_phys = denormalize_coords(x_tilde)
        return jnp.log(_mms_e_physical(x_phys) / scaling.E0)

    rng = np.random.default_rng(7)
    pts_np = rng.uniform(0.05, 0.95, size=(64, 2)).astype(np.float64)
    pts_tilde = normalize_coords(jnp.asarray(pts_np, dtype=jnp.float64))

    res_tilde = np.asarray(pde_residual_normalized(u_tilde_fn, z_fn, pts_tilde, nu))
    res_phys_recovered = scaling.stress_scale * res_tilde
    sym_res = mms.eval_residual(pts_np[:, 0], pts_np[:, 1])

    max_err = float(np.max(np.abs(res_phys_recovered - sym_res)))
    assert max_err < 1e-5
    assert max_err < 1e-10

    res_si = np.asarray(
        pde_residual_normalized(u_tilde_fn, z_fn, pts_tilde, nu, scale_invariant=True)
    )
    e_tilde = np.asarray(jax.vmap(lambda pt: jnp.exp(z_fn(pt)))(pts_tilde))[:, None]
    np.testing.assert_allclose(e_tilde * res_si, res_tilde, rtol=1e-12, atol=1e-12)


def test_neumann_bc_residuals_vanish_on_exact_uniaxial_field(enable_x64: None) -> None:
    """Verify dimensionless Neumann BC residuals are zero for exact nu=0 uniaxial compression."""
    scaling = ScalingParams(E0=10.0, u0=0.1, pressure=1.0, nu=0.0)
    p_tilde = scaling.dimensionless_pressure

    def u_tilde_fn(x_tilde: jax.Array) -> jax.Array:
        y_phys = 0.5 * (x_tilde[1] + 1.0)
        return jnp.stack([jnp.asarray(0.0, dtype=jnp.float64), -p_tilde * y_phys])

    def z_fn(x_tilde: jax.Array) -> jax.Array:
        return jnp.asarray(0.0, dtype=jnp.float64)

    lin = jnp.linspace(-0.95, 0.95, 16, dtype=jnp.float64)[:, None]
    top_pts = jnp.concatenate([lin, jnp.ones_like(lin)], axis=1)
    left_pts = jnp.concatenate([-jnp.ones_like(lin), lin], axis=1)
    right_pts = jnp.concatenate([jnp.ones_like(lin), lin], axis=1)

    top_res, left_res, right_res = bc_residuals_normalized(
        u_tilde_fn, z_fn, top_pts, left_pts, right_pts, scaling.nu, p_tilde
    )
    np.testing.assert_allclose(np.asarray(top_res), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(left_res), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(right_res), 0.0, atol=1e-12)