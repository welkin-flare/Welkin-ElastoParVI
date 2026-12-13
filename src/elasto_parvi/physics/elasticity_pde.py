"""2D variable-coefficient plane-stress linear elasticity PDE and Neumann BC residual operators.
采用 jax.jacfwd 嵌套计算空间一阶/二阶导数
（输入仅 2 维，配合外层 jax.grad 对参数反向求导时 XLA 算子融合效率最高、显存占用最小），
同时提供物理坐标版（供 SymPy MMS 校验）与无量纲坐标版（供双分支 PINN 与后续 SVGD 训练）。
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from elasto_parvi.physics.scaling import COORD_SCALE

PointVecFn = Callable[[jax.Array], jax.Array]
PointScalarFn = Callable[[jax.Array], jax.Array]


def _plane_stress_from_grad(
    grad_u: jax.Array,
    modulus: jax.Array,
    nu: float,
) -> jax.Array:
    """Compute Cauchy stress vector [sigma_xx, sigma_yy, sigma_xy] from displacement Jacobian."""
    dux_dx = grad_u[0, 0]
    dux_dy = grad_u[0, 1]
    duy_dx = grad_u[1, 0]
    duy_dy = grad_u[1, 1]

    c_norm = modulus / (1.0 - nu * nu)
    c_shear = modulus / (2.0 * (1.0 + nu))

    sigma_xx = c_norm * (dux_dx + nu * duy_dy)
    sigma_yy = c_norm * (nu * dux_dx + duy_dy)
    sigma_xy = c_shear * (dux_dy + duy_dx)
    return jnp.stack([sigma_xx, sigma_yy, sigma_xy])


def _single_stress_physical(
    u_fn: PointVecFn,
    e_fn: PointScalarFn,
    x: jax.Array,
    nu: float,
) -> jax.Array:
    grad_u = jax.jacfwd(u_fn)(x)
    modulus = jnp.squeeze(e_fn(x))
    return _plane_stress_from_grad(grad_u, modulus, nu)


def _single_pde_residual_physical(
    u_fn: PointVecFn,
    e_fn: PointScalarFn,
    x: jax.Array,
    nu: float,
) -> jax.Array:
    """Compute [R_x, R_y] = div(sigma) at a single physical coordinate x in [0, 1]^2."""
    def stress_fn(pt: jax.Array) -> jax.Array:
        return _single_stress_physical(u_fn, e_fn, pt, nu)

    dsigma_dx = jax.jacfwd(stress_fn)(x)  # shape (3, 2)
    r_x = dsigma_dx[0, 0] + dsigma_dx[2, 1]
    r_y = dsigma_dx[2, 0] + dsigma_dx[1, 1]
    return jnp.stack([r_x, r_y])


def compute_stress_physical(
    u_fn: PointVecFn,
    e_fn: PointScalarFn,
    coords: jax.Array,
    nu: float,
) -> jax.Array:
    """Vectorized physical Cauchy stress [sigma_xx, sigma_yy, sigma_xy] on batch (N, 2)."""
    return jax.vmap(lambda pt: _single_stress_physical(u_fn, e_fn, pt, nu))(coords)


def pde_residual_physical(
    u_fn: PointVecFn,
    e_fn: PointScalarFn,
    coords: jax.Array,
    nu: float,
) -> jax.Array:
    """Vectorized physical PDE residual [R_x, R_y] on batch (N, 2)."""
    return jax.vmap(lambda pt: _single_pde_residual_physical(u_fn, e_fn, pt, nu))(coords)


def _single_stress_unit_normalized(
    u_tilde_fn: PointVecFn,
    x_tilde: jax.Array,
    nu: float,
) -> jax.Array:
    """Compute unit-modulus stress sigma_unit = sigma / E(x) at x_tilde in [-1, 1]^2."""
    grad_u_tilde_phys = COORD_SCALE * jax.jacfwd(u_tilde_fn)(x_tilde)
    return _plane_stress_from_grad(grad_u_tilde_phys, jnp.asarray(1.0, dtype=x_tilde.dtype), nu)


def _single_stress_normalized(
    u_tilde_fn: PointVecFn,
    z_fn: PointScalarFn,
    x_tilde: jax.Array,
    nu: float,
) -> jax.Array:
    """Compute dimensionless stress sigma_tilde = sigma / (E0 * u0) at x_tilde in [-1, 1]^2."""
    e_tilde = jnp.exp(jnp.squeeze(z_fn(x_tilde)))
    return e_tilde * _single_stress_unit_normalized(u_tilde_fn, x_tilde, nu)


def _single_pde_residual_normalized(
    u_tilde_fn: PointVecFn,
    z_fn: PointScalarFn,
    x_tilde: jax.Array,
    nu: float,
    scale_invariant: bool = False,
) -> jax.Array:
    """Compute dimensionless PDE residual at x_tilde in [-1, 1]^2.

    When scale_invariant=True, returns div(sigma) / E = (grad z) . sigma_unit + div(sigma_unit),
    which shares the exact same zero set while preventing spurious E -> 0 shrinkage.
    """
    if scale_invariant:
        def unit_stress_fn(pt: jax.Array) -> jax.Array:
            return _single_stress_unit_normalized(u_tilde_fn, pt, nu)

        sigma_unit = unit_stress_fn(x_tilde)
        dsigma_unit_dx = COORD_SCALE * jax.jacfwd(unit_stress_fn)(x_tilde)
        grad_z_dx = COORD_SCALE * jax.grad(lambda pt: jnp.squeeze(z_fn(pt)))(x_tilde)

        r_x = (
            grad_z_dx[0] * sigma_unit[0]
            + grad_z_dx[1] * sigma_unit[2]
            + dsigma_unit_dx[0, 0]
            + dsigma_unit_dx[2, 1]
        )
        r_y = (
            grad_z_dx[0] * sigma_unit[2]
            + grad_z_dx[1] * sigma_unit[1]
            + dsigma_unit_dx[2, 0]
            + dsigma_unit_dx[1, 1]
        )
        return jnp.stack([r_x, r_y])

    def stress_fn(pt: jax.Array) -> jax.Array:
        return _single_stress_normalized(u_tilde_fn, z_fn, pt, nu)

    # Chain rule: d/dx = COORD_SCALE * d/d(x_tilde)
    dsigma_dx = COORD_SCALE * jax.jacfwd(stress_fn)(x_tilde)
    r_x = dsigma_dx[0, 0] + dsigma_dx[2, 1]
    r_y = dsigma_dx[2, 0] + dsigma_dx[1, 1]
    return jnp.stack([r_x, r_y])


def compute_stress_normalized(
    u_tilde_fn: PointVecFn,
    z_fn: PointScalarFn,
    coords_tilde: jax.Array,
    nu: float,
) -> jax.Array:
    """Vectorized dimensionless Cauchy stress on batch of normalized coordinates (N, 2)."""
    return jax.vmap(lambda pt: _single_stress_normalized(u_tilde_fn, z_fn, pt, nu))(coords_tilde)


def pde_residual_normalized(
    u_tilde_fn: PointVecFn,
    z_fn: PointScalarFn,
    coords_tilde: jax.Array,
    nu: float,
    scale_invariant: bool = False,
) -> jax.Array:
    """Vectorized dimensionless PDE residual [R_tilde_x, R_tilde_y] on batch (N, 2)."""
    return jax.vmap(
        lambda pt: _single_pde_residual_normalized(
            u_tilde_fn, z_fn, pt, nu, scale_invariant=scale_invariant
        )
    )(coords_tilde)


def bc_residuals_normalized(
    u_tilde_fn: PointVecFn,
    z_fn: PointScalarFn,
    top_coords_tilde: jax.Array,
    left_coords_tilde: jax.Array,
    right_coords_tilde: jax.Array,
    nu: float,
    p_tilde: float,
    scale_invariant_homogeneous: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute dimensionless Neumann boundary residuals on top, left, and right edges.

    When scale_invariant_homogeneous=True, homogeneous traction-free components
    (sigma_xx=0, sigma_xy=0) use unit-modulus stress sigma/E so E cannot cheat by
    collapsing to zero on free side boundaries, while top normal traction
    sigma_yy + p_tilde = 0 retains E = E0 * exp(z) to anchor absolute modulus scale.
    """
    top_stress = compute_stress_normalized(u_tilde_fn, z_fn, top_coords_tilde, nu)
    if scale_invariant_homogeneous:
        top_unit = jax.vmap(lambda pt: _single_stress_unit_normalized(u_tilde_fn, pt, nu))(
            top_coords_tilde
        )
        left_unit = jax.vmap(lambda pt: _single_stress_unit_normalized(u_tilde_fn, pt, nu))(
            left_coords_tilde
        )
        right_unit = jax.vmap(lambda pt: _single_stress_unit_normalized(u_tilde_fn, pt, nu))(
            right_coords_tilde
        )
        top_res = jnp.stack([top_stress[:, 1] + p_tilde, top_unit[:, 2]], axis=1)
        left_res = jnp.stack([left_unit[:, 0], left_unit[:, 2]], axis=1)
        right_res = jnp.stack([right_unit[:, 0], right_unit[:, 2]], axis=1)
        return top_res, left_res, right_res

    top_res = jnp.stack([top_stress[:, 1] + p_tilde, top_stress[:, 2]], axis=1)

    left_stress = compute_stress_normalized(u_tilde_fn, z_fn, left_coords_tilde, nu)
    left_res = jnp.stack([left_stress[:, 0], left_stress[:, 2]], axis=1)

    right_stress = compute_stress_normalized(u_tilde_fn, z_fn, right_coords_tilde, nu)
    right_res = jnp.stack([right_stress[:, 0], right_stress[:, 2]], axis=1)

    return top_res, left_res, right_res