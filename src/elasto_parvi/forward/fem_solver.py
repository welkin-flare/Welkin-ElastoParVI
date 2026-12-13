"""2D plane-stress linear elasticity Q4 FEM solver with sparse direct solve.

采用结构化 Q4 双线性四边形单元与 2*2 Gauss 积分，
在每个高斯积分点直接采样空间变系数 E(x_g, y_g)，
通过 np.einsum 向量化组装全局稀疏刚度矩阵，
并在自由自由度子系统上使用 scipy.sparse.linalg.spsolve 双精度求解，
同时提供等参双线性位移插值接口与单元中心应力回算。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FEMResult:
    """Structured output from the 2D plane-stress Q4 FEM solver."""

    nx: int
    ny: int
    nu: float
    pressure: float
    grid_x: FloatArray  # (ny + 1, nx + 1)
    grid_y: FloatArray  # (ny + 1, nx + 1)
    ux: FloatArray  # (ny + 1, nx + 1)
    uy: FloatArray  # (ny + 1, nx + 1)
    youngs_modulus: FloatArray  # (ny + 1, nx + 1)
    elem_sigma_xx: FloatArray  # (ny, nx) at element centers
    elem_sigma_yy: FloatArray  # (ny, nx) at element centers
    elem_sigma_xy: FloatArray  # (ny, nx) at element centers
    force_residual_abs: float
    force_residual_rel: float
    reaction_force_x: float
    reaction_force_y: float


def _plane_stress_unit_constitutive(nu: float) -> FloatArray:
    """Return D(E=1, nu) for 2D plane stress using engineering shear strain gamma_xy."""
    if not (0.0 <= nu < 0.5):
        raise ValueError(f"Poisson's ratio nu must satisfy 0 <= nu < 0.5, got {nu}.")
    coeff = 1.0 / (1.0 - nu * nu)
    return coeff * np.array(
        [
            [1.0, nu, 0.0],
            [nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - nu)],
        ],
        dtype=np.float64,
    )


def _q4_b_matrix(xi: float, eta: float, hx: float, hy: float) -> FloatArray:
    """Compute 3x8 strain-displacement matrix B at local coordinates (xi, eta)."""
    # Local node ordering: BL(-1,-1), BR(+1,-1), TR(+1,+1), TL(-1,+1)
    xi_n = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    eta_n = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)

    dn_dxi = 0.25 * xi_n * (1.0 + eta_n * eta)
    dn_deta = 0.25 * (1.0 + xi_n * xi) * eta_n

    dn_dx = (2.0 / hx) * dn_dxi
    dn_dy = (2.0 / hy) * dn_deta

    b_mat = np.zeros((3, 8), dtype=np.float64)
    b_mat[0, 0::2] = dn_dx
    b_mat[1, 1::2] = dn_dy
    b_mat[2, 0::2] = dn_dy
    b_mat[2, 1::2] = dn_dx
    return b_mat


def solve_plane_stress_fem(
    modulus_fn: Callable[[FloatArray, FloatArray], FloatArray],
    nx: int = 64,
    ny: int = 64,
    nu: float = 0.45,
    pressure: float = 1.0,
    residual_tol: float = 1e-6,
) -> FEMResult:
    """Solve div(sigma) = 0 on Omega = [0, 1]^2 using bilinear Q4 elements.

    Boundary conditions:
        - Bottom (y = 0): u_x = 0, u_y = 0 (fixed Dirichlet)
        - Top (y = 1): sigma_yy = -pressure, sigma_xy = 0 (uniform downward traction)
        - Left/Right (x in {0, 1}): sigma_xx = 0, sigma_xy = 0 (traction-free Neumann)
    """
    if nx < 2 or ny < 2:
        raise ValueError(f"Mesh resolution must be >= 2 in each direction, got ({nx}, {ny}).")

    hx = 1.0 / nx
    hy = 1.0 / ny
    det_j = 0.25 * hx * hy

    xs = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")

    n_nodes = (nx + 1) * (ny + 1)
    n_dofs = 2 * n_nodes
    n_elems = nx * ny

    # Element connectivity: flattened element index e = iy * nx + ix
    ex, ey = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    ex_flat = ex.ravel()
    ey_flat = ey.ravel()

    n0 = ey_flat * (nx + 1) + ex_flat
    n1 = n0 + 1
    n2 = n0 + (nx + 1) + 1
    n3 = n0 + (nx + 1)
    elem_nodes = np.stack([n0, n1, n2, n3], axis=1)  # (n_elems, 4)

    elem_dofs = np.empty((n_elems, 8), dtype=np.int64)
    elem_dofs[:, 0::2] = 2 * elem_nodes
    elem_dofs[:, 1::2] = 2 * elem_nodes + 1

    # 2x2 Gauss quadrature points in local [-1, 1]^2
    gp = 1.0 / np.sqrt(3.0)
    gauss_pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]

    d_unit = _plane_stress_unit_constitutive(nu)
    k_ref = np.empty((4, 8, 8), dtype=np.float64)
    gauss_x = np.empty((n_elems, 4), dtype=np.float64)
    gauss_y = np.empty((n_elems, 4), dtype=np.float64)

    x0 = ex_flat * hx
    y0 = ey_flat * hy

    for g_idx, (xi, eta) in enumerate(gauss_pts):
        b_mat = _q4_b_matrix(xi, eta, hx, hy)
        k_ref[g_idx] = (b_mat.T @ d_unit @ b_mat) * det_j
        gauss_x[:, g_idx] = x0 + 0.5 * (xi + 1.0) * hx
        gauss_y[:, g_idx] = y0 + 0.5 * (eta + 1.0) * hy

    e_gauss = np.asarray(modulus_fn(gauss_x, gauss_y), dtype=np.float64)
    if np.any(e_gauss <= 0.0):
        raise ValueError("Young's modulus must be strictly positive at all Gauss points.")

    # Vectorized element stiffness assembly: K_e = sum_g E(x_g, y_g) * K_ref[g]
    k_elem = np.einsum("eg,gij->eij", e_gauss, k_ref)

    rows = np.repeat(elem_dofs, 8, axis=1).ravel()
    cols = np.tile(elem_dofs, (1, 8)).ravel()
    k_global = sparse.coo_matrix((k_elem.ravel(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsc()

    # Global load vector from uniform downward pressure on top edge (y = 1)
    f_global = np.zeros(n_dofs, dtype=np.float64)
    top_left_nodes = ny * (nx + 1) + np.arange(nx, dtype=np.int64)
    top_right_nodes = top_left_nodes + 1
    half_edge_load = -0.5 * pressure * hx
    np.add.at(f_global, 2 * top_left_nodes + 1, half_edge_load)
    np.add.at(f_global, 2 * top_right_nodes + 1, half_edge_load)

    # Bottom fixed Dirichlet boundary (y = 0): u_x = 0, u_y = 0
    bottom_nodes = np.arange(nx + 1, dtype=np.int64)
    fixed_dofs = np.concatenate([2 * bottom_nodes, 2 * bottom_nodes + 1])
    free_mask = np.ones(n_dofs, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.flatnonzero(free_mask)

    k_ff = k_global[free_dofs, :][:, free_dofs].tocsc()
    f_f = f_global[free_dofs]

    u_f = spsolve(k_ff, f_f)
    u_global = np.zeros(n_dofs, dtype=np.float64)
    u_global[free_dofs] = u_f

    # Nodal force balance residual verification on free DOFs
    r_full = k_global @ u_global - f_global
    r_free = r_full[free_dofs]
    force_residual_abs = float(np.linalg.norm(r_free))
    f_norm = float(np.linalg.norm(f_f))
    force_residual_rel = force_residual_abs / max(f_norm, 1e-15)

    if force_residual_rel >= residual_tol:
        raise RuntimeError(
            f"FEM force balance residual {force_residual_rel:.3e} "
            f"exceeds tolerance {residual_tol:.3e}."
        )

    # Global reaction forces on bottom fixed boundary
    reaction_x = float(np.sum(r_full[2 * bottom_nodes]))
    reaction_y = float(np.sum(r_full[2 * bottom_nodes + 1]))

    ux = u_global[0::2].reshape(ny + 1, nx + 1)
    uy = u_global[1::2].reshape(ny + 1, nx + 1)
    youngs_modulus = np.asarray(modulus_fn(grid_x, grid_y), dtype=np.float64)

    # Recover element-center stresses for physical diagnostics
    b_center = _q4_b_matrix(0.0, 0.0, hx, hy)
    xc = x0 + 0.5 * hx
    yc = y0 + 0.5 * hy
    e_center = np.asarray(modulus_fn(xc, yc), dtype=np.float64)
    u_elem = u_global[elem_dofs]  # (n_elems, 8)
    strain_center = u_elem @ b_center.T  # (n_elems, 3)
    stress_center = (strain_center @ d_unit.T) * e_center[:, None]

    return FEMResult(
        nx=nx,
        ny=ny,
        nu=nu,
        pressure=pressure,
        grid_x=grid_x,
        grid_y=grid_y,
        ux=ux,
        uy=uy,
        youngs_modulus=youngs_modulus,
        elem_sigma_xx=stress_center[:, 0].reshape(ny, nx),
        elem_sigma_yy=stress_center[:, 1].reshape(ny, nx),
        elem_sigma_xy=stress_center[:, 2].reshape(ny, nx),
        force_residual_abs=force_residual_abs,
        force_residual_rel=force_residual_rel,
        reaction_force_x=reaction_x,
        reaction_force_y=reaction_y,
    )


def interpolate_displacement(
    fem_result: FEMResult,
    coords: FloatArray,
) -> FloatArray:
    """Interpolate Q4 FEM displacement (u_x, u_y) at query points in [0, 1]^2."""
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected coords of shape (N, 2), got {pts.shape}.")
    if np.any(pts < -1e-12) or np.any(pts > 1.0 + 1e-12):
        raise ValueError("Query coordinates must lie inside Omega = [0, 1]^2.")

    x = np.clip(pts[:, 0], 0.0, 1.0)
    y = np.clip(pts[:, 1], 0.0, 1.0)

    hx = 1.0 / fem_result.nx
    hy = 1.0 / fem_result.ny

    ix = np.clip(np.floor(x / hx).astype(np.int64), 0, fem_result.nx - 1)
    iy = np.clip(np.floor(y / hy).astype(np.int64), 0, fem_result.ny - 1)

    xi = 2.0 * (x - ix * hx) / hx - 1.0
    eta = 2.0 * (y - iy * hy) / hy - 1.0

    w0 = 0.25 * (1.0 - xi) * (1.0 - eta)
    w1 = 0.25 * (1.0 + xi) * (1.0 - eta)
    w2 = 0.25 * (1.0 + xi) * (1.0 + eta)
    w3 = 0.25 * (1.0 - xi) * (1.0 + eta)

    ux_vals = (
        w0 * fem_result.ux[iy, ix]
        + w1 * fem_result.ux[iy, ix + 1]
        + w2 * fem_result.ux[iy + 1, ix + 1]
        + w3 * fem_result.ux[iy + 1, ix]
    )
    uy_vals = (
        w0 * fem_result.uy[iy, ix]
        + w1 * fem_result.uy[iy, ix + 1]
        + w2 * fem_result.uy[iy + 1, ix + 1]
        + w3 * fem_result.uy[iy + 1, ix]
    )
    return np.stack([ux_vals, uy_vals], axis=1)