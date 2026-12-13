"""Stage 1 unit tests: FEM solver accuracy, force balance residual < 1e-6, and dataset I/O.

1. 解析解精确验证（nu = 0 均匀体模）
   此时 u(x, y) = [0, -(P_0/E)y]^T 严格满足全部混合边界条件，双线性 Q4 单元可达到机器精度。
2. 全预设体模力平衡残差校验
   验证所有异质体模节点力平衡残差 < 10^{-6}、底部固定位移严格为零、
   全局竖直反力与顶部施压完全平衡（R_y = +P_0，水平反力 R_x = 0）。
3. 等参插值精度校验
   验证任意连续查询点的 Q4 双线性插值与解析位移场一致。
4. 稀疏观测、遮挡盲区与 .npz 往返校验
   验证传感器严格避开盲区、噪声水平符合统计预期且序列化无损。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from elasto_parvi.forward import (
    BlindZone,
    DatasetSpec,
    build_phantom,
    generate_observation_dataset,
    interpolate_displacement,
    load_dataset_npz,
    save_dataset_npz,
    solve_plane_stress_fem,
)


def test_analytical_uniaxial_compression_nu_zero() -> None:
    """When nu=0 and E is constant, exact solution is u_x=0, u_y=-(P0/E)*y."""
    e0 = 10.0
    p0 = 1.5
    phantom = build_phantom("uniform", background_modulus=e0)
    res = solve_plane_stress_fem(phantom, nx=24, ny=24, nu=0.0, pressure=p0)

    expected_ux = np.zeros_like(res.grid_x)
    expected_uy = -(p0 / e0) * res.grid_y

    assert res.force_residual_rel < 1e-12
    np.testing.assert_allclose(res.ux, expected_ux, atol=1e-12)
    np.testing.assert_allclose(res.uy, expected_uy, atol=1e-12)
    np.testing.assert_allclose(res.elem_sigma_yy, -p0, atol=1e-11)
    np.testing.assert_allclose(res.elem_sigma_xx, 0.0, atol=1e-11)
    np.testing.assert_allclose(res.elem_sigma_xy, 0.0, atol=1e-11)


@pytest.mark.parametrize("phantom_name", ["shallow_single", "deep_double", "irregular_tumor"])
def test_heterogeneous_phantoms_force_balance_and_bcs(phantom_name: str) -> None:
    """Verify nodal force balance residual < 1e-6, bottom Dirichlet BC, and global equilibrium."""
    pressure = 1.0
    phantom = build_phantom(phantom_name, background_modulus=10.0)
    res = solve_plane_stress_fem(phantom, nx=40, ny=40, nu=0.45, pressure=pressure)

    # 1. Acceptance criterion from ARCHITECTURE.md: force balance residual < 1e-6
    assert res.force_residual_rel < 1e-6
    # 2. Exact bottom fixed Dirichlet boundary condition u(x, 0) = 0
    np.testing.assert_array_equal(res.ux[0, :], 0.0)
    np.testing.assert_array_equal(res.uy[0, :], 0.0)
    # 3. Global static equilibrium: bottom reaction force balances top downward pressure
    assert np.isclose(res.reaction_force_y, pressure, rtol=1e-10, atol=1e-10)
    assert np.isclose(res.reaction_force_x, 0.0, atol=1e-10)
    # 4. Top boundary moves downward under compressive pressure
    assert np.all(res.uy[-1, :] < 0.0)


def test_q4_interpolation_matches_exact_linear_field() -> None:
    """Verify Q4 isoparametric interpolation reproduces linear displacement at arbitrary points."""
    e0 = 12.0
    p0 = 2.4
    phantom = build_phantom("uniform", background_modulus=e0)
    res = solve_plane_stress_fem(phantom, nx=16, ny=16, nu=0.0, pressure=p0)

    rng = np.random.default_rng(123)
    pts = rng.uniform(0.0, 1.0, size=(50, 2))
    u_interp = interpolate_displacement(res, pts)

    np.testing.assert_allclose(u_interp[:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(u_interp[:, 1], -(p0 / e0) * pts[:, 1], atol=1e-12)


def test_dataset_blind_zone_noise_and_npz_roundtrip(tmp_path: Path) -> None:
    """Verify blind-zone exclusion, Gaussian noise magnitude, and .npz persistence."""
    phantom = build_phantom("deep_double", background_modulus=10.0)
    res = solve_plane_stress_fem(phantom, nx=32, ny=32, nu=0.45, pressure=1.0)

    bz = BlindZone(kind="rect", params=(0.55, 0.95, 0.20, 0.75))
    spec = DatasetSpec(n_obs=100, noise_level=0.05, seed=7, blind_zone=bz)
    dataset = generate_observation_dataset(phantom, res, spec)

    assert dataset["obs_coords"].shape == (100, 2)
    assert dataset["obs_u_noisy"].shape == (100, 2)
    assert not np.any(bz.contains(dataset["obs_coords"]))

    # Empirical relative noise should be close to 5%
    diff = dataset["obs_u_noisy"] - dataset["obs_u_clean"]
    emp_rel_noise = np.linalg.norm(diff) / np.linalg.norm(dataset["obs_u_clean"])
    assert 0.03 < emp_rel_noise < 0.08

    out_file = save_dataset_npz(dataset, tmp_path / "deep_double_test.npz")
    loaded = load_dataset_npz(out_file)
    assert loaded["phantom_name"].item() == "deep_double"
    assert loaded["lesion_centers"].shape == (2, 2)
    np.testing.assert_allclose(loaded["obs_u_noisy"], dataset["obs_u_noisy"])