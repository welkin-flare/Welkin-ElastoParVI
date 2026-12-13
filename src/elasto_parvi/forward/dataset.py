"""Sparse sensor sampling, occlusion blind-zone masking, noise injection, and .npz I/O.

支持从连续域 Omega = [0, 1]^2 采样 N_d 个稀疏传感器观测点（默认 N_d = 100），
支持矩形/圆形局部传感器遮挡盲区掩码与多梯度高斯噪声注入，
并序列化为 .npz 文件供后续阶段直接转为 jax.Array。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from elasto_parvi.forward.fem_solver import FEMResult, interpolate_displacement
from elasto_parvi.forward.phantoms import Phantom

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class BlindZone:
    """Sensor occlusion blind-zone definition where no displacement sensors are placed."""

    kind: Literal["none", "rect", "circle"] = "none"
    # rect: (x_min, x_max, y_min, y_max); circle: (cx, cy, radius)
    params: tuple[float, ...] = ()

    def contains(self, coords: FloatArray) -> BoolArray:
        """Return boolean mask of points lying inside the occluded blind zone."""
        pts = np.asarray(coords, dtype=np.float64)
        if self.kind == "none":
            return np.zeros(pts.shape[0], dtype=bool)
        if self.kind == "rect":
            if len(self.params) != 4:
                raise ValueError("Rect blind zone requires 4 params: (x_min, x_max, y_min, y_max).")
            x_min, x_max, y_min, y_max = self.params
            return (
                (pts[:, 0] >= x_min)
                & (pts[:, 0] <= x_max)
                & (pts[:, 1] >= y_min)
                & (pts[:, 1] <= y_max)
            )
        if self.kind == "circle":
            if len(self.params) != 3:
                raise ValueError("Circle blind zone requires 3 params: (cx, cy, radius).")
            cx, cy, radius = self.params
            return np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) <= radius
        raise ValueError(f"Unsupported blind-zone kind: {self.kind}")


@dataclass(frozen=True)
class DatasetSpec:
    """Configuration for generating a sparse noisy observation dataset."""

    n_obs: int = 100
    noise_level: float = 0.05  # Relative Gaussian noise ratio (e.g., 0.05 = 5%)
    seed: int = 42
    # Small margin avoids sampling directly on y=0 where u=0 is already enforced by hard BC
    y_min_margin: float = 0.02
    x_margin: float = 0.02
    blind_zone: BlindZone = BlindZone()


def _sample_valid_sensor_coords(spec: DatasetSpec, rng: np.random.Generator) -> FloatArray:
    """Rejection-sample exactly spec.n_obs sensor coordinates outside the blind zone."""
    if spec.n_obs <= 0:
        raise ValueError(f"n_obs must be positive, got {spec.n_obs}.")

    collected: list[FloatArray] = []
    total = 0
    batch_size = max(spec.n_obs * 4, 256)

    for _ in range(200):
        cand_x = rng.uniform(spec.x_margin, 1.0 - spec.x_margin, size=batch_size)
        cand_y = rng.uniform(spec.y_min_margin, 1.0 - spec.x_margin, size=batch_size)
        cand = np.stack([cand_x, cand_y], axis=1)
        valid = cand[~spec.blind_zone.contains(cand)]
        if valid.shape[0] > 0:
            collected.append(valid)
            total += valid.shape[0]
            if total >= spec.n_obs:
                return np.concatenate(collected, axis=0)[: spec.n_obs]

    raise RuntimeError(
        "Failed to sample enough valid sensor points; check whether blind_zone covers the domain."
    )


def generate_observation_dataset(
    phantom: Phantom,
    fem_result: FEMResult,
    spec: DatasetSpec,
) -> dict[str, Any]:
    """Build a complete forward + sparse noisy observation dataset dictionary."""
    if spec.noise_level < 0.0:
        raise ValueError(f"noise_level must be non-negative, got {spec.noise_level}.")

    rng = np.random.default_rng(spec.seed)
    obs_coords = _sample_valid_sensor_coords(spec, rng)
    obs_u_clean = interpolate_displacement(fem_result, obs_coords)
    obs_e_true = phantom(obs_coords[:, 0], obs_coords[:, 1])

    # Relative Gaussian noise scaled by RMS displacement amplitude:
    # E[||eps||_2] / ||u_clean||_2 ~= noise_level
    u_rms = float(np.sqrt(np.mean(obs_u_clean**2)))
    noise_std = spec.noise_level * u_rms
    if noise_std > 0.0:
        noise = rng.normal(loc=0.0, scale=noise_std, size=obs_u_clean.shape)
        obs_u_noisy = obs_u_clean + noise
    else:
        obs_u_noisy = obs_u_clean.copy()

    # Grid-level blind-zone mask for visualization & uncertainty calibration evaluation
    grid_pts = np.stack([fem_result.grid_x.ravel(), fem_result.grid_y.ravel()], axis=1)
    grid_blind_mask = spec.blind_zone.contains(grid_pts).reshape(fem_result.grid_x.shape)

    # Characteristic displacement scale u0 for Stage 2 dimensionless scaling
    u_scale = float(np.max(np.abs(np.stack([fem_result.ux, fem_result.uy], axis=-1))))

    return {
        # Metadata
        "phantom_name": np.asarray(phantom.name),
        "nx": np.asarray(fem_result.nx, dtype=np.int64),
        "ny": np.asarray(fem_result.ny, dtype=np.int64),
        "nu": np.asarray(fem_result.nu, dtype=np.float64),
        "pressure": np.asarray(fem_result.pressure, dtype=np.float64),
        "E0": np.asarray(phantom.background_modulus, dtype=np.float64),
        "u0": np.asarray(max(u_scale, 1e-12), dtype=np.float64),
        "noise_level": np.asarray(spec.noise_level, dtype=np.float64),
        "noise_std": np.asarray(noise_std, dtype=np.float64),
        "seed": np.asarray(spec.seed, dtype=np.int64),
        "blind_zone_kind": np.asarray(spec.blind_zone.kind),
        "blind_zone_params": np.asarray(spec.blind_zone.params, dtype=np.float64),
        # Ground-truth lesion geometry for Phase 4 metrics
        "lesion_centers": phantom.lesion_centers,
        "lesion_radii": phantom.lesion_radii,
        # FEM full-field ground truth
        "grid_x": fem_result.grid_x,
        "grid_y": fem_result.grid_y,
        "grid_ux": fem_result.ux,
        "grid_uy": fem_result.uy,
        "grid_E": fem_result.youngs_modulus,
        "grid_blind_mask": grid_blind_mask,
        "elem_sigma_xx": fem_result.elem_sigma_xx,
        "elem_sigma_yy": fem_result.elem_sigma_yy,
        "elem_sigma_xy": fem_result.elem_sigma_xy,
        "force_residual_abs": np.asarray(fem_result.force_residual_abs, dtype=np.float64),
        "force_residual_rel": np.asarray(fem_result.force_residual_rel, dtype=np.float64),
        # Sparse sensor observations
        "obs_coords": obs_coords,
        "obs_u_clean": obs_u_clean,
        "obs_u_noisy": obs_u_noisy,
        "obs_E_true": obs_e_true,
    }


def save_dataset_npz(dataset: dict[str, Any], output_path: str | Path) -> Path:
    """Save dataset dictionary to compressed .npz file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dataset)
    return path


def load_dataset_npz(input_path: str | Path) -> dict[str, np.ndarray]:
    """Load dataset dictionary from .npz file."""
    with np.load(input_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}

    