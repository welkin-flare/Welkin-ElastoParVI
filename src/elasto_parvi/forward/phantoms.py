"""Heterogeneous Young's modulus phantom generators on Omega = [0, 1]^2.

支持 [0, 1]^2 区域（Omega）上的四种预设体膜：
均匀体膜（解析校验）、浅层单病灶、深层双病灶与异形肿瘤；
边界采用可调宽度的 tanh 阶跃函数，同时保留锐利边缘梯度与网格可解析性，
并记录病灶中心元信息供阶段四定位误差评估。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

@dataclass(frozen=True)
class LesionSpec:
    """Geometric and mechanical specification of a single stiff inclusion."""

    center: tuple[float, float]
    radius: float
    modulus: float
    transition_width: float = 0.015
    # Optional angular Fourier harmonics for irregular boundary:
    # r(theta) = radius * (1 + sum_k a_k * cos(k * (theta - phi_k)))
    harmonics: tuple[tuple[int, float, float], ...] = ()

    def signed_distance(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """Return signed distance-like indicator (< 0 inside lesion, > 0 outside)."""
        dx = x - self.center[0]
        dy = y - self.center[1]
        r = np.hypot(dx, dy)
        if not self.harmonics:
            return r - self.radius

        theta = np.arctan2(dy, dx)
        scale = np.ones_like(theta, dtype=np.float64)
        for order, amp, phase in self.harmonics:
            scale = scale + amp * np.cos(order * (theta - phase))
        r_eff = np.maximum(self.radius * scale, 1e-4)
        return r - r_eff


@dataclass(frozen=True)
class Phantom:
    """Analytical heterogeneous Young's modulus phantom E_true(x, y) > 0."""

    name: str
    background_modulus: float
    lesions: tuple[LesionSpec, ...] = field(default_factory=tuple)

    def __call__(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """Evaluate E_true(x, y) in float64 on arbitrary coordinate arrays."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        shape = np.broadcast_shapes(x_arr.shape, y_arr.shape)
        modulus = np.full(shape, self.background_modulus, dtype=np.float64)

        for lesion in self.lesions:
            sdf = lesion.signed_distance(x_arr, y_arr)
            if lesion.transition_width <= 0.0:
                weight = (sdf <= 0.0).astype(np.float64)
            else:
                # Smooth step: 1 inside (sdf < 0), 0 outside (sdf > 0)
                weight = 0.5 * (1.0 - np.tanh(sdf / lesion.transition_width))
            delta_e = lesion.modulus - self.background_modulus
            modulus = modulus + delta_e * weight

        if np.any(modulus <= 0.0):
            raise ValueError(f"Phantom '{self.name}' produced non-positive Young's modulus.")
        return modulus

    @property
    def lesion_centers(self) -> FloatArray:
        """Return array of shape (K, 2) containing ground-truth lesion centers."""
        if not self.lesions:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray([lesion.center for lesion in self.lesions], dtype=np.float64)

    @property
    def lesion_radii(self) -> FloatArray:
        """Return array of shape (K,) containing nominal lesion radii."""
        if not self.lesions:
            return np.empty((0,), dtype=np.float64)
        return np.asarray([lesion.radius for lesion in self.lesions], dtype=np.float64)


def _make_uniform(background_modulus: float = 10.0, **_: Any) -> Phantom:
    return Phantom(name="uniform", background_modulus=background_modulus, lesions=())


def _make_shallow_single(
    background_modulus: float = 10.0,
    transition_width: float = 0.015,
    **_: Any,
) -> Phantom:
    return Phantom(
        name="shallow_single",
        background_modulus=background_modulus,
        lesions=(
            LesionSpec(
                center=(0.50, 0.72),
                radius=0.13,
                modulus=40.0,
                transition_width=transition_width,
            ),
        ),
    )


def _make_deep_double(
    background_modulus: float = 10.0,
    transition_width: float = 0.015,
    **_: Any,
) -> Phantom:
    return Phantom(
        name="deep_double",
        background_modulus=background_modulus,
        lesions=(
            LesionSpec(
                center=(0.32, 0.68),
                radius=0.11,
                modulus=40.0,
                transition_width=transition_width,
            ),
            LesionSpec(
                center=(0.68, 0.30),
                radius=0.12,
                modulus=45.0,
                transition_width=transition_width,
            ),
        ),
    )


def _make_irregular_tumor(
    background_modulus: float = 10.0,
    transition_width: float = 0.015,
    **_: Any,
) -> Phantom:
    return Phantom(
        name="irregular_tumor",
        background_modulus=background_modulus,
        lesions=(
            LesionSpec(
                center=(0.52, 0.56),
                radius=0.15,
                modulus=42.0,
                transition_width=transition_width,
                harmonics=(
                    (2, 0.20, 0.45),
                    (3, 0.14, -0.70),
                    (4, 0.06, 0.20),
                ),
            ),
        ),
    )


_PHANTOM_REGISTRY: dict[str, Callable[..., Phantom]] = {
    "uniform": _make_uniform,
    "shallow_single": _make_shallow_single,
    "deep_double": _make_deep_double,
    "irregular_tumor": _make_irregular_tumor,
}


def build_phantom(name: str, **kwargs: Any) -> Phantom:
    """Instantiate a named phantom or custom lesion list."""
    if name == "custom":
        bg = float(kwargs.get("background_modulus", 10.0))
        lesion_dicts = kwargs.get("lesions", [])
        lesions = tuple(
            LesionSpec(
                center=(float(item["center"][0]), float(item["center"][1])),
                radius=float(item["radius"]),
                modulus=float(item["modulus"]),
                transition_width=float(item.get("transition_width", 0.015)),
                harmonics=tuple(
                    (int(h[0]), float(h[1]), float(h[2])) for h in item.get("harmonics", ())
                ),
            )
            for item in lesion_dicts
        )
        return Phantom(name="custom", background_modulus=bg, lesions=lesions)

    if name not in _PHANTOM_REGISTRY:
        supported = ", ".join(sorted(_PHANTOM_REGISTRY))
        raise ValueError(f"Unknown phantom '{name}'. Supported presets: {supported}, custom.")
    return _PHANTOM_REGISTRY[name](**kwargs)
