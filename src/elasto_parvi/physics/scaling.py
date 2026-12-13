"""Dimensionless scaling helpers for coordinates, displacements, and Young's modulus.

将物理域 x in [0, 1]^2 映射至 tilde{x} = 2x - 1 in [-1, 1]^2，位移缩放为 tilde{u} = u / u_0，
杨氏模量取 E = E_0 exp(z)；
由此自然导出特征应力 sigma_0 = E_0 u_0 与无量纲施压 tilde{P}_0 = P_0 / (E_0 u_0)。
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

# Spatial derivative scaling factor: d/dx = COORD_SCALE * d/d(x_tilde) for x_tilde = 2x - 1
COORD_SCALE: float = 2.0


@dataclass(frozen=True)
class ScalingParams:
    """Characteristic physical scales for dimensionless 2D linear elasticity."""

    E0: float
    u0: float
    pressure: float
    nu: float

    def __post_init__(self) -> None:
        if self.E0 <= 0.0:
            raise ValueError(f"Reference modulus E0 must be positive, got {self.E0}.")
        if self.u0 <= 0.0:
            raise ValueError(f"Characteristic displacement u0 must be positive, got {self.u0}.")
        if not (0.0 <= self.nu < 0.5):
            raise ValueError(f"Poisson's ratio nu must satisfy 0 <= nu < 0.5, got {self.nu}.")

    @property
    def stress_scale(self) -> float:
        """Characteristic stress and PDE residual scale sigma_0 = E0 * u0."""
        return self.E0 * self.u0

    @property
    def dimensionless_pressure(self) -> float:
        """Dimensionless top pressure P_tilde = pressure / (E0 * u0)."""
        return self.pressure / self.stress_scale


def normalize_coords(coords: jax.Array) -> jax.Array:
    """Map physical coordinates x in [0, 1]^2 to normalized x_tilde = 2x - 1 in [-1, 1]^2."""
    return COORD_SCALE * coords - 1.0


def denormalize_coords(coords_tilde: jax.Array) -> jax.Array:
    """Map normalized coordinates x_tilde in [-1, 1]^2 back to physical x in [0, 1]^2."""
    return 0.5 * (coords_tilde + 1.0)


def normalize_displacement(u: jax.Array, u0: float) -> jax.Array:
    """Scale physical displacement u by characteristic amplitude u0."""
    return u / u0


def denormalize_displacement(u_tilde: jax.Array, u0: float) -> jax.Array:
    """Recover physical displacement u = u0 * u_tilde."""
    return u_tilde * u0


def physical_modulus_to_log(modulus: jax.Array, e0: float) -> jax.Array:
    """Convert physical Young's modulus E > 0 to dimensionless log-modulus z = log(E / E0)."""
    return jnp.log(modulus / e0)


def log_modulus_to_physical(z: jax.Array, e0: float) -> jax.Array:
    """Recover strictly positive physical Young's modulus E = E0 * exp(z)."""
    return e0 * jnp.exp(z)
