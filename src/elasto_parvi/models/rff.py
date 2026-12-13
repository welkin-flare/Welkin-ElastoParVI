"""Random Fourier Features (RFF) high-frequency positional encoding layer in Equinox.
接收归一化坐标 tilde{x} in [-1, 1]^2；矩阵 B 既通过 jax.lax.stop_gradient 阻断前向图梯度，
又通过下方的 trainable_filter_spec 与 eqx.partition 严格隔离于静态 PyTree 中。 
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


class RandomFourierFeatures(eqx.Module):
    """Frozen Gaussian Random Fourier Feature mapping on normalized coords [-1, 1]^2.

    gamma(x_tilde) = [cos(2 * pi * B @ x_tilde), sin(2 * pi * B @ x_tilde)]^T
    where B in R^{num_features x in_dim}, B_ij ~ N(0, sigma_rff^2).
    """

    B: jax.Array
    in_dim: int = eqx.field(static=True)
    num_features: int = eqx.field(static=True)
    sigma: float = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int = 2,
        num_features: int = 32,
        sigma: float = 1.5,
        *,
        key: jax.Array,
    ) -> None:
        if num_features <= 0:
            raise ValueError(f"num_features must be positive, got {num_features}.")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        self.in_dim = in_dim
        self.num_features = num_features
        self.sigma = float(sigma)
        self.B = jax.random.normal(key, shape=(num_features, in_dim)) * self.sigma

    @property
    def out_dim(self) -> int:
        return 2 * self.num_features

    def __call__(self, x_tilde: jax.Array) -> jax.Array:
        """Encode single point (2,) or batch (N, 2) normalized coordinates."""
        # Defense-in-depth alongside eqx.partition(trainable_filter_spec)
        b_frozen = jax.lax.stop_gradient(self.B)
        proj = 2.0 * jnp.pi * jnp.matmul(x_tilde, b_frozen.T)
        return jnp.concatenate([jnp.cos(proj), jnp.sin(proj)], axis=-1)
