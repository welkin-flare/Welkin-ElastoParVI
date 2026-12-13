"""Dual-branch decoupled Equinox PINN: hard-BC DisplacementNet and RFF ModulusNet.

DisplacementNet：统一接收 tilde{x} = (tilde{x}, tilde{y}) in [-1, 1]^2，
通过 (tilde{y} + 1) / 2 * hat{u}_theta(tilde{x}, tilde{y}) 精确施加底部固定边界。
ModulusNet：支持 use_rff: bool 开关（直接服务 RFF 消融实验），输出对数模量 z
并提供可选截断上限 z_clip 防止 exp(z) 在 float32 训练初期数值溢出。
trainable_filter_spec & partition_trainable：兼容单粒子与阶段三 vmap 堆叠的多粒子 PyTree，
自动将任意嵌套层级中的 RandomFourierFeatures.B 划入 static 分区。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from elasto_parvi.models.rff import RandomFourierFeatures


def _get_activation(name: str) -> Callable[[jax.Array], jax.Array]:
    registry: dict[str, Callable[[jax.Array], jax.Array]] = {
        "tanh": jax.nn.tanh,
        "silu": jax.nn.silu,
        "gelu": jax.nn.gelu,
        "sin": jnp.sin,
    }
    if name not in registry:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {sorted(registry)}.")
    return registry[name]


class DisplacementNet(eqx.Module):
    """Hard-boundary MLP modeling smooth dimensionless displacement u_tilde(x_tilde).

    Enforces u(x, y=0) = 0 identically via factor (y_tilde + 1) / 2 = y.
    Optionally augments normalized coordinates with mild frozen RFF features to capture
    sharp strain kinks across heterogeneous stiffness interfaces.
    """

    rff: RandomFourierFeatures | None
    mlp: eqx.nn.MLP

    def __init__(
        self,
        width: int = 64,
        depth: int = 4,
        activation: str = "tanh",
        use_rff: bool = False,
        rff_features: int = 24,
        rff_sigma: float = 0.45,
        *,
        key: jax.Array,
    ) -> None:
        k_rff, k_mlp = jax.random.split(key)
        if use_rff:
            self.rff = RandomFourierFeatures(
                in_dim=2,
                num_features=rff_features,
                sigma=rff_sigma,
                key=k_rff,
            )
            in_size = 2 + self.rff.out_dim
        else:
            self.rff = None
            in_size = 2
        self.mlp = eqx.nn.MLP(
            in_size=in_size,
            out_size=2,
            width_size=width,
            depth=depth,
            activation=_get_activation(activation),
            key=k_mlp,
        )

    def __call__(self, x_tilde: jax.Array) -> jax.Array:
        """Evaluate dimensionless displacement at a single normalized point (2,)."""
        if self.rff is not None:
            feat = jnp.concatenate([x_tilde, self.rff(x_tilde)], axis=-1)
        else:
            feat = x_tilde
        raw_u = self.mlp(feat)
        y_phys = 0.5 * (x_tilde[1] + 1.0)
        return y_phys * raw_u


class ModulusNet(eqx.Module):
    """RFF-augmented MLP modeling dimensionless log-modulus z(x_tilde) = log(E / E0)."""

    rff: RandomFourierFeatures | None
    mlp: eqx.nn.MLP
    z_clip: float | None = eqx.field(static=True)

    def __init__(
        self,
        width: int = 64,
        depth: int = 4,
        activation: str = "tanh",
        use_rff: bool = True,
        rff_features: int = 32,
        rff_sigma: float = 1.5,
        z_clip: float | None = 5.0,
        *,
        key: jax.Array,
    ) -> None:
        k_rff, k_mlp = jax.random.split(key)
        if use_rff:
            self.rff = RandomFourierFeatures(
                in_dim=2,
                num_features=rff_features,
                sigma=rff_sigma,
                key=k_rff,
            )
            in_size = self.rff.out_dim
        else:
            self.rff = None
            in_size = 2

        self.mlp = eqx.nn.MLP(
            in_size=in_size,
            out_size=1,
            width_size=width,
            depth=depth,
            activation=_get_activation(activation),
            key=k_mlp,
        )
        self.z_clip = z_clip

    def __call__(self, x_tilde: jax.Array) -> jax.Array:
        """Evaluate scalar log-modulus z at a single normalized point (2,)."""
        feat = self.rff(x_tilde) if self.rff is not None else x_tilde
        z = jnp.squeeze(self.mlp(feat), axis=-1)
        if self.z_clip is not None:
            z = jnp.clip(z, -self.z_clip, self.z_clip)
        return z


class ElasticityPINN(eqx.Module):
    """Decoupled dual-branch PINN combining DisplacementNet and ModulusNet."""

    disp_net: DisplacementNet
    mod_net: ModulusNet

    def __init__(
        self,
        disp_width: int = 64,
        disp_depth: int = 4,
        mod_width: int = 64,
        mod_depth: int = 4,
        activation: str = "tanh",
        disp_activation: str | None = None,
        disp_use_rff: bool = False,
        disp_rff_features: int = 24,
        disp_rff_sigma: float = 0.45,
        use_rff: bool = True,
        rff_features: int = 32,
        rff_sigma: float = 1.5,
        z_clip: float | None = 5.0,
        *,
        key: jax.Array,
    ) -> None:
        k_disp, k_mod = jax.random.split(key)
        self.disp_net = DisplacementNet(
            width=disp_width,
            depth=disp_depth,
            activation=disp_activation if disp_activation is not None else activation,
            use_rff=disp_use_rff,
            rff_features=disp_rff_features,
            rff_sigma=disp_rff_sigma,
            key=k_disp,
        )
        self.mod_net = ModulusNet(
            width=mod_width,
            depth=mod_depth,
            activation=activation,
            use_rff=use_rff,
            rff_features=rff_features,
            rff_sigma=rff_sigma,
            z_clip=z_clip,
            key=k_mod,
        )

    def predict_u_tilde(self, x_tilde: jax.Array) -> jax.Array:
        """Predict dimensionless displacement at a single point (2,)."""
        return self.disp_net(x_tilde)

    def predict_z(self, x_tilde: jax.Array) -> jax.Array:
        """Predict scalar log-modulus z at a single point (2,)."""
        return self.mod_net(x_tilde)

    def predict_modulus(self, x_tilde: jax.Array, e0: float) -> jax.Array:
        """Predict strictly positive physical Young's modulus E = E0 * exp(z) at (2,)."""
        return e0 * jnp.exp(self.mod_net(x_tilde))

    def predict_u_tilde_batch(self, coords_tilde: jax.Array) -> jax.Array:
        """Vectorized dimensionless displacement prediction on batch (N, 2)."""
        return jax.vmap(self.disp_net)(coords_tilde)

    def predict_z_batch(self, coords_tilde: jax.Array) -> jax.Array:
        """Vectorized log-modulus prediction on batch (N, 2)."""
        return jax.vmap(self.mod_net)(coords_tilde)

    def predict_modulus_batch(self, coords_tilde: jax.Array, e0: float) -> jax.Array:
        """Vectorized strictly positive Young's modulus prediction on batch (N, 2)."""
        return e0 * jnp.exp(self.predict_z_batch(coords_tilde))

    def __call__(self, x_tilde: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self.disp_net(x_tilde), self.mod_net(x_tilde)


def trainable_filter_spec(model: Any) -> Any:
    """Build boolean PyTree mask isolating trainable weights while freezing RFF matrices."""

    def _map_node(node: Any) -> Any:
        if isinstance(node, RandomFourierFeatures):
            return jax.tree_util.tree_map(lambda _: False, node)
        return eqx.is_inexact_array(node)

    return jax.tree_util.tree_map(
        _map_node,
        model,
        is_leaf=lambda x: isinstance(x, RandomFourierFeatures),
    )


def partition_trainable(model: Any) -> tuple[Any, Any]:
    """Partition an Equinox PyTree into (trainable_params, static_including_frozen_rff)."""
    return eqx.partition(model, trainable_filter_spec(model))