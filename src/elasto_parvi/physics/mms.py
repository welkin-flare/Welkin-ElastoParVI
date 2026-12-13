"""SymPy Method of Manufactured Solutions (MMS) generator for 2D plane-stress elasticity.
基于 SymPy 精确符号推演制造解源项，对应 Protocol.md 附录 B 约定的解析检验场
u_x = sin(pi x)sin(pi y), u_y = cos(pi x)sin(pi y), E(x, y) = 10 + 5sin(2pi x)。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sympy as sp
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MMSCase:
    """Symbolic and lambdified exact fields for MMS verification."""

    nu: float
    ux_expr: sp.Expr
    uy_expr: sp.Expr
    e_expr: sp.Expr
    rx_expr: sp.Expr
    ry_expr: sp.Expr
    eval_stress: Callable[[FloatArray, FloatArray], FloatArray]
    eval_residual: Callable[[FloatArray, FloatArray], FloatArray]


def build_default_mms_case(nu: float = 0.45) -> MMSCase:
    """Construct the canonical variable-coefficient MMS case via SymPy.

    Analytical solution:
        u_x(x, y) = sin(pi * x) * sin(pi * y)
        u_y(x, y) = cos(pi * x) * sin(pi * y)
        E(x, y)   = 10 + 5 * sin(2 * pi * x)
    """
    x, y = sp.symbols("x y", real=True)
    nu_s = sp.Float(nu)

    ux = sp.sin(sp.pi * x) * sp.sin(sp.pi * y)
    uy = sp.cos(sp.pi * x) * sp.sin(sp.pi * y)
    e_field = sp.Integer(10) + sp.Integer(5) * sp.sin(2 * sp.pi * x)

    dux_dx = sp.diff(ux, x)
    dux_dy = sp.diff(ux, y)
    duy_dx = sp.diff(uy, x)
    duy_dy = sp.diff(uy, y)

    c_norm = e_field / (1 - nu_s**2)
    c_shear = e_field / (2 * (1 + nu_s))

    sigma_xx = c_norm * (dux_dx + nu_s * duy_dy)
    sigma_yy = c_norm * (nu_s * dux_dx + duy_dy)
    sigma_xy = c_shear * (dux_dy + duy_dx)

    rx = sp.diff(sigma_xx, x) + sp.diff(sigma_xy, y)
    ry = sp.diff(sigma_xy, x) + sp.diff(sigma_yy, y)

    stress_fn = sp.lambdify((x, y), (sigma_xx, sigma_yy, sigma_xy), modules="numpy")
    res_fn = sp.lambdify((x, y), (rx, ry), modules="numpy")

    def eval_stress(xs: FloatArray, ys: FloatArray) -> FloatArray:
        sxx, syy, sxy = stress_fn(xs, ys)
        return np.stack([np.asarray(sxx), np.asarray(syy), np.asarray(sxy)], axis=-1).astype(
            np.float64
        )

    def eval_residual(xs: FloatArray, ys: FloatArray) -> FloatArray:
        rx_v, ry_v = res_fn(xs, ys)
        return np.stack([np.asarray(rx_v), np.asarray(ry_v)], axis=-1).astype(np.float64)

    return MMSCase(
        nu=nu,
        ux_expr=ux,
        uy_expr=uy,
        e_expr=e_field,
        rx_expr=rx,
        ry_expr=ry,
        eval_stress=eval_stress,
        eval_residual=eval_residual,
    )