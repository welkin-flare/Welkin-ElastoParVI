"""Training metric logging, timing, and PyTree gradient-norm diagnostics."""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp


def tree_l2_norm(pytree: Any) -> jax.Array:
    """Compute global L2 norm across all array leaves in a PyTree."""
    leaves = jax.tree_util.tree_leaves(pytree)
    if not leaves:
        return jnp.asarray(0.0)
    sq_sum = sum(jnp.sum(jnp.square(leaf)) for leaf in leaves)
    return jnp.sqrt(sq_sum)


class StepLogger:
    """Simple wall-clock and scalar history tracker for PINN training."""

    def __init__(self) -> None:
        self.start_time = time.perf_counter()
        self.history: list[dict[str, float]] = []

    def record(self, step: int, metrics: dict[str, float], verbose: bool = True) -> None:
        elapsed = time.perf_counter() - self.start_time
        entry = {"step": float(step), "elapsed_s": elapsed, **metrics}
        self.history.append(entry)
        if verbose:
            parts = [f"step={step:6d}", f"t={elapsed:6.1f}s"]
            for key, val in metrics.items():
                val_str = f"{val:.3e}" if abs(val) < 1e-2 or abs(val) >= 1e3 else f"{val:.4f}"
                parts.append(f"{key}={val_str}")
            print(" | ".join(parts), flush=True)