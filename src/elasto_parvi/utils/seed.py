"""JAX PRNGKey management helpers."""

from __future__ import annotations

import jax


def make_prng_key(seed: int) -> jax.Array:
    """Create a deterministic JAX PRNGKey from an integer seed."""
    return jax.random.PRNGKey(int(seed))