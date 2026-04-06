"""Synthetic random matrices for arXiv:2411.02764v1 experiments (GOE, principal minor corruption)."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def goe_matrix(n: int, key: jax.Array) -> jax.Array:
    """Symmetric GOE with off-diagonal variance 1/n and diagonal variance 2/n."""
    k1, k2 = jax.random.split(key)
    off = jax.random.normal(k1, (n, n), dtype=jnp.float64) / jnp.sqrt(float(n))
    upper = jnp.triu(off, 1)
    sym = upper + upper.T
    diag = jax.random.normal(k2, (n,), dtype=jnp.float64) * jnp.sqrt(2.0 / float(n))
    return sym + jnp.diag(diag)


def principal_minor_corruption(
    x: jax.Array,
    key: jax.Array,
    eps: float,
    block_strength: float,
) -> tuple[jax.Array, jax.Array]:
    """Build Y = X + E with E supported on S x S, |S| = max(1, floor(eps * n)).

    Returns
    -------
    y : jax.Array
        Corrupted matrix.
    s_mask : jax.Array
        Boolean mask of shape (n,) indicating indices in S.
    """
    n = x.shape[0]
    s_size = max(1, int(jnp.floor(float(eps) * float(n))))
    key_p, key_e = jax.random.split(key)
    perm = jax.random.permutation(key_p, n)
    s_indices = perm[:s_size]
    e_block = jax.random.normal(key_e, (s_size, s_size), dtype=jnp.float64)
    e_block = (e_block + e_block.T) / jnp.sqrt(2.0)
    e_block = block_strength * e_block
    e = jnp.zeros_like(x)
    e = e.at[s_indices[:, None], s_indices].set(e_block)
    return x + e, s_indices


def entrywise_sparse_corruption(
    x: jax.Array,
    key: jax.Array,
    p: float,
    strength: float,
) -> jax.Array:
    """Add symmetric sparse Gaussian noise on random off-diagonal entries (Bernoulli mask).

    Each upper-triangular entry is independently selected with probability ``p``;
    selected entries receive independent Gaussian noise scaled by ``strength``/sqrt(n).
    This is **not** an ε-principal minor: corruption can be spread across the matrix.
    """
    n = x.shape[0]
    k1, k2 = jax.random.split(key)
    mask_u = jax.random.bernoulli(k1, p, (n, n)).astype(jnp.float64)
    mask_u = jnp.triu(mask_u, 1)
    noise_u = jax.random.normal(k2, (n, n), dtype=jnp.float64) * (strength / jnp.sqrt(float(n)))
    e_upper = mask_u * noise_u
    e = e_upper + e_upper.T
    return x + e


def dense_symmetric_gaussian_noise(x: jax.Array, key: jax.Array, sigma: float) -> jax.Array:
    """Y = X + sigma * Z with Z a GOE matrix (full-rank dense perturbation)."""
    n = x.shape[0]
    z = goe_matrix(n, key)
    return x + sigma * z


def laplace_wigner(n: int, key: jax.Array) -> jax.Array:
    """Symmetric matrix with Laplace off-diagonals (variance 1/n), Laplace diagonals.

    Same scaling as GOE variances but **not** Gaussian — used to stress-test SE/DE
    predictions derived under subgaussian / Gaussian universality.
    """
    k1, k2 = jax.random.split(key)
    off = jax.random.laplace(k1, (n, n), dtype=jnp.float64) / jnp.sqrt(2.0 * float(n))
    upper = jnp.triu(off, 1)
    sym = upper + upper.T
    diag = jax.random.laplace(k2, (n,), dtype=jnp.float64) / jnp.sqrt(float(n))
    return sym + jnp.diag(diag)
