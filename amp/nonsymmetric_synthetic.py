"""Synthetic data generators for non-symmetric AMP (Gueddari, Hachem, Najim).

Matrix model (Eq 1.3): W = S^{odot 1/2} odot X
  - X is T-correlated (Definition 1.1): centered, unit variance entries,
    Cov(X_ij, X_ji) = tau_ij, pairs independent.
  - S is the variance profile (non-negative entries).
  - V = (S odot S^T)^{odot 1/2} odot T (Eq 2.2).

Two examples from Section 2.6:
  - Block-correlated: S = 1/n, T block-constant with (rho1, rho2).
  - d-regular sparse: S = A/d with d-regular adjacency A, T = 1 (symmetric X).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def t_correlated_gaussian(n: int, T: jax.Array, key: jax.Array) -> jax.Array:
    """Generate a T-correlated Gaussian matrix X (Definition 1.1).

    For i < j: (X_ij, X_ji) ~ N_2(0, [[1, tau_ij], [tau_ij, 1]])
    X_ii ~ N(0, 1).  All pairs and diagonal entries are independent.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    Z1 = jax.random.normal(k1, (n, n), dtype=jnp.float64)
    Z2 = jax.random.normal(k2, (n, n), dtype=jnp.float64)
    diag_z = jax.random.normal(k3, (n,), dtype=jnp.float64)

    mask = jnp.triu(jnp.ones((n, n), dtype=jnp.float64), 1)
    tau = jnp.clip(T * mask, -1.0, 1.0) # we clip to avoid numerical issues

    X_upper = Z1 * mask # we set X_ij = Z1_ij for i < j
    X_lower_vals = tau * Z1 + jnp.sqrt(jnp.maximum(1.0 - tau ** 2, 0.0)) * Z2 # we set X_ji = tau_ij Z1_ij + sqrt(1-tau_ij^2) Z2_ij
    X_lower = (X_lower_vals * mask).T # we transpose to put at (j,i)

    return X_upper + X_lower + jnp.diag(diag_z)


def form_matrix(X: jax.Array, S: jax.Array) -> jax.Array:
    """W = S^{odot 1/2} odot X (Eq 1.3)."""
    return jnp.sqrt(S) * X


def compute_V(S: jax.Array, T: jax.Array) -> jax.Array:
    """V = (S odot S^T)^{odot 1/2} odot T (Eq 2.2).

    V_ij = sqrt(s_ij s_ji) tau_ij = E[W_ij W_ji].
    """
    return jnp.sqrt(S * S.T) * T


def block_correlated_model(
    n1: int,
    n2: int,
    rho1: float,
    rho2: float,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Block-correlated model (Section 2.6, first example).

    S = 1/n ones.  T has intra-block correlation rho1 and
    inter-block correlation rho2.

    Returns (W, S, T, V).
    """
    n = n1 + n2
    S = jnp.ones((n, n), dtype=jnp.float64) / n
    T = jnp.block([
        [rho1 * jnp.ones((n1, n1), dtype=jnp.float64),
         rho2 * jnp.ones((n1, n2), dtype=jnp.float64)],
        [rho2 * jnp.ones((n2, n1), dtype=jnp.float64),
         rho1 * jnp.ones((n2, n2), dtype=jnp.float64)],
    ])
    X = t_correlated_gaussian(n, T, key)
    W = form_matrix(X, S)
    V = compute_V(S, T)
    return W, S, T, V


def circulant_adjacency(n: int, d: int) -> jax.Array:
    """Adjacency matrix of a d-regular circulant graph (d must be even, d < n)."""
    I = jnp.eye(n, dtype=jnp.float64) # noqa: E741
    A = jnp.zeros((n, n), dtype=jnp.float64)
    half_d = d // 2
    for k in range(1, half_d + 1):
        A = A + jnp.roll(I, k, axis=1) + jnp.roll(I, -k, axis=1)
    return A


def d_regular_model(
    n: int,
    d: int,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """d-regular sparse model (Section 2.6, second example).

    Symmetric X (T = ones), S = A/d where A is a d-regular circulant graph.
    Returns (W, S, T, V, A).
    """
    A = circulant_adjacency(n, d)
    S = A / d
    T = jnp.ones((n, n), dtype=jnp.float64)
    X = t_correlated_gaussian(n, T, key)
    W = form_matrix(X, S)
    V = compute_V(S, T)
    return W, S, T, V, A
