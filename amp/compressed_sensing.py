"""AMP for linear measurements y = A x + w (compressed sensing / sparse regression).

Convention (Donoho–Maleki–Montanari style, A with i.i.d. N(0, 1/m) entries):
    r^t = x^t + A^T z^t
    x^{t+1} = eta_t(r^t)
    z^{t+1} = y - A x^{t+1} + (1/m) (sum_i eta'_t(r^t_i)) z^t

Initialization: x^0 = 0, z^0 = y (so the first effective residual is y - A x^0 = y).

This is not Wigner AMP (standard_amp); it is the classical CS-AMP used for sparse recovery.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp


def amp_cs(
    a: jax.Array,
    y: jax.Array,
    eta: Callable[[jax.Array], jax.Array],
    eta_prime: Callable[[jax.Array], jax.Array],
    t_steps: int,
    x0: jax.Array | None = None,
    z0: jax.Array | None = None,
) -> list[jax.Array]:
    """Run AMP for y = A x + noise with separable scalar denoiser eta.

    Args:
        a: shape (m, n) measurement matrix (caller should use N(0, 1/m) scaling).
        y: shape (m,) observations.
        eta, eta_prime: applied coordinate-wise to r^t.
        t_steps: number of AMP iterations (returns x^{(1)}, ..., x^{(T)} if x0 is zero).
        x0: initial signal estimate, default 0.
        z0: initial residual multiplier, default y (matches x0=0).

    Returns:
        History [x^0, x^1, ..., x^T] each of shape (n,).
    """
    m, _n = a.shape
    n = a.shape[1]
    x = jnp.zeros((n,), dtype=y.dtype) if x0 is None else x0
    z = y if z0 is None else z0
    history: list[jax.Array] = [x]
    for _ in range(t_steps):
        r = x + a.T @ z
        x_new = eta(r)
        b = jnp.sum(eta_prime(r)) / float(m)
        z = y - a @ x_new + b * z
        x = x_new
        history.append(x)
    return history


def soft_threshold(x: jax.Array, lam: float) -> jax.Array:
    """Scalar soft-thresholding applied coordinate-wise."""
    return jnp.sign(x) * jnp.maximum(jnp.abs(x) - lam, 0.0)


def soft_threshold_prime(x: jax.Array, lam: float) -> jax.Array:
    """Derivative of soft-threshold (a.e.): 1 when |x| > lam else 0."""
    return (jnp.abs(x) > lam).astype(jnp.float64)


def ista_cs(
    a: jax.Array,
    y: jax.Array,
    eta: Callable[[jax.Array], jax.Array],
    t_steps: int,
    step: float,
    x0: jax.Array | None = None,
) -> list[jax.Array]:
    """ISTA baseline: x <- eta(x + step * A^T (y - A x))."""
    x = jnp.zeros((a.shape[1],)) if x0 is None else x0
    history: list[jax.Array] = [x]
    for _ in range(t_steps):
        x = eta(x + step * (a.T @ (y - a @ x)))
        history.append(x)
    return history
