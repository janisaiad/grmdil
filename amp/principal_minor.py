"""Spectral cleaning + clipped (robust) AMP from arXiv:2411.02764v1, Section 3.

Spectral cleaning (Algorithm 3.7): iteratively remove rows/columns whose top
eigenvector loads heavily until ||Y_hat||_op <= K = 5 E||X||_op.

Clipped AMP (Algorithm 3.4): standard AMP iteration but every iterate is
coordinate-wise clipped to [-cutoff(eps), cutoff(eps)] where
cutoff(eps) = sqrt(C_T log(1/eps)).

The Onsager coefficient B_{t,j} is a SCALAR (Definition in definitions.tex):
    b_{t,j} = (1/n) sum_i  d f_t / d x_i^{(j)}
For single-iterate denoisers, the only nonzero term is B_{t,t} = <f'(x^{(t)})>.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp


def expected_op_norm_goe() -> float:
    """Leading-order operator norm for GOE with entry variance 1/n."""
    return 2.0


def spectral_threshold_k(k_factor: float = 5.0) -> float:
    """Threshold K = k_factor * E||X||_op from the spectral cleaning lemma."""
    return k_factor * expected_op_norm_goe()


def op_norm_symmetric(y: jax.Array) -> jax.Array:
    """Operator norm of a symmetric matrix via full eigendecomposition.

    Used for diagnostics/tests. Spectral cleaning uses _top_eigenpair
    (power iteration) internally instead.
    """
    evals = jnp.linalg.eigh(y)[0]
    return jnp.max(jnp.abs(evals))


def cutoff_eps(eps: float, c_t: float) -> float:
    """cutoff(eps) = sqrt(C_T * log(1/eps)), Definition in principal.tex."""
    return float(jnp.sqrt(c_t * jnp.log(1.0 / eps)))


def clip_coordinate(y: jax.Array, eps: float, c_t: float) -> jax.Array:
    """Coordinate-wise eps-clip (Definition in principal.tex)."""
    c = cutoff_eps(eps, c_t)
    return jnp.clip(y, -c, c)


def _top_eigenpair(y: jax.Array, power_iters: int = 80) -> tuple[jax.Array, jax.Array]:
    """Largest-magnitude eigenvalue and its unit eigenvector.

    We run power iteration on y^2 to capture the top-magnitude eigenvalue
    regardless of sign, then recover the sign from the Rayleigh quotient.
    """
    n = y.shape[0]
    v = jnp.ones(n, dtype=y.dtype) / jnp.sqrt(float(n))
    y2 = y @ y
    for _ in range(power_iters):
        v = y2 @ v
        nrm = jnp.linalg.norm(v)
        v = jnp.where(nrm > 0, v / nrm, v)
    rq = v @ y @ v
    if rq < 0:
        evals_approx = -jnp.sqrt(v @ y2 @ v)
    else:
        evals_approx = jnp.sqrt(v @ y2 @ v)
    return evals_approx, v


def spectral_cleaning(
    y_init: jax.Array,
    k: float,
    key: jax.Array,
    max_removals: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Algorithm 3.7 — spectral cleaning of principal minor corruptions.

    Iteratively zero out the row/column of an index sampled from v_i^2 (top
    eigenvector) until ||Y_hat||_op <= K.

    Returns (cleaned matrix, array of removed indices).
    """
    n = y_init.shape[0]
    if max_removals is None:
        max_removals = n
    y = y_init.copy()
    removed_list: list[int] = []
    key_i = key
    for _ in range(max_removals):
        lam, v = _top_eigenpair(y)
        if abs(float(lam)) <= k:
            break
        probs = v * v
        probs = jnp.maximum(probs, 0.0)
        probs = probs / jnp.sum(probs)
        key_i, sub = jax.random.split(key_i)
        idx_i = int(jax.random.choice(sub, n, shape=(), p=probs))
        removed_list.append(idx_i)
        y = y.at[idx_i, :].set(0.0).at[:, idx_i].set(0.0)
    return y, jnp.asarray(removed_list, dtype=jnp.int32)


def robust_amp(
    w_hat: jax.Array,
    denoiser: Callable[[jax.Array], jax.Array],
    denoiser_deriv: Callable[[jax.Array], jax.Array],
    x0: jax.Array,
    t_steps: int,
    eps: float,
    c_t: float,
) -> list[jax.Array]:
    """Algorithm 3.4 — clipped AMP on a spectrally cleaned matrix.

    Same recurrence as standard AMP but every iterate is clipped:
        y^{(t+1)} = clip( W_hat f(y^{(t)}) - <f'(y^{(t)})> f(y^{(t-1)}) )
    """
    history: list[jax.Array] = [x0]
    for t in range(t_steps):
        f_curr = denoiser(history[t])
        if t == 0:
            raw = w_hat @ f_curr
        else:
            b_tt = jnp.mean(denoiser_deriv(history[t]))
            f_prev = denoiser(history[t - 1])
            raw = w_hat @ f_curr - b_tt * f_prev
        history.append(clip_coordinate(raw, eps, c_t))
    return history


def run_robust_amp_principal_minor(
    y_corrupted: jax.Array,
    denoiser: Callable[[jax.Array], jax.Array],
    denoiser_deriv: Callable[[jax.Array], jax.Array],
    x0: jax.Array,
    t_steps: int,
    eps: float,
    c_t: float,
    key: jax.Array,
    k_factor: float = 5.0,
    max_removals: int | None = None,
) -> tuple[list[jax.Array], jax.Array, jax.Array]:
    """Full pipeline: spectral cleaning then clipped AMP.

    Returns (history, cleaned_matrix, removed_indices).
    """
    k = spectral_threshold_k(k_factor)
    w_hat, removed = spectral_cleaning(y_corrupted, k, key, max_removals)
    history = robust_amp(w_hat, denoiser, denoiser_deriv, x0, t_steps, eps, c_t)
    return history, w_hat, removed
