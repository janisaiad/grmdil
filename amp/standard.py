"""Standard symmetric AMP (Bayati-Montanari convention) for Wigner/GOE matrices.

Convention (intro.tex Definition, 0-based steps):
    x^{(0)} = x0
    x^{(1)} = W f(x^{(0)})
    x^{(t+1)} = W f(x^{(t)}) - <f'(x^{(t)})> f(x^{(t-1)})   for t >= 1

where f is a scalar denoiser applied coordinate-wise, and <f'> = (1/n) sum_i f'(x_i).
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp


def standard_amp(
    w: jax.Array,
    denoiser: Callable[[jax.Array], jax.Array],
    denoiser_deriv: Callable[[jax.Array], jax.Array],
    x0: jax.Array,
    t_steps: int,
) -> list[jax.Array]:
    """Run T steps of standard symmetric AMP on a Wigner matrix.

    Returns the full history [x^{(0)}, x^{(1)}, ..., x^{(T)}].
    """
    history: list[jax.Array] = [x0]
    for t in range(t_steps):
        f_curr = denoiser(history[t])
        if t == 0:
            x_new = w @ f_curr
        else:
            c_t = jnp.mean(denoiser_deriv(history[t]))
            f_prev = denoiser(history[t - 1])
            x_new = w @ f_curr - c_t * f_prev
        history.append(x_new)
    return history


def power_iteration(
    w: jax.Array,
    denoiser: Callable[[jax.Array], jax.Array],
    x0: jax.Array,
    t_steps: int,
) -> list[jax.Array]:
    """Plain power iteration (no Onsager correction) — expected to diverge."""
    history: list[jax.Array] = [x0]
    for _ in range(t_steps):
        f_curr = denoiser(history[-1])
        history.append(w @ f_curr)
    return history


def state_evolution_identity(tau0_sq: float, t_steps: int) -> list[float]:
    """SE recursion for identity denoiser on GOE: tau_{t+1}^2 = tau_t^2 (constant)."""
    return [tau0_sq] * (t_steps + 1)


def variance_trajectory(history: list[jax.Array]) -> list[float]:
    """Compute ||x^{(t)}||^2 / n for each iterate."""
    return [float(jnp.sum(x ** 2) / x.shape[0]) for x in history]
