"""Non-symmetric AMP algorithms and Density Evolution.

Implements the three AMP variants from Gueddari, Hachem, Najim (v7.tex)
for the matrix model W = S^{odot 1/2} odot X with T-correlated X:

  AMP   (Eq 2.14):  Onsager uses  V partial_h(x^t)
  AMP-W (Eq 2.12):  Onsager uses  (W odot W^T) partial_h(x^t)
  AMP-Z (Def 2.5):  Onsager uses  V E[partial_h(Z^t)]  (from DE)

where V = (S odot S^T)^{odot 1/2} odot T.

Recursion (all variants, t >= 1):
  x^{t+1} = W h(x^t, eta, t) - ons_vec odot h(x^{t-1}, eta, t-1)
with  ons_vec_i = sum_j  M_ij  dh_j^t   (M = V, W odot W^T, or V with E[dh]).

Density Evolution (Definition 1.4):
  Produces per-index covariance matrices R_i^t governing the
  asymptotic distribution of the AMP iterates.  In the homogeneous
  case (S proportional to ones, constant initial conditions) all R_i^t
  coincide and the DE reduces to a scalar recursion independent of T.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp


ActivationFn = Callable[[jax.Array, jax.Array, int], jax.Array]


# ---------------------------------------------------------------------------
#  AMP (Eq 2.14) — practical variant, self-contained
# ---------------------------------------------------------------------------

def amp_nonsymmetric(
    W: jax.Array,
    V: jax.Array,
    h_func: ActivationFn,
    dh_func: ActivationFn,
    x0: jax.Array,
    eta: jax.Array,
    t_steps: int,
) -> list[jax.Array]:
    """AMP for non-symmetric matrices (Eq 2.14).

    x^1     = W h(x^0, eta, 0)
    x^{t+1} = W h(x^t, eta, t)  -  [V dh(x^t, eta, t)] odot h(x^{t-1}, eta, t-1)

    where [V dh]_i = sum_j V_ij dh(x_j^t) is the per-index Onsager coefficient.
    In the symmetric case (S = 1/n, T = 1), this reduces to standard AMP.

    Returns [x^0, x^1, ..., x^{t_steps}].
    """
    history: list[jax.Array] = [x0]
    for t in range(t_steps):
        h_curr = h_func(history[t], eta, t)
        if t == 0:
            x_new = W @ h_curr
        else:
            dh_curr = dh_func(history[t], eta, t)
            ons = (V @ dh_curr) * h_func(history[t - 1], eta, t - 1)
            x_new = W @ h_curr - ons
        history.append(x_new)
    return history


# ---------------------------------------------------------------------------
#  AMP-W (Eq 2.12) — uses W odot W^T in the Onsager
# ---------------------------------------------------------------------------

def amp_w_nonsymmetric(
    W: jax.Array,
    h_func: ActivationFn,
    dh_func: ActivationFn,
    x0: jax.Array,
    eta: jax.Array,
    t_steps: int,
) -> list[jax.Array]:
    """AMP-W for non-symmetric matrices (Eq 2.12).

    Same recursion as amp_nonsymmetric but the Onsager coefficient matrix
    is  W odot W^T  (Hadamard product) instead of V.

    Returns [x^0, x^1, ..., x^{t_steps}].
    """
    WWT = W * W.T # we compute the Hadamard product W odot W^T once
    history: list[jax.Array] = [x0]
    for t in range(t_steps):
        h_curr = h_func(history[t], eta, t)
        if t == 0:
            x_new = W @ h_curr
        else:
            dh_curr = dh_func(history[t], eta, t)
            ons = (WWT @ dh_curr) * h_func(history[t - 1], eta, t - 1)
            x_new = W @ h_curr - ons
        history.append(x_new)
    return history


# ---------------------------------------------------------------------------
#  AMP-Z (Definition 2.5) — canonical form using DE expectations
# ---------------------------------------------------------------------------

def amp_z_nonsymmetric(
    W: jax.Array,
    V: jax.Array,
    h_func: ActivationFn,
    x0: jax.Array,
    eta: jax.Array,
    t_steps: int,
    E_dh_per_step: list,
) -> list[jax.Array]:
    """AMP-Z for non-symmetric matrices (Definition 2.5).

    Same recursion as amp_nonsymmetric but the derivative dh(x^t)
    is replaced by its DE expectation  E[dh(Z^t, eta, t)].

    E_dh_per_step:  list of length >= t_steps-1.
        E_dh_per_step[s] = E[partial_h(Z^{s+1}, eta, s+1)]  for s = 0, 1, ...
        Each element may be a scalar (broadcast to n) or an (n,) array.
    """
    n = x0.shape[0]
    history: list[jax.Array] = [x0]
    for t in range(t_steps):
        h_curr = h_func(history[t], eta, t)
        if t == 0:
            x_new = W @ h_curr
        else:
            e_dh = jnp.broadcast_to(
                jnp.asarray(E_dh_per_step[t - 1], dtype=x0.dtype), (n,),
            )
            ons = (V @ e_dh) * h_func(history[t - 1], eta, t - 1)
            x_new = W @ h_curr - ons
        history.append(x_new)
    return history


# ---------------------------------------------------------------------------
#  Density Evolution — homogeneous case (S proportional to ones)
# ---------------------------------------------------------------------------

def density_evolution_homogeneous(
    h_func: Callable[[jax.Array, int], jax.Array],
    dh_func: Callable[[jax.Array, int], jax.Array],
    x0_val: float,
    t_max: int,
    n_mc: int = 50_000,
    key: jax.Array | None = None,
) -> tuple[list[jax.Array], list[float], list[float]]:
    """Density Evolution for the homogeneous case (S proportional to ones).

    When S = c * ones and x0, eta are constant across indices, all per-index
    covariance matrices R_i^t coincide.  The DE reduces to a single sequence
    of covariance matrices R^t, independent of the correlation profile T.

    h_func(x_array, t)  -> array:  activation at step t (vectorized over x)
    dh_func(x_array, t) -> array:  derivative at step t (vectorized)
    x0_val:  scalar initial condition

    Returns
    -------
    R_list     : [R^1, ..., R^{t_max}]  where R^s has shape (s, s)
    variances  : [Var(Z^1), ..., Var(Z^{t_max})]
    E_dh       : [E[dh(Z^1, 1)], ..., E[dh(Z^{t_max}, t_max)]]
    """
    if key is None:
        key = jax.random.PRNGKey(42)

    h0 = float(h_func(jnp.array([x0_val]), 0)[0])

    R = jnp.array([[h0 ** 2]], dtype=jnp.float64) # we init R^1 = [[h(x0,0)^2]]
    R_list: list[jax.Array] = [R]
    variances: list[float] = [float(R[0, 0])]
    E_dh_list: list[float] = []

    key, subkey = jax.random.split(key)
    z_samples = jnp.sqrt(jnp.maximum(R[0, 0], 0.0)) * jax.random.normal(
        subkey, (n_mc,), dtype=jnp.float64,
    ) # we sample Z^1 ~ N(0, R^1)
    E_dh_list.append(float(jnp.mean(dh_func(z_samples, 1))))

    for step in range(1, t_max):
        key, subkey = jax.random.split(key)
        dim = R.shape[0] # we have R^{step} of shape (step, step)

        L = jnp.linalg.cholesky(R + 1e-12 * jnp.eye(dim, dtype=jnp.float64))
        xi = jax.random.normal(subkey, (n_mc, dim), dtype=jnp.float64)
        Z = xi @ L.T # we sample (Z^1,...,Z^step) ~ N(0, R^step)

        h_vecs = jnp.zeros((n_mc, dim + 1), dtype=jnp.float64)
        h_vecs = h_vecs.at[:, 0].set(h0) # we set deterministic h(x0, 0)
        for s in range(dim):
            h_vecs = h_vecs.at[:, s + 1].set(h_func(Z[:, s], s + 1))

        R_new = jnp.einsum("mi,mj->ij", h_vecs, h_vecs) / n_mc # we compute R^{step+1}
        R = R_new
        R_list.append(R)
        variances.append(float(R[-1, -1]))

        key, subkey2 = jax.random.split(key) # we compute E[dh(Z^{step+1}, step+1)]
        z_new = jnp.sqrt(jnp.maximum(R[-1, -1], 0.0)) * jax.random.normal(
            subkey2, (n_mc,), dtype=jnp.float64,
        )
        E_dh_list.append(float(jnp.mean(dh_func(z_new, step + 1))))

    return R_list, variances, E_dh_list


# ---------------------------------------------------------------------------
#  Diagnostics
# ---------------------------------------------------------------------------

def variance_trajectory(history: list[jax.Array]) -> list[float]:
    """Compute ||x^t||^2 / n for each iterate in the AMP history."""
    return [float(jnp.sum(x ** 2) / x.shape[0]) for x in history]
