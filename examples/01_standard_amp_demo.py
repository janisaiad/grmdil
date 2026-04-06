# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# ## Standard AMP on GOE: variance stability and state evolution
#
# We run the Bayati-Montanari AMP iteration with identity denoiser on a
# GOE matrix and verify the key theoretical prediction: the per-coordinate
# variance $\|x^{(t)}\|^2/n$ stays constant at $\tau_0^2 = 1$, matching the
# state evolution (SE) recursion.
#
# As a control, we run plain power iteration (no Onsager correction) and
# show that its variance diverges exponentially.

# %%
import matplotlib
matplotlib.use("Agg")

import grmdil.amp  # noqa: F401 — silence JAX “GPU present / no CUDA jaxlib” log before jax import

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

from grmdil.amp.standard import (
    power_iteration,
    standard_amp,
    state_evolution_identity,
    variance_trajectory,
)
from grmdil.amp.synthetic import goe_matrix

# %% [markdown]
# ### Generate a GOE matrix and run AMP

# %%
n = 1000
T = 15
w = goe_matrix(n, jax.random.PRNGKey(0))
x0 = jnp.ones(n)

amp_hist = standard_amp(w, lambda x: x, lambda x: jnp.ones_like(x), x0, T)
pow_hist = power_iteration(w, lambda x: x, x0, T)

amp_var = variance_trajectory(amp_hist)
pow_var = variance_trajectory(pow_hist)
se = state_evolution_identity(1.0, T)

# %% [markdown]
# ### Plot: variance trajectory vs state evolution

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(range(T + 1), amp_var, "o-", label="AMP (with Onsager)")
axes[0].plot(range(T + 1), se, "k--", label="State evolution")
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel(r"$\|x^{(t)}\|^2 / n$")
axes[0].set_title(f"Standard AMP on GOE($n={n}$)")
axes[0].legend()
axes[0].set_ylim(0, 2.5)

axes[1].semilogy(range(T + 1), pow_var, "s-", color="tab:red", label="Power iteration (no Onsager)")
axes[1].semilogy(range(T + 1), amp_var, "o-", color="tab:blue", label="AMP (with Onsager)")
axes[1].set_xlabel("Iteration $t$")
axes[1].set_ylabel(r"$\|x^{(t)}\|^2 / n$  (log scale)")
axes[1].set_title("Onsager correction prevents divergence")
axes[1].legend()

plt.tight_layout()
plt.savefig("../report/figures/01_amp_vs_power_iter.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Empirical distribution of iterates vs Gaussian
#
# AMP theory predicts that the empirical distribution of coordinates of
# $x^{(t)}$ converges to $\mathcal{N}(0, \tau_t^2)$.

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
for i, t in enumerate([1, 5, 10]):
    ax = axes[i]
    data = amp_hist[t]
    sigma = float(jnp.std(data))
    ax.hist(data, bins=50, density=True, alpha=0.6, label=f"$x^{{({t})}}$")
    z = jnp.linspace(-4 * sigma, 4 * sigma, 200)
    ax.plot(z, jnp.exp(-z**2 / (2 * sigma**2)) / (sigma * jnp.sqrt(2 * jnp.pi)),
            "k-", lw=1.5, label=rf"$\mathcal{{N}}(0, {sigma**2:.2f})$")
    ax.set_title(f"$t = {t}$")
    ax.legend(fontsize=8)
    ax.set_xlim(-4 * sigma, 4 * sigma)
plt.suptitle(f"Empirical distribution of AMP iterates ($n = {n}$)", y=1.02)
plt.tight_layout()
plt.savefig("../report/figures/01_amp_gaussian.pdf", bbox_inches="tight")
plt.show()

print("Done.")
