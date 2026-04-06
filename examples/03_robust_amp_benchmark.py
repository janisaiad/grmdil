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
# ## Exhaustive benchmark: robust AMP (arXiv:2411.02764v1)
#
# We benchmark the full pipeline (spectral cleaning + clipped AMP) against
# standard AMP, sweeping over:
#
# 1. **Corruption fraction** $\varepsilon$: MSE vs $\varepsilon$.
# 2. **Clipping constant** $C_T$: sensitivity of the output to the paper's
#    hyperparameter (footnote: $C_T = 16$ "is a reasonable value").
# 3. **Matrix size** $n$: wall-clock time scaling.
# 4. **Variance trajectory**: standard vs robust on corrupted data.

# %%
import matplotlib
matplotlib.use("Agg")
import time

import grmdil.amp  # noqa: F401 — silence JAX GPU probe log before jax import

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

from grmdil.amp.principal_minor import (
    cutoff_eps,
    op_norm_symmetric,
    robust_amp,
    run_robust_amp_principal_minor,
    spectral_cleaning,
    spectral_threshold_k,
)
from grmdil.amp.standard import (
    standard_amp,
    variance_trajectory,
)
from grmdil.amp.synthetic import goe_matrix, principal_minor_corruption

IDENTITY = lambda x: x
IDENTITY_DERIV = lambda x: jnp.ones_like(x)

# %% [markdown]
# ### 1. MSE vs corruption fraction $\varepsilon$

# %%
n = 300
T = 8
block_strength = 10.0
epsilons = [0.005, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15]
n_seeds = 8

import numpy as np
mse_robust_all = np.zeros((n_seeds, len(epsilons)))
mse_naive_all = np.zeros((n_seeds, len(epsilons)))

for s in range(n_seeds):
    for j, eps_val in enumerate(epsilons):
        key_base = s * 1000 + 100
        x = goe_matrix(n, jax.random.PRNGKey(key_base))
        y, _ = principal_minor_corruption(x, jax.random.PRNGKey(key_base + 1), eps_val, block_strength)
        x0 = jnp.ones(n)
        std_hist = standard_amp(x, IDENTITY, IDENTITY_DERIV, x0, T)
        rob_hist, _, _ = run_robust_amp_principal_minor(
            y, IDENTITY, IDENTITY_DERIV, x0, T,
            eps=eps_val, c_t=16.0, key=jax.random.PRNGKey(key_base + 2), max_removals=n,
        )
        x_T = std_hist[-1]
        signal = float(jnp.sum(x_T**2))
        mse_robust_all[s, j] = float(jnp.sum((rob_hist[-1] - x_T)**2)) / max(signal, 1e-12)
        naive_hist = standard_amp(y, IDENTITY, IDENTITY_DERIV, x0, T)
        mse_naive_all[s, j] = float(jnp.sum((naive_hist[-1] - x_T)**2)) / max(signal, 1e-12)

mse_robust_mean = np.mean(mse_robust_all, axis=0)
mse_robust_std = np.std(mse_robust_all, axis=0)
mse_naive_mean = np.mean(mse_naive_all, axis=0)
mse_naive_std = np.std(mse_naive_all, axis=0)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(epsilons, mse_robust_mean, "o-", label="Robust AMP (clean + clip)")
ax.fill_between(epsilons, mse_robust_mean - mse_robust_std,
                mse_robust_mean + mse_robust_std, alpha=0.2)
ax.semilogy(epsilons, mse_naive_mean, "s--", label="Naive AMP on corrupted $Y$")
ax.fill_between(epsilons, mse_naive_mean - mse_naive_std,
                mse_naive_mean + mse_naive_std, alpha=0.2)
eps_ref = np.array(epsilons)
ax.semilogy(eps_ref, eps_ref * 50, "k:", alpha=0.5, label=r"$O(\varepsilon)$ reference")
ax.set_xlabel(r"Corruption fraction $\varepsilon$")
ax.set_ylabel(r"$\|y^{(T)} - x^{(T)}\|^2 / \|x^{(T)}\|^2$")
ax.set_title(f"Relative MSE vs $\\varepsilon$ ($n={n}$, $T={T}$, strength={block_strength}$, {n_seeds}$ seeds)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../report/figures/03_mse_vs_eps.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 2. Sensitivity to the clipping constant $C_T$

# %%
n = 300
eps_val = 0.02
c_t_values = [1, 2, 4, 8, 16, 32, 64, 128]

mse_by_ct = []
for ct in c_t_values:
    x = goe_matrix(n, jax.random.PRNGKey(200))
    y, _ = principal_minor_corruption(x, jax.random.PRNGKey(201), eps_val, 10.0)
    x0 = jnp.ones(n)
    std_hist = standard_amp(x, IDENTITY, IDENTITY_DERIV, x0, T)
    rob_hist, _, _ = run_robust_amp_principal_minor(
        y, IDENTITY, IDENTITY_DERIV, x0, T,
        eps=eps_val, c_t=float(ct), key=jax.random.PRNGKey(202), max_removals=n,
    )
    x_T = std_hist[-1]
    signal = float(jnp.sum(x_T**2))
    mse_by_ct.append(float(jnp.sum((rob_hist[-1] - x_T)**2)) / max(signal, 1e-12))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogx(c_t_values, mse_by_ct, "o-")
ax.axvline(16, color="k", ls="--", alpha=0.5, label="$C_T = 16$ (paper)")
ax.set_xlabel(r"Clipping constant $C_T$")
ax.set_ylabel(r"Relative MSE $\|y^{(T)} - x^{(T)}\|^2 / \|x^{(T)}\|^2$")
ax.set_title(f"$C_T$ sensitivity ($n={n}$, $\\varepsilon={eps_val}$)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../report/figures/03_ct_sensitivity.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 3. Wall-clock scaling with matrix size $n$

# %%
ns = [50, 100, 200, 300, 400]
times_clean, times_robust = [], []

for n_val in ns:
    x = goe_matrix(n_val, jax.random.PRNGKey(300))
    y, _ = principal_minor_corruption(x, jax.random.PRNGKey(301), 0.02, 10.0)
    x0 = jnp.ones(n_val)

    t0 = time.perf_counter()
    _ = standard_amp(x, IDENTITY, IDENTITY_DERIV, x0, T)
    times_clean.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    _ = run_robust_amp_principal_minor(
        y, IDENTITY, IDENTITY_DERIV, x0, T,
        eps=0.02, c_t=16.0, key=jax.random.PRNGKey(302), max_removals=n_val,
    )
    times_robust.append(time.perf_counter() - t0)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(ns, times_clean, "o-", label="Standard AMP")
ax.loglog(ns, times_robust, "s-", label="Robust AMP (clean + clip)")
ax.loglog(ns, [t * (n / ns[0])**2 for n, t in zip(ns, [times_clean[0]]* len(ns))],
          "k--", alpha=0.4, label="$O(n^2)$ reference")
ax.set_xlabel("Matrix size $n$")
ax.set_ylabel("Wall-clock time (s)")
ax.set_title(f"Runtime scaling ($T={T}$, $\\varepsilon=0.02$)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../report/figures/03_wallclock_scaling.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 4. Variance trajectory: standard vs robust on corrupted data

# %%
n = 300
x = goe_matrix(n, jax.random.PRNGKey(400))
y, _ = principal_minor_corruption(x, jax.random.PRNGKey(401), 0.05, 15.0)
x0 = jnp.ones(n)

std_hist = standard_amp(x, IDENTITY, IDENTITY_DERIV, x0, T)
rob_hist, _, _ = run_robust_amp_principal_minor(
    y, IDENTITY, IDENTITY_DERIV, x0, T,
    eps=0.05, c_t=16.0, key=jax.random.PRNGKey(402), max_removals=n,
)
naive_hist = standard_amp(y, IDENTITY, IDENTITY_DERIV, x0, T)

std_var = variance_trajectory(std_hist)
rob_var = variance_trajectory(rob_hist)
naive_var = variance_trajectory(naive_hist)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(range(T + 1), std_var, "o-", label="Standard AMP on clean $X$")
ax.semilogy(range(T + 1), rob_var, "s-", label="Robust AMP on corrupted $Y$")
ax.semilogy(range(T + 1), naive_var, "^--", label="Naive AMP on corrupted $Y$")
ax.axhline(1.0, color="k", ls=":", alpha=0.5, label="SE prediction ($\\tau^2=1$)")
ax.set_xlabel("Iteration $t$")
ax.set_ylabel(r"$\|x^{(t)}\|^2 / n$  (log scale)")
ax.set_title(f"Variance trajectory ($n={n}$, $\\varepsilon=0.05$, strength=15)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../report/figures/03_variance_trajectory.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 5. Sweep over corruption strength for fixed $\varepsilon$

# %%
n = 300
eps_val = 0.03
strengths = [0, 2, 5, 10, 15, 20, 30, 50]
mse_strength = []

for s in strengths:
    x = goe_matrix(n, jax.random.PRNGKey(500))
    if s == 0:
        y = x
    else:
        y, _ = principal_minor_corruption(x, jax.random.PRNGKey(501), eps_val, float(s))
    x0 = jnp.ones(n)
    std_hist = standard_amp(x, IDENTITY, IDENTITY_DERIV, x0, T)
    rob_hist, _, _ = run_robust_amp_principal_minor(
        y, IDENTITY, IDENTITY_DERIV, x0, T,
        eps=eps_val, c_t=16.0, key=jax.random.PRNGKey(502), max_removals=n,
    )
    x_T = std_hist[-1]
    signal = float(jnp.sum(x_T**2))
    mse_strength.append(float(jnp.sum((rob_hist[-1] - x_T)**2)) / max(signal, 1e-12))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(strengths, mse_strength, "o-")
ax.set_xlabel("Corruption block strength")
ax.set_ylabel(r"Relative MSE")
ax.set_title(f"MSE vs corruption strength ($n={n}$, $\\varepsilon={eps_val}$)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../report/figures/03_mse_vs_strength.pdf", bbox_inches="tight")
plt.show()

print("All benchmarks done.")
