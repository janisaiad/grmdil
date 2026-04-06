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
# ## AMP for Massive MIMO Channel Estimation
#
# We apply the non-symmetric AMP framework to a physically motivated
# wireless channel estimation problem. In massive MIMO, a base station
# with $M$ antennas serves $K$ single-antenna users. The channel matrix
# $H \in \mathbb{R}^{n \times n}$ (with $n = M = K$ for our square
# matrix framework) has:
#
# - **Variance profile** $S$: path loss varies across user-antenna pairs
#   (near users have stronger channels than far users)
# - **Correlation profile** $T$: spatial correlation between antennas
#   (closely spaced antennas see correlated channels)
# - **Sparsity**: in the angular domain, only a few scattering paths
#   contribute, making the channel sparse
#
# We compare three denoisers:
# 1. **Identity** (linear MMSE-like, no sparsity exploitation)
# 2. **Soft-thresholding** (Bayes-optimal for Bernoulli-Gaussian prior)
# 3. **Tanh** (generic nonlinear denoiser)
#
# and test robustness to pilot contamination (modeled as principal
# minor corruption).

# %%
import matplotlib
matplotlib.use("Agg")

import grmdil.amp  # noqa: F401 — silence JAX GPU probe log before jax import

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

from grmdil.amp.nonsymmetric import amp_nonsymmetric, variance_trajectory
from grmdil.amp.nonsymmetric_synthetic import compute_V
from grmdil.amp.principal_minor import spectral_cleaning, spectral_threshold_k
from grmdil.amp.standard import standard_amp

# %% [markdown]
# ---
# ### 1. Synthetic MIMO channel generation
#
# We generate a channel matrix $W = S^{\odot 1/2} \odot X$ where:
# - $S_{ij} = \alpha / (1 + (|i - j|/\ell)^2)$: Lorentzian path loss
#   profile (nearby antenna-user pairs have stronger channels)
# - $T_{ij} = \rho^{|i - j|}$: exponential spatial correlation
#   (Jakes model, common in antenna array theory)
# - $X$ is $T$-correlated with Bernoulli-Gaussian entries
#   (sparse angular scattering)

# %%
def exponential_correlation(n, rho):
    """Exponential spatial correlation T_ij = rho^|i-j| (Jakes model)."""
    idx = jnp.arange(n)
    return rho ** jnp.abs(idx[:, None] - idx[None, :])

def lorentzian_variance(n, alpha, ell):
    """Lorentzian path loss S_ij = alpha / (1 + (|i-j|/ell)^2)."""
    idx = jnp.arange(n)
    S = alpha / (1.0 + ((idx[:, None] - idx[None, :]) / ell) ** 2)
    return S

def sparse_t_correlated(n, T, sparsity, key):
    """Generate sparse T-correlated matrix (Bernoulli-Gaussian entries).

    Each entry X_ij is nonzero with probability `sparsity`, and the
    nonzero pairs (X_ij, X_ji) have correlation T_ij.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    mask = (jax.random.uniform(k1, (n, n)) < sparsity).astype(jnp.float64) # we generate sparsity mask
    Z1 = jax.random.normal(k2, (n, n))
    Z2 = jax.random.normal(k3, (n, n))
    X_upper = Z1
    rho_mat = jnp.clip(T, -0.999, 0.999)
    X_lower = rho_mat * Z1.T + jnp.sqrt(jnp.maximum(1.0 - rho_mat**2, 0.0)) * Z2 # we correlate (X_ij, X_ji)
    X = jnp.triu(X_upper, k=1) + jnp.tril(X_lower, k=-1) # we combine upper and lower triangles
    X = X.at[jnp.diag_indices(n)].set(jax.random.normal(k1, (n,))) # we fill diagonal independently
    X = X * mask # we apply sparsity mask
    scale = jnp.sqrt(sparsity) # we normalize so E[X_ij^2] ~ 1 when active
    return X / jnp.where(scale > 0, scale, 1.0)

# %%
n = 256
rho = 0.7 # we set spatial correlation (typical for half-wavelength spacing)
alpha = 1.0 / n
ell = n / 4.0 # we set correlation length
sparsity = 0.3 # we set 30% of paths active (angular sparsity)

key = jax.random.PRNGKey(42)
T = exponential_correlation(n, rho)
S = lorentzian_variance(n, alpha, ell)
V = compute_V(S, T)

k1, k2 = jax.random.split(key)
X = sparse_t_correlated(n, T, sparsity, k1)
W = jnp.sqrt(S) * X # we form the channel matrix W = S^{1/2} odot X

# %% [markdown]
# ### 2. Visualize the channel structure

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 3.5))

im0 = axes[0].imshow(S, aspect="auto", cmap="viridis")
axes[0].set_title("Variance profile $S$\n(Lorentzian path loss)")
plt.colorbar(im0, ax=axes[0], fraction=0.046)

im1 = axes[1].imshow(T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
axes[1].set_title("Correlation profile $T$\n(exponential, $\\rho=0.7$)")
plt.colorbar(im1, ax=axes[1], fraction=0.046)

im2 = axes[2].imshow(jnp.abs(W), aspect="auto", cmap="hot")
axes[2].set_title("Channel $|W|$\n(sparse, correlated)")
plt.colorbar(im2, ax=axes[2], fraction=0.046)

axes[3].hist(W.ravel()[W.ravel() != 0], bins=60, density=True, alpha=0.6)
axes[3].set_title("Nonzero channel entries")
axes[3].set_xlabel("$W_{ij}$")

plt.suptitle(f"Synthetic MIMO channel ($n={n}$, $\\rho={rho}$, sparsity={sparsity})",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("../report/figures/06_mimo_channel.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ---
# ### 3. AMP channel estimation with three denoisers
#
# We run AMP on the channel matrix $W$ with three denoisers:
#
# 1. **Identity** $h(x) = x$: linear, no sparsity exploitation
# 2. **Soft-thresholding** $h(x) = \text{sign}(x) \max(|x| - \lambda, 0)$:
#    Bayes-optimal for Bernoulli-Gaussian prior with threshold $\lambda$
# 3. **Tanh** $h(x) = \tanh(x)$: generic nonlinear shrinkage

# %%
T_steps = 15
x0 = jnp.ones(n)
eta = jnp.zeros(n)

h_identity = lambda x, eta, t: x
dh_identity = lambda x, eta, t: jnp.ones_like(x)

lam = 0.5 # we set soft-threshold level (related to noise/sparsity ratio)
h_soft = lambda x, eta, t: jnp.sign(x) * jnp.maximum(jnp.abs(x) - lam, 0.0)
dh_soft = lambda x, eta, t: (jnp.abs(x) > lam).astype(x.dtype)

h_tanh = lambda x, eta, t: jnp.tanh(x)
dh_tanh = lambda x, eta, t: 1.0 - jnp.tanh(x) ** 2

hist_id = amp_nonsymmetric(W, V, h_identity, dh_identity, x0, eta, T_steps)
hist_soft = amp_nonsymmetric(W, V, h_soft, dh_soft, x0, eta, T_steps)
hist_tanh = amp_nonsymmetric(W, V, h_tanh, dh_tanh, x0, eta, T_steps)

var_id = variance_trajectory(hist_id)
var_soft = variance_trajectory(hist_soft)
var_tanh = variance_trajectory(hist_tanh)

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].plot(range(T_steps + 1), var_id, "o-", label="Identity", ms=4)
axes[0].plot(range(T_steps + 1), var_soft, "s-", label=f"Soft-threshold ($\\lambda={lam}$)", ms=4)
axes[0].plot(range(T_steps + 1), var_tanh, "^-", label="Tanh", ms=4)
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel(r"$\|x^{(t)}\|^2/n$")
axes[0].set_title("Variance trajectory")
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3)

for t_plot in [1, 5, 10]:
    axes[1].hist(np.array(hist_soft[t_plot]), bins=50, density=True,
                 alpha=0.3, label=f"$t={t_plot}$")
axes[1].set_xlabel("$x_i^{(t)}$")
axes[1].set_ylabel("Density")
axes[1].set_title("Soft-threshold iterates")
axes[1].legend(fontsize=8)

ons_id = V @ dh_identity(hist_id[5], eta, 5)
ons_soft = V @ dh_soft(hist_soft[5], eta, 5)
ons_tanh = V @ dh_tanh(hist_tanh[5], eta, 5)

axes[2].plot(np.array(ons_id), alpha=0.6, label="Identity", lw=0.8)
axes[2].plot(np.array(ons_soft), alpha=0.6, label="Soft-threshold", lw=0.8)
axes[2].plot(np.array(ons_tanh), alpha=0.6, label="Tanh", lw=0.8)
axes[2].set_xlabel("Index $i$")
axes[2].set_ylabel(r"$\mathrm{ons}_i^{(5)}$")
axes[2].set_title("Per-index Onsager at $t=5$")
axes[2].legend(fontsize=7)
axes[2].grid(True, alpha=0.3)

plt.suptitle(f"AMP channel estimation ($n={n}$, $\\rho={rho}$, sparsity={sparsity})",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("../report/figures/06_mimo_amp_denoisers.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ---
# ### 4. Pilot contamination as principal minor corruption
#
# In massive MIMO, rogue users or pilot reuse across cells creates
# "pilot contamination": a subset of channel coefficients are corrupted
# by interference from other cells. This is exactly a principal minor
# corruption: the interference affects a block of rows/columns
# corresponding to the contaminated users.

# %%
from grmdil.amp.synthetic import principal_minor_corruption
from grmdil.amp.principal_minor import robust_amp, run_robust_amp_principal_minor

eps_contamination = 0.05
contamination_strength = 10.0

W_sym = (W + W.T) / 2.0 # we symmetrize for the robust AMP pipeline (which requires symmetric input)
Y_contaminated, corrupted_idx = principal_minor_corruption(
    W_sym, jax.random.PRNGKey(55), eps_contamination, contamination_strength
)

IDENTITY_SC = lambda x: x
IDENTITY_DERIV_SC = lambda x: jnp.ones_like(x)

hist_clean = standard_amp(W_sym, IDENTITY_SC, IDENTITY_DERIV_SC, x0, T_steps)
hist_naive = standard_amp(Y_contaminated, IDENTITY_SC, IDENTITY_DERIV_SC, x0, T_steps)
hist_robust, _, _ = run_robust_amp_principal_minor(
    Y_contaminated, IDENTITY_SC, IDENTITY_DERIV_SC, x0, T_steps,
    eps=eps_contamination, c_t=16.0, key=jax.random.PRNGKey(56), max_removals=n,
)

var_clean = variance_trajectory(hist_clean)
var_naive = variance_trajectory(hist_naive)
var_robust = variance_trajectory(hist_robust)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].semilogy(range(T_steps + 1), var_clean, "o-", label="AMP on clean $W$", ms=4)
axes[0].semilogy(range(T_steps + 1), var_naive, "s--", label="Naive AMP on contaminated $Y$", ms=4)
axes[0].semilogy(range(T_steps + 1), var_robust, "^-", label="Robust AMP on contaminated $Y$", ms=4)
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel(r"$\|x^{(t)}\|^2/n$ (log scale)")
axes[0].set_title("Pilot contamination robustness")
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3)

evals_clean = jnp.linalg.eigvalsh(W_sym)
evals_contam = jnp.linalg.eigvalsh(Y_contaminated)

axes[1].hist(np.array(evals_clean), bins=60, density=True, alpha=0.4, label="Clean $W$")
axes[1].hist(np.array(evals_contam), bins=60, density=True, alpha=0.4, label="Contaminated $Y$")
axes[1].set_xlabel("Eigenvalue")
axes[1].set_ylabel("Density")
axes[1].set_title("Eigenvalue spectra: pilot contamination")
axes[1].legend(fontsize=8)

plt.suptitle(f"Pilot contamination ($n={n}$, $\\varepsilon={eps_contamination}$, "
             f"strength={contamination_strength})", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("../report/figures/06_mimo_robust.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ---
# ### 5. Finite-antenna regime: how many antennas do we need?
#
# The SE/DE guarantees hold as $n \to \infty$. In real massive MIMO,
# $n \in \{64, 128, 256\}$. We test how well AMP works at these sizes.

# %%
ns_mimo = [32, 64, 128, 256]
var_at_T = {d: [] for d in ["identity", "soft", "tanh"]}

for n_val in ns_mimo:
    T_corr = exponential_correlation(n_val, rho)
    S_val = lorentzian_variance(n_val, alpha * (n / n_val), ell * (n_val / n))
    V_val = compute_V(S_val, T_corr)
    X_val = sparse_t_correlated(n_val, T_corr, sparsity, jax.random.PRNGKey(n_val))
    W_val = jnp.sqrt(S_val) * X_val
    x0_val = jnp.ones(n_val)
    eta_val = jnp.zeros(n_val)

    hist = amp_nonsymmetric(W_val, V_val, h_identity, dh_identity, x0_val, eta_val, 10)
    var_at_T["identity"].append(variance_trajectory(hist)[-1])

    hist = amp_nonsymmetric(W_val, V_val, h_soft, dh_soft, x0_val, eta_val, 10)
    var_at_T["soft"].append(variance_trajectory(hist)[-1])

    hist = amp_nonsymmetric(W_val, V_val, h_tanh, dh_tanh, x0_val, eta_val, 10)
    var_at_T["tanh"].append(variance_trajectory(hist)[-1])

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(ns_mimo, var_at_T["identity"], "o-", label="Identity")
ax.plot(ns_mimo, var_at_T["soft"], "s-", label=f"Soft-threshold ($\\lambda={lam}$)")
ax.plot(ns_mimo, var_at_T["tanh"], "^-", label="Tanh")
ax.set_xlabel("Number of antennas $n$")
ax.set_ylabel(r"$\|x^{(10)}\|^2/n$")
ax.set_title("Final variance vs antenna count ($T=10$ iterations)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("../report/figures/06_mimo_scaling.pdf", bbox_inches="tight")
plt.show()

for d_name in ["identity", "soft", "tanh"]:
    vals = var_at_T[d_name]
    print(f"  {d_name:>12s}: " + "  ".join(f"n={n_val}: {v:.3f}" for n_val, v in zip(ns_mimo, vals)))

# %% [markdown]
# ---
# ### 6. Critical assessment: model assumptions vs real DeepMIMO data
#
# Our synthetic MIMO channel satisfies the paper's assumptions by
# construction: $T$-correlated entries, known variance profile $S$,
# and independence across antenna pairs. Real DeepMIMO data introduces
# several violations:
#
# | Assumption | Our synthetic model | Real DeepMIMO |
# |---|---|---|
# | Entry distribution | Gaussian | Determined by ray-tracing geometry |
# | Independence | $(X_{ij}, X_{ji})$ independent across $(i,j)$ | Geometric correlations across paths |
# | Variance profile $S$ | Known analytically | Must be estimated from data |
# | Correlation profile $T$ | Known analytically | Must be estimated; may not have $T$-correlated structure |
# | Matrix size $n$ | Can be arbitrarily large | Limited by hardware ($n \le 256$ typically) |
# | Replica symmetry | Holds for i.i.d. entries | May break under strong spatial correlation |
# | Bayes-optimal denoiser | Known (soft-threshold for BG prior) | True prior unknown |
#
# The fundamental tension: **Bayesian optimality requires knowing the
# true prior**, which is unavailable for real channels. Using a
# mismatched prior (e.g., Bernoulli-Gaussian when the true channel is
# determined by deterministic ray-tracing geometry) forfeits the MMSE
# guarantee. The AMP framework still provides a principled iterative
# algorithm, but the claim of optimality becomes an approximation.

# %%
print("All MIMO benchmarks completed.")
