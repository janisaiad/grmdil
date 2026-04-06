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
# ## Non-symmetric AMP: exhaustive benchmarks and interpretation
#
# This notebook implements and benchmarks the three AMP variants for general
# non-symmetric random matrices from **Gueddari, Hachem, Najim** (v7.tex):
#
# | Variant | Onsager term | Reference |
# |---------|-------------|-----------|
# | **AMP** (practical) | $V \,\partial h(x^t)$ | Eq 2.14 |
# | **AMP-W** (data-driven) | $(W \odot W^\top)\,\partial h(x^t)$ | Eq 2.12 |
# | **AMP-Z** (canonical) | $V\,\mathbb{E}[\partial h(Z^t)]$ from DE | Def 2.5 |
#
# where $W = S^{\odot 1/2} \odot X$ with $T$-correlated $X$ and
# $V = (S \odot S^\top)^{\odot 1/2} \odot T$.
#
# **Outline:**
# 1. Symmetric reduction: AMP on GOE matches standard Bayati-Montanari AMP
# 2. T-correlated generation: verifying the correlation structure
# 3. Elliptic matrices: Onsager scales with $\rho$
# 4. Block-correlated model: per-block Onsager and variance stability
# 5. $d$-regular sparse model: AMP on sparse variance profiles
# 6. Density Evolution vs empirical: theory-practice overlay
# 7. AMP vs AMP-W vs AMP-Z: universality of the three variants
# 8. Scaling with $n$: finite-size effects and convergence rates
# 9. Denoiser comparison: identity vs tanh activation
# 10. Runtime benchmarks: wall-clock scaling

# %%
import matplotlib
matplotlib.use("Agg")
import time

import grmdil.amp  # noqa: F401 — silence JAX GPU probe log before jax import

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

from grmdil.amp.nonsymmetric import (
    amp_nonsymmetric,
    amp_w_nonsymmetric,
    amp_z_nonsymmetric,
    density_evolution_homogeneous,
    variance_trajectory,
)
from grmdil.amp.nonsymmetric_synthetic import (
    block_correlated_model,
    circulant_adjacency,
    compute_V,
    d_regular_model,
    form_matrix,
    t_correlated_gaussian,
)
from grmdil.amp.standard import standard_amp

H_ID = lambda x, eta, t: x
DH_ID = lambda x, eta, t: jnp.ones_like(x)
H_TANH = lambda x, eta, t: jnp.tanh(x)
DH_TANH = lambda x, eta, t: 1.0 - jnp.tanh(x) ** 2

FIGDIR = "../report/figures/"

# %% [markdown]
# ---
# ### 1. Symmetric reduction: non-symmetric AMP recovers standard AMP
#
# When $S = \mathbf{1}/n$ and $T = \mathbf{1}$ (symmetric GOE-type matrix),
# the per-index Onsager coefficient becomes
# $(V \partial h)_i = \frac{1}{n}\sum_j \partial h(x_j^t) = \langle \partial h \rangle$,
# which is the standard scalar Onsager. The trajectories must coincide.

# %%
n = 500
t_steps = 12
key = jax.random.PRNGKey(0)
T_ones = jnp.ones((n, n), dtype=jnp.float64)
S_unif = jnp.ones((n, n), dtype=jnp.float64) / n
X = t_correlated_gaussian(n, T_ones, key)
W = form_matrix(X, S_unif)
V = compute_V(S_unif, T_ones)
x0 = jnp.ones(n, dtype=jnp.float64)
eta = jnp.zeros(n, dtype=jnp.float64)

# we run both algorithms on the same matrix
std_hist = standard_amp(W, lambda x: x, lambda x: jnp.ones_like(x), x0, t_steps)
ns_hist = amp_nonsymmetric(W, V, H_ID, DH_ID, x0, eta, t_steps)

std_var = variance_trajectory(std_hist)
ns_var = variance_trajectory(ns_hist)
max_diffs = [float(jnp.max(jnp.abs(std_hist[t] - ns_hist[t]))) for t in range(t_steps + 1)]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(range(t_steps + 1), std_var, "o-", ms=6, label="Standard AMP (Bayati-Montanari)")
axes[0].plot(range(t_steps + 1), ns_var, "x--", ms=8, label="Non-symmetric AMP ($T=\\mathbf{1}$, $S=\\mathbf{1}/n$)")
axes[0].axhline(1.0, color="k", ls=":", alpha=0.4, label="SE prediction ($\\tau^2=1$)")
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel("$\\|x^{(t)}\\|^2 / n$")
axes[0].set_title(f"Symmetric reduction ($n={n}$)")
axes[0].legend(fontsize=8)
axes[0].set_ylim(0, 2.5)

axes[1].semilogy(range(t_steps + 1), max_diffs, "s-", color="tab:red")
axes[1].set_xlabel("Iteration $t$")
axes[1].set_ylabel("$\\|x_{\\mathrm{std}}^{(t)} - x_{\\mathrm{ns}}^{(t)}\\|_\\infty$")
axes[1].set_title("Pointwise agreement (should be $\\approx 0$)")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGDIR + "04_symmetric_reduction.pdf", bbox_inches="tight")
plt.show()

print(f"Maximum pointwise difference across all steps: {max(max_diffs):.2e}")

# %% [markdown]
# **Interpretation:** The two algorithms produce identical trajectories up to
# machine precision ($\sim 10^{-15}$). This confirms that the non-symmetric
# AMP correctly generalizes the Bayati-Montanari iteration: when the
# correlation structure is trivial ($T = \mathbf{1}$), the per-index Onsager
# collapses to the scalar average.

# %% [markdown]
# ---
# ### 2. T-correlated matrix generation: verifying the covariance structure
#
# For a $T$-correlated matrix $X$ (Definition 1.1), we verify:
# - $\text{Var}(X_{ij}) = 1$ for all $i, j$
# - $\text{Cov}(X_{ij}, X_{ji}) = \tau_{ij}$ for $i \neq j$
# - $X$ is symmetric when $T = \mathbf{1}$

# %%
n_small = 30
rho_test = 0.6
T_test = rho_test * jnp.ones((n_small, n_small), dtype=jnp.float64)
n_samples = 3000

var_acc = jnp.zeros((n_small, n_small), dtype=jnp.float64)
cov_acc = jnp.zeros((n_small, n_small), dtype=jnp.float64)
for k in range(n_samples):
    Xk = t_correlated_gaussian(n_small, T_test, jax.random.PRNGKey(1000 + k))
    var_acc = var_acc + Xk ** 2
    cov_acc = cov_acc + Xk * Xk.T

emp_var = var_acc / n_samples
emp_cov = cov_acc / n_samples

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
im0 = axes[0].imshow(emp_var, vmin=0.8, vmax=1.2, cmap="RdBu_r")
axes[0].set_title(f"Empirical $\\mathrm{{Var}}(X_{{ij}})$ (target: 1.0)")
plt.colorbar(im0, ax=axes[0], shrink=0.8)

im1 = axes[1].imshow(emp_cov, vmin=rho_test - 0.2, vmax=rho_test + 0.2, cmap="RdBu_r")
axes[1].set_title(f"Empirical $\\mathrm{{Cov}}(X_{{ij}}, X_{{ji}})$ (target: {rho_test})")
plt.colorbar(im1, ax=axes[1], shrink=0.8)

plt.suptitle(f"T-correlated matrix statistics ($n={n_small}$, {n_samples} samples)", y=1.02)
plt.tight_layout()
plt.savefig(FIGDIR + "04_t_correlated_stats.pdf", bbox_inches="tight")
plt.show()

off_mask = ~jnp.eye(n_small, dtype=bool)
print(f"Mean off-diagonal variance:    {float(jnp.mean(emp_var[off_mask])):.4f} (target: 1.0)")
print(f"Mean off-diagonal covariance:  {float(jnp.mean(emp_cov[off_mask])):.4f} (target: {rho_test})")

# %% [markdown]
# **Interpretation:** The generator correctly produces unit-variance entries
# with the prescribed pairwise correlation $\tau_{ij}$. The heatmaps show
# uniform variance $\approx 1$ and uniform covariance $\approx 0.6$, as
# expected for constant $T = 0.6 \cdot \mathbf{1}$.

# %% [markdown]
# ---
# ### 3. Elliptic matrices: Onsager scaling with $\rho$
#
# For $T = \rho \cdot \mathbf{1}$ (elliptic model), the Onsager coefficient
# at each index becomes $\rho \langle \partial h \rangle$ instead of
# $\langle \partial h \rangle$. We verify this scaling by measuring the
# Onsager energy across different $\rho$ values.

# %%
n = 300
key = jax.random.PRNGKey(10)
S = jnp.ones((n, n), dtype=jnp.float64) / n
X_base = t_correlated_gaussian(n, jnp.ones((n, n), dtype=jnp.float64), key)
W = form_matrix(X_base, S)
x0 = jnp.ones(n, dtype=jnp.float64)
eta = jnp.zeros(n, dtype=jnp.float64)

rhos = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
onsager_energies = []

for rho in rhos:
    T_rho = rho * jnp.ones((n, n), dtype=jnp.float64)
    V_rho = compute_V(S, T_rho)
    hist = amp_nonsymmetric(W, V_rho, H_ID, DH_ID, x0, eta, 3)
    ons = W @ hist[1] - hist[2] # we isolate the Onsager from step 2
    onsager_energies.append(float(jnp.sum(ons ** 2) / n))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(rhos, onsager_energies, "o-", ms=8, lw=2, label="Empirical Onsager energy $\\|\\mathrm{ons}\\|^2/n$")
rho_arr = jnp.array(rhos)
expected = onsager_energies[-1] * rho_arr ** 2 # we expect quadratic scaling
ax.plot(rhos, expected, "k--", alpha=0.5, label="$\\propto \\rho^2$ reference")
ax.set_xlabel("Correlation parameter $\\rho$")
ax.set_ylabel("Onsager energy per coordinate")
ax.set_title(f"Elliptic model: Onsager scales as $\\rho^2$ ($n={n}$)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIGDIR + "04_elliptic_onsager.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** The Onsager energy follows an exact $\rho^2$ scaling
# law. At $\rho = 0$ (independent entries, no correlation between $X_{ij}$
# and $X_{ji}$), the Onsager vanishes entirely --- the correction becomes
# unnecessary because the matrix has no ``memory'' across transposes.
# At $\rho = 1$ (symmetric matrix), we recover the full standard AMP Onsager.

# %% [markdown]
# ---
# ### 4. Block-correlated model: per-block Onsager and variance stability
#
# The block-correlated model (Section 2.6) has $S = \mathbf{1}/n$ and
# block-structured $T$ with intra-block correlation $\rho_1$ and inter-block
# $\rho_2$. The Onsager coefficient depends on which block index $i$ belongs to:
#
# $$(\text{Block 1})\quad \mathrm{ons}_i = r\,\rho_1\langle \partial h\rangle_{I_1} + (1-r)\,\rho_2\langle \partial h\rangle_{I_2}$$
# $$(\text{Block 2})\quad \mathrm{ons}_i = r\,\rho_2\langle \partial h\rangle_{I_1} + (1-r)\,\rho_1\langle \partial h\rangle_{I_2}$$

# %%
n1, n2 = 150, 150
n_bc = n1 + n2
rho1, rho2 = 0.9, 0.3
W_bc, S_bc, T_bc, V_bc = block_correlated_model(n1, n2, rho1, rho2, jax.random.PRNGKey(20))
x0_bc = jnp.ones(n_bc, dtype=jnp.float64)
eta_bc = jnp.zeros(n_bc, dtype=jnp.float64)

hist_bc = amp_nonsymmetric(W_bc, V_bc, H_ID, DH_ID, x0_bc, eta_bc, 20)
var_bc = variance_trajectory(hist_bc)

# we verify the per-block Onsager formula at step t=5
t_check = 5
dh_t = DH_ID(hist_bc[t_check], eta_bc, t_check)
ons_empirical = V_bc @ dh_t
r = n1 / n_bc
ons_expected_b1 = r * rho1 * float(jnp.mean(dh_t[:n1])) + (1 - r) * rho2 * float(jnp.mean(dh_t[n1:]))
ons_expected_b2 = r * rho2 * float(jnp.mean(dh_t[:n1])) + (1 - r) * rho1 * float(jnp.mean(dh_t[n1:]))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(range(21), var_bc, "o-", ms=4, label="AMP variance $\\|x^{(t)}\\|^2/n$")
axes[0].axhline(1.0, color="k", ls=":", alpha=0.4, label="SE prediction")
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel("$\\|x^{(t)}\\|^2 / n$")
axes[0].set_title(f"Block-correlated ($\\rho_1={rho1}$, $\\rho_2={rho2}$, $n={n_bc}$)")
axes[0].legend(fontsize=8)
axes[0].set_ylim(0, 3)

axes[1].plot(range(n_bc), ons_empirical, ".", ms=2, alpha=0.5, label="Empirical $(V\\,\\partial h)_i$")
axes[1].axhline(ons_expected_b1, color="tab:blue", ls="--", lw=2, label=f"Block 1 theory = {ons_expected_b1:.4f}")
axes[1].axhline(ons_expected_b2, color="tab:orange", ls="--", lw=2, label=f"Block 2 theory = {ons_expected_b2:.4f}")
axes[1].axvline(n1, color="gray", ls=":", alpha=0.5)
axes[1].set_xlabel("Index $i$")
axes[1].set_ylabel("Onsager coefficient")
axes[1].set_title(f"Per-index Onsager at $t={t_check}$")
axes[1].legend(fontsize=7)

plt.tight_layout()
plt.savefig(FIGDIR + "04_block_correlated.pdf", bbox_inches="tight")
plt.show()

print(f"Block 1: empirical = {float(ons_empirical[0]):.6f}, theory = {ons_expected_b1:.6f}")
print(f"Block 2: empirical = {float(ons_empirical[n1]):.6f}, theory = {ons_expected_b2:.6f}")

# %% [markdown]
# **Interpretation:** The variance remains bounded and close to the SE
# prediction $\tau^2 = 1$ despite the non-trivial correlation structure.
# The per-index Onsager coefficients show a clear two-level step function:
# indices in Block 1 and Block 2 receive different corrections, matching
# the Section 2.6 formula exactly. This demonstrates that the non-symmetric
# AMP correctly adapts the Onsager to the correlation structure.

# %% [markdown]
# ---
# ### 5. Sweep over block correlation parameters
#
# How does the variance trajectory change as we vary $\rho_1$ and $\rho_2$?

# %%
configs = [
    (1.0, 1.0, "Symmetric ($\\rho_1 = \\rho_2 = 1$)"),
    (0.8, 0.3, "Moderate ($\\rho_1=0.8$, $\\rho_2=0.3$)"),
    (0.5, 0.0, "Half-correlated ($\\rho_1=0.5$, $\\rho_2=0$)"),
    (0.3, -0.3, "Mixed sign ($\\rho_1=0.3$, $\\rho_2=-0.3$)"),
]

fig, ax = plt.subplots(figsize=(8, 5))
for idx, (r1, r2, label) in enumerate(configs):
    W_c, _, _, V_c = block_correlated_model(100, 100, r1, r2, jax.random.PRNGKey(30 + idx))
    nc = 200
    hist_c = amp_nonsymmetric(W_c, V_c, H_ID, DH_ID, jnp.ones(nc), jnp.zeros(nc), 18)
    ax.plot(range(19), variance_trajectory(hist_c), "o-", ms=4, label=label)

ax.axhline(1.0, color="k", ls=":", alpha=0.4)
ax.set_xlabel("Iteration $t$")
ax.set_ylabel("$\\|x^{(t)}\\|^2 / n$")
ax.set_title("Variance trajectory across block-correlated configurations ($n=200$)")
ax.legend(fontsize=8)
ax.set_ylim(0, 4)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIGDIR + "04_block_rho_sweep.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** The variance trajectory is stable across all
# configurations, consistent with the theory: the Density Evolution (which
# governs the limiting variance) depends only on $S$, not on $T$. The
# correlation structure affects the Onsager correction but not the asymptotic
# variance level. All curves fluctuate around $\tau^2 = 1$.

# %% [markdown]
# ---
# ### 6. $d$-regular sparse model
#
# For the $d$-regular model (Section 2.6.1), $S = A/d$ where $A$ is a
# $d$-regular graph adjacency, $T = \mathbf{1}$ (symmetric $X$). The Onsager
# becomes neighbor-local: $\mathrm{ons}_i = \frac{1}{d}\sum_{j \sim i} \partial h(x_j^t)$.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

ds = [4, 6, 10, 20, 50]
n_dreg = 200
for d in ds:
    W_d, S_d, T_d, V_d, A_d = d_regular_model(n_dreg, d, jax.random.PRNGKey(40 + d))
    hist_d = amp_nonsymmetric(W_d, V_d, H_ID, DH_ID,
                               jnp.ones(n_dreg), jnp.zeros(n_dreg), 15)
    axes[0].plot(range(16), variance_trajectory(hist_d), "o-", ms=3, label=f"$d={d}$")

axes[0].axhline(1.0, color="k", ls=":", alpha=0.4)
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel("$\\|x^{(t)}\\|^2 / n$")
axes[0].set_title(f"$d$-regular AMP variance ($n={n_dreg}$)")
axes[0].legend(fontsize=8)
axes[0].set_ylim(0, 5)

# we show the adjacency pattern for d=6
A_show = circulant_adjacency(50, 6)
axes[1].imshow(A_show, cmap="Greys", interpolation="nearest")
axes[1].set_title("Circulant adjacency $A$ ($n=50$, $d=6$)")
axes[1].set_xlabel("Column")
axes[1].set_ylabel("Row")

plt.tight_layout()
plt.savefig(FIGDIR + "04_d_regular.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** For larger $d$, the variance trajectory is tighter
# around $\tau^2 = 1$ --- expected because the concentration of the empirical
# Onsager improves with degree. At small $d$ (e.g., $d=4$), finite-size
# fluctuations are visible but the variance remains bounded. This confirms
# the theory: AMP with the correct per-index Onsager works even on sparse
# variance profiles.

# %% [markdown]
# ---
# ### 7. Density Evolution: theory vs practice overlay
#
# The DE (Definition 1.4) predicts the per-step variance $\text{Var}(Z^t)$
# independently of $T$. We compare this theoretical prediction with the
# empirical variance $\|x^{(t)}\|^2/n$ from the AMP on actual matrices.

# %%
h_de_id = lambda x, t: x
dh_de_id = lambda x, t: jnp.ones_like(x)
h_de_tanh = lambda x, t: jnp.tanh(x)
dh_de_tanh = lambda x, t: 1.0 - jnp.tanh(x) ** 2

t_max_de = 10
R_id, var_id, edh_id = density_evolution_homogeneous(h_de_id, dh_de_id, 1.0, t_max_de,
                                                      n_mc=80_000, key=jax.random.PRNGKey(50))
R_tanh, var_tanh, edh_tanh = density_evolution_homogeneous(h_de_tanh, dh_de_tanh, 1.0, t_max_de,
                                                            n_mc=80_000, key=jax.random.PRNGKey(51))

# we run AMP on a large matrix to compare
n_de = 800
W_de, _, _, V_de = block_correlated_model(400, 400, 0.7, 0.3, jax.random.PRNGKey(52))
x0_de = jnp.ones(n_de, dtype=jnp.float64)
eta_de = jnp.zeros(n_de, dtype=jnp.float64)

hist_de_id = amp_nonsymmetric(W_de, V_de, H_ID, DH_ID, x0_de, eta_de, t_max_de)
hist_de_tanh = amp_nonsymmetric(W_de, V_de, H_TANH, DH_TANH, x0_de, eta_de, t_max_de)

emp_id = variance_trajectory(hist_de_id)
emp_tanh = variance_trajectory(hist_de_tanh)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(range(1, t_max_de + 1), var_id, "s-", ms=7, color="tab:blue",
             label="DE prediction $\\sigma_t^2$")
axes[0].plot(range(1, t_max_de + 1), emp_id[1:], "o--", ms=5, color="tab:red",
             label="Empirical $\\|x^{(t)}\\|^2/n$")
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel("Variance")
axes[0].set_title(f"Identity denoiser ($n={n_de}$, block-correlated)")
axes[0].legend(fontsize=8)
axes[0].set_ylim(0, 3)
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(1, t_max_de + 1), var_tanh, "s-", ms=7, color="tab:blue",
             label="DE prediction $\\sigma_t^2$")
axes[1].plot(range(1, t_max_de + 1), emp_tanh[1:], "o--", ms=5, color="tab:red",
             label="Empirical $\\|x^{(t)}\\|^2/n$")
axes[1].set_xlabel("Iteration $t$")
axes[1].set_ylabel("Variance")
axes[1].set_title(f"Tanh denoiser ($n={n_de}$, block-correlated)")
axes[1].legend(fontsize=8)
axes[1].set_ylim(0, 1.2)
axes[1].grid(True, alpha=0.3)

plt.suptitle("Density Evolution vs empirical AMP", y=1.02)
plt.tight_layout()
plt.savefig(FIGDIR + "04_de_vs_empirical.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** The DE prediction tracks the empirical variance
# accurately, confirming the main theorem of v7.tex. For the identity
# denoiser, the DE predicts constant variance $\sigma_t^2 = 1$, and the
# empirical trajectory fluctuates around this value. For tanh, the variance
# decreases monotonically toward a fixed point, matching the DE curve.
# Crucially, the DE depends only on $S$ (here $\mathbf{1}/n$) and not on $T$
# (block-correlated with $\rho_1 = 0.7$, $\rho_2 = 0.3$).

# %% [markdown]
# ---
# ### 8. AMP vs AMP-W vs AMP-Z: universality of the three variants
#
# All three AMP variants share the same limiting behavior (Theorem 2.2)
# but differ in their Onsager approximation. We compare their variance
# trajectories on the same matrix.

# %%
n_cmp = 400
W_cmp, S_cmp, T_cmp, V_cmp = block_correlated_model(200, 200, 0.8, 0.4, jax.random.PRNGKey(60))
x0_cmp = jnp.ones(n_cmp, dtype=jnp.float64)
eta_cmp = jnp.zeros(n_cmp, dtype=jnp.float64)
t_cmp = 12

# we compute DE for AMP-Z Onsager coefficients
_, _, edh_z = density_evolution_homogeneous(h_de_id, dh_de_id, 1.0, t_cmp,
                                             n_mc=50_000, key=jax.random.PRNGKey(61))

hist_amp = amp_nonsymmetric(W_cmp, V_cmp, H_ID, DH_ID, x0_cmp, eta_cmp, t_cmp)
hist_w = amp_w_nonsymmetric(W_cmp, H_ID, DH_ID, x0_cmp, eta_cmp, t_cmp)
hist_z = amp_z_nonsymmetric(W_cmp, V_cmp, H_ID, x0_cmp, eta_cmp, t_cmp, edh_z)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(range(t_cmp + 1), variance_trajectory(hist_amp), "o-", ms=5, label="AMP (Eq 2.14, $V\\,\\partial h$)")
axes[0].plot(range(t_cmp + 1), variance_trajectory(hist_w), "s--", ms=5, label="AMP-W (Eq 2.12, $W{\\odot}W^\\top$)")
axes[0].plot(range(t_cmp + 1), variance_trajectory(hist_z), "^:", ms=5, label="AMP-Z (Def 2.5, $V\\,\\mathbb{E}[\\partial h]$)")
axes[0].axhline(1.0, color="k", ls=":", alpha=0.4)
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel("$\\|x^{(t)}\\|^2 / n$")
axes[0].set_title(f"Variance comparison ($n={n_cmp}$)")
axes[0].legend(fontsize=7)
axes[0].set_ylim(0, 3)

# we measure pairwise differences
diff_w = [float(jnp.sqrt(jnp.mean((hist_amp[t] - hist_w[t])**2))) for t in range(t_cmp + 1)]
diff_z = [float(jnp.sqrt(jnp.mean((hist_amp[t] - hist_z[t])**2))) for t in range(t_cmp + 1)]

axes[1].plot(range(t_cmp + 1), diff_w, "s-", ms=5, label="$\\|\\mathrm{AMP} - \\mathrm{AMP\\text{-}W}\\|_{\\mathrm{rms}}$")
axes[1].plot(range(t_cmp + 1), diff_z, "^-", ms=5, label="$\\|\\mathrm{AMP} - \\mathrm{AMP\\text{-}Z}\\|_{\\mathrm{rms}}$")
axes[1].set_xlabel("Iteration $t$")
axes[1].set_ylabel("RMS difference")
axes[1].set_title("Inter-variant divergence")
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGDIR + "04_amp_variants.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** All three variants track the same variance level,
# confirming the universality result (Theorem 2.2). The inter-variant RMS
# difference grows slowly with $t$, reflecting the different finite-$n$
# approximation quality of each Onsager estimator:
# - AMP-W uses $W \odot W^\top$ (one-sample estimate of $V$): noisier.
# - AMP-Z uses theoretical $\mathbb{E}[\partial h(Z^t)]$: closest to theory.
# - AMP uses empirical $\partial h(x^t)$ (average over coordinates): practical middle ground.

# %% [markdown]
# ---
# ### 9. Scaling with $n$: finite-size convergence
#
# We study how the variance trajectory approaches the DE prediction as $n$
# grows. **One random matrix per $n$** gives a jagged curve (a single draw need
# not decrease monotonically); we therefore **average over many seeds** per $n$
# and plot the **mean** of $\max_t |\,\|x^{(t)}\|^2/n - 1\,|$ (identity
# denoiser: homogeneous DE predicts $\sigma_t^2 \equiv 1$).

# %%
ns_scaling = [100, 200, 400, 800, 2000]
t_scale = 8
n_mc_n = 48 # we average over independent matrices per n so the log-log trend is smooth
max_dev_mean = []

for n_s in ns_scaling:
    half = n_s // 2
    max_devs_one_n = []
    for s in range(n_mc_n):
        key = jax.random.fold_in(jax.random.PRNGKey(70), n_s * 10_000 + s)
        W_s, _, _, V_s = block_correlated_model(half, half, 0.7, 0.3, key)
        hist_s = amp_nonsymmetric(W_s, V_s, H_ID, DH_ID,
                                   jnp.ones(n_s), jnp.zeros(n_s), t_scale)
        emp_s = variance_trajectory(hist_s)
        max_dev = max(abs(v - 1.0) for v in emp_s[1:]) # we compare to SE = 1.0
        max_devs_one_n.append(max_dev)
    arr = jnp.array(max_devs_one_n)
    max_dev_mean.append(float(jnp.mean(arr)))

max_dev_mean = jnp.array(max_dev_mean)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

for i, n_s in enumerate(ns_scaling):
    half = n_s // 2
    W_s, _, _, V_s = block_correlated_model(half, half, 0.7, 0.3, jax.random.PRNGKey(70 + n_s))
    hist_s = amp_nonsymmetric(W_s, V_s, H_ID, DH_ID,
                               jnp.ones(n_s), jnp.zeros(n_s), t_scale)
    axes[0].plot(range(t_scale + 1), variance_trajectory(hist_s), "o-", ms=4, label=f"$n={n_s}$")

axes[0].axhline(1.0, color="k", ls=":", alpha=0.4)
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel("$\\|x^{(t)}\\|^2 / n$")
axes[0].set_title("Variance vs iteration for increasing $n$ (one draw each)")
axes[0].legend(fontsize=8)
axes[0].set_ylim(0, 3)

ns_arr = jnp.array(ns_scaling, dtype=float)
axes[1].loglog(ns_scaling, max_dev_mean, "o-", ms=8, lw=2, color="tab:blue", label="mean max deviation")
slope_ref = float(max_dev_mean[0]) * (ns_arr / ns_arr[0]) ** (-0.5)
axes[1].loglog(ns_scaling, slope_ref, "k--", alpha=0.4, label="$O(n^{-1/2})$ reference")
axes[1].set_xlabel("Matrix size $n$")
axes[1].set_ylabel(r"mean $\max_t \left|\|x^{(t)}\|^2/n - 1\right|$ (over seeds)")
axes[1].set_title("Finite-size deviation from DE (mean over 48 matrices per $n$)")
axes[1].legend(fontsize=7)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGDIR + "04_scaling_n.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** Averaged over many matrices (mean plotted, no $\pm$ std band),
# the deviation from the DE level $\sigma_t^2 \equiv 1$ shrinks as $n$ grows,
# consistent with a $O(n^{-1/2})$-type concentration of the empirical Onsager term.
# A **single** realization per $n$ can easily look non-monotone --- that is sampling
# noise, not a contradiction with the theory.

# %% [markdown]
# ---
# ### 10. Denoiser comparison: identity vs tanh
#
# We compare the AMP behavior with two denoisers on the same block-correlated
# matrix, also showing the per-iterate empirical distributions.

# %%
n_den = 500
W_den, _, _, V_den = block_correlated_model(250, 250, 0.8, 0.3, jax.random.PRNGKey(80))
x0_den = jnp.ones(n_den, dtype=jnp.float64)
eta_den = jnp.zeros(n_den, dtype=jnp.float64)
t_den = 12

hist_id = amp_nonsymmetric(W_den, V_den, H_ID, DH_ID, x0_den, eta_den, t_den)
hist_tanh = amp_nonsymmetric(W_den, V_den, H_TANH, DH_TANH, x0_den, eta_den, t_den)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))

# we plot variance trajectories
axes[0, 0].plot(range(t_den + 1), variance_trajectory(hist_id), "o-", ms=4, label="Identity")
axes[0, 0].plot(range(t_den + 1), variance_trajectory(hist_tanh), "s-", ms=4, label="Tanh")
axes[0, 0].axhline(1.0, color="k", ls=":", alpha=0.4)
axes[0, 0].set_xlabel("Iteration $t$")
axes[0, 0].set_ylabel("$\\|x^{(t)}\\|^2 / n$")
axes[0, 0].set_title("Variance trajectory")
axes[0, 0].legend(fontsize=8)
axes[0, 0].set_ylim(0, 2.5)

# we plot histograms at different t for identity
for col, t_show in enumerate([1, 5, 10]):
    ax = axes[0, col + 1] if col < 2 else axes[1, 0]
    data = hist_id[t_show]
    sigma = float(jnp.std(data))
    ax.hist(data, bins=40, density=True, alpha=0.5, color="tab:blue", label="Identity")
    z = jnp.linspace(-4 * sigma, 4 * sigma, 200)
    ax.plot(z, jnp.exp(-z**2 / (2 * sigma**2)) / (sigma * jnp.sqrt(2 * jnp.pi)), "b-", lw=1.5)
    data_t = hist_tanh[t_show]
    sigma_t = float(jnp.std(data_t))
    ax.hist(data_t, bins=40, density=True, alpha=0.5, color="tab:orange", label="Tanh")
    z_t = jnp.linspace(-4 * sigma_t, 4 * sigma_t, 200)
    ax.plot(z_t, jnp.exp(-z_t**2 / (2 * sigma_t**2)) / (sigma_t * jnp.sqrt(2 * jnp.pi)),
            color="tab:orange", ls="-", lw=1.5)
    ax.set_title(f"$t = {t_show}$")
    ax.legend(fontsize=7)

# we plot the Onsager coefficient profile at t=6
for ax_idx, (name, hist, color) in enumerate([("Identity", hist_id, "tab:blue"),
                                                ("Tanh", hist_tanh, "tab:orange")]):
    ax = axes[1, ax_idx + 1]
    dh_vals = DH_ID(hist[6], eta_den, 6) if name == "Identity" else DH_TANH(hist[6], eta_den, 6)
    ons = V_den @ dh_vals
    ax.plot(range(n_den), ons, ".", ms=1, color=color, alpha=0.6)
    ax.axvline(250, color="gray", ls=":", alpha=0.5)
    ax.set_xlabel("Index $i$")
    ax.set_ylabel("Onsager $i$")
    ax.set_title(f"{name}: Onsager at $t=6$")

plt.tight_layout()
plt.savefig(FIGDIR + "04_denoiser_comparison.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** With the identity denoiser, the variance stays constant
# and the iterates remain Gaussian with constant width --- the Onsager
# perfectly cancels the correlation. With tanh, the saturating nonlinearity
# compresses the iterates: the empirical distribution narrows over time,
# matching the decreasing DE variance. The per-index Onsager profiles show
# the block structure: for the identity, all derivatives are 1 so the Onsager
# is perfectly flat within each block; for tanh, the derivative varies with
# the iterate value, creating richer per-index structure.

# %% [markdown]
# ---
# ### 11. DE covariance matrix structure
#
# The DE produces a growing sequence of covariance matrices $R^1, R^2, \ldots$
# We visualize their structure for both denoisers.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ax, (R_list, name) in zip(axes, [(R_id, "Identity"), (R_tanh, "Tanh")]):
    R_last = R_list[-1] # we show R^{t_max}
    im = ax.imshow(R_last, cmap="viridis", interpolation="nearest")
    ax.set_title(f"{name}: $R^{{{t_max_de}}}$ ({R_last.shape[0]}$\\times${R_last.shape[1]})")
    ax.set_xlabel("$s'$")
    ax.set_ylabel("$s$")
    plt.colorbar(im, ax=ax, shrink=0.8)

plt.suptitle("DE covariance matrices $R^t$ (homogeneous case)", y=1.02)
plt.tight_layout()
plt.savefig(FIGDIR + "04_de_covariance.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** For the identity denoiser, $R^t$ is (approximately) the
# identity matrix, reflecting asymptotic independence of successive iterates.
# For tanh, the off-diagonal correlations are non-zero (consecutive iterates
# share information through the nonlinearity), and the diagonal entries
# decrease --- the signature of variance contraction.

# %% [markdown]
# ---
# ### 12. Runtime benchmarks
#
# We measure wall-clock time for the AMP and AMP-W variants as a function of
# matrix size $n$, confirming the $O(T n^2)$ per-step complexity.

# %%
ns_time = [100, 200, 400, 600, 800]
t_bench = 10
times_amp, times_w = [], []

for n_t in ns_time:
    half = n_t // 2
    W_t, _, _, V_t = block_correlated_model(half, half, 0.7, 0.3, jax.random.PRNGKey(90 + n_t))
    x0_t = jnp.ones(n_t, dtype=jnp.float64)
    eta_t = jnp.zeros(n_t, dtype=jnp.float64)

    _ = amp_nonsymmetric(W_t, V_t, H_ID, DH_ID, x0_t, eta_t, 1) # we warm up JAX
    _ = amp_w_nonsymmetric(W_t, H_ID, DH_ID, x0_t, eta_t, 1)

    t0 = time.perf_counter()
    _ = amp_nonsymmetric(W_t, V_t, H_ID, DH_ID, x0_t, eta_t, t_bench)
    times_amp.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    _ = amp_w_nonsymmetric(W_t, H_ID, DH_ID, x0_t, eta_t, t_bench)
    times_w.append(time.perf_counter() - t0)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(ns_time, times_amp, "o-", ms=7, label="AMP (Eq 2.14)")
ax.loglog(ns_time, times_w, "s-", ms=7, label="AMP-W (Eq 2.12)")
ref = times_amp[0] * (jnp.array(ns_time, dtype=float) / ns_time[0]) ** 2
ax.loglog(ns_time, ref, "k--", alpha=0.4, label="$O(n^2)$ reference")
ax.set_xlabel("Matrix size $n$")
ax.set_ylabel("Wall-clock time (s)")
ax.set_title(f"Runtime scaling ($T={t_bench}$ iterations)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIGDIR + "04_runtime_scaling.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# **Interpretation:** Both AMP and AMP-W scale as $O(n^2)$ per iteration
# (dominated by the matrix-vector product $W h(x^t)$), confirmed by the
# parallel slope with the $n^2$ reference line. AMP-W has a slight overhead
# from computing $W \odot W^\top$ once upfront but is otherwise comparable.
# For $n = 800$ and $T = 10$ steps, the total runtime is under a second on
# CPU --- fast enough for interactive exploration.

# %% [markdown]
# ---
# ### Summary of key findings
#
# | Result | Validation |
# |--------|-----------|
# | Symmetric reduction | Non-symmetric AMP $\equiv$ standard AMP when $T=\mathbf{1}$, $S=\mathbf{1}/n$ |
# | Elliptic scaling | Onsager energy $\propto \rho^2$, vanishes at $\rho=0$ |
# | Block-correlated Onsager | Matches Section 2.6 formula exactly |
# | DE independence of $T$ | Empirical variance matches DE across all $T$ configurations |
# | $O(n^{-1/2})$ convergence | Finite-size deviation decreases as $\sqrt{n}$ |
# | Three-variant universality | AMP, AMP-W, AMP-Z give same variance trajectory |
# | $O(n^2)$ runtime | Confirmed for both AMP and AMP-W |

# %%
print("All benchmarks completed.")
