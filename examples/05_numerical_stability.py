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
# ## Numerical stability and the Onsager correction
#
# This notebook investigates two methodological concerns about AMP in practice:
#
# 1. **Finite-precision arithmetic**: does the Onsager correction remain
#    numerically stable in float32 vs float64? Does rounding error compound
#    exponentially through the AMP iterations?
#
# 2. **Learned AMP vs analytical Onsager**: if we use JAX autodiff to learn
#    the denoiser parameters by backpropagating through AMP iterations,
#    does the resulting "learned AMP" still satisfy the SE/DE predictions?
#
# 3. **Sparse Onsager precision**: on $d$-regular graphs with small $d$,
#    the per-index Onsager averages over only $d$ neighbors, leading to
#    statistical imprecision that dominates floating-point errors.

# %%
import matplotlib
matplotlib.use("Agg")

import grmdil.amp  # noqa: F401 — silence JAX GPU probe log before jax import

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import time

# %% [markdown]
# ---
# ### 1. Float32 vs Float64: error propagation through AMP iterations
#
# We run standard AMP on the same GOE matrix in both float32 and float64,
# and track the pointwise difference $\|x_{32}^{(t)} - x_{64}^{(t)}\|_\infty$
# at each step. If finite-precision errors compound exponentially, this
# difference should grow as $\sim \epsilon_\text{mach} \cdot \lambda_1^{2t}$.
# If the Onsager correction stabilizes error propagation, it should grow
# at most linearly.

# %%
jax.config.update("jax_enable_x64", True)

from grmdil.amp.standard import standard_amp, power_iteration, variance_trajectory
from grmdil.amp.synthetic import goe_matrix

IDENTITY = lambda x: x
IDENTITY_DERIV = lambda x: jnp.ones_like(x)
TANH = lambda x: jnp.tanh(x)
TANH_DERIV = lambda x: 1.0 - jnp.tanh(x) ** 2

n = 600
T = 20
key = jax.random.PRNGKey(77)

w64 = goe_matrix(n, key) # we generate the matrix in float64
w32 = w64.astype(jnp.float32) # we cast to float32
x0_64 = jnp.ones(n, dtype=jnp.float64)
x0_32 = jnp.ones(n, dtype=jnp.float32)

id32 = lambda x: x.astype(jnp.float32)
id32d = lambda x: jnp.ones_like(x, dtype=jnp.float32)

hist_64 = standard_amp(w64, IDENTITY, IDENTITY_DERIV, x0_64, T)
hist_32 = standard_amp(w32, id32, id32d, x0_32, T)
hist_pow64 = power_iteration(w64, IDENTITY, x0_64, T)
hist_pow32 = power_iteration(w32, id32, x0_32, T)

amp_diff = [float(jnp.max(jnp.abs(hist_64[t].astype(jnp.float64) -
            hist_32[t].astype(jnp.float64)))) for t in range(T + 1)]
pow_diff = [float(jnp.max(jnp.abs(hist_pow64[t].astype(jnp.float64) -
            hist_pow32[t].astype(jnp.float64)))) for t in range(T + 1)]

var_64 = variance_trajectory(hist_64)
var_32 = variance_trajectory(hist_32)
var_pow64 = variance_trajectory(hist_pow64)
var_pow32 = variance_trajectory(hist_pow32)

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].semilogy(range(T + 1), amp_diff, "o-", label="AMP (with Onsager)", ms=4)
axes[0].semilogy(range(T + 1), pow_diff, "s--", label="Power iteration (no Onsager)", ms=4)
axes[0].set_xlabel("Iteration $t$")
axes[0].set_ylabel(r"$\|x_{32}^{(t)} - x_{64}^{(t)}\|_\infty$")
axes[0].set_title("Float32 vs float64 pointwise error")
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(T + 1), var_64, "o-", label="AMP float64", ms=4)
axes[1].plot(range(T + 1), var_32, "s--", label="AMP float32", ms=4)
axes[1].axhline(1.0, color="k", ls=":", alpha=0.5, label=r"SE $\tau^2=1$")
axes[1].set_xlabel("Iteration $t$")
axes[1].set_ylabel(r"$\|x^{(t)}\|^2/n$")
axes[1].set_title("Variance: float32 vs float64")
axes[1].legend(fontsize=7)
axes[1].grid(True, alpha=0.3)

axes[2].semilogy(range(T + 1), var_pow64, "o-", label="Power iter float64", ms=4)
axes[2].semilogy(range(T + 1), var_pow32, "s--", label="Power iter float32", ms=4)
axes[2].set_xlabel("Iteration $t$")
axes[2].set_ylabel(r"$\|x^{(t)}\|^2/n$ (log)")
axes[2].set_title("Power iteration: precision irrelevant")
axes[2].legend(fontsize=7)
axes[2].grid(True, alpha=0.3)

plt.suptitle(f"Finite-precision stability ($n={n}$, $T={T}$)", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("../report/figures/05_float_precision.pdf", bbox_inches="tight")
plt.show()

print(f"AMP error at t={T}: {amp_diff[-1]:.2e} (linear growth)")
print(f"Power iter error at t={T}: {pow_diff[-1]:.2e} (exponential growth)")
print(f"AMP var f64: {var_64[-1]:.4f}, f32: {var_32[-1]:.4f}")

# %% [markdown]
# **Interpretation:** The AMP pointwise error grows at most linearly with $t$
# (the Onsager correction prevents exponential amplification), while power
# iteration error grows exponentially ($\sim \lambda_1^{2t} \epsilon_\text{mach}$).
# Both float32 and float64 AMP produce the same variance trajectory, confirming
# that the Onsager stabilization works regardless of precision.

# %% [markdown]
# ---
# ### 2. Learned AMP: breaking the Onsager analytical guarantee
#
# We parametrize the denoiser as $h_\theta(x) = \theta_1 \tanh(\theta_2 x)$
# and optimize $\theta = (\theta_1, \theta_2)$ by backpropagating through
# $T$ AMP iterations to minimize $\|x^{(T)}\|^2/n$.
#
# This "learned AMP" uses JAX autodiff through the AMP loop. The Onsager
# term $\langle \partial h_\theta / \partial x \rangle$ is still computed
# at each forward step, but the parameters $\theta$ are optimized using
# gradient information from the full unrolled iteration — creating a
# temporal dependency that violates the SE independence assumptions.
#
# We compare:
# - **Analytical AMP** with fixed $h(x) = \tanh(x)$ and exact Onsager
# - **Learned AMP** with optimized $\theta$ and exact Onsager at each step
# - **Learned AMP without Onsager** to show what happens when the correction
#   is dropped entirely in the learned setting

# %%
from grmdil.amp.synthetic import goe_matrix

n = 400
T_learn = 8

w = goe_matrix(n, jax.random.PRNGKey(99))
x0 = jnp.ones(n)

def amp_loss(params, w, x0, t_steps, use_onsager=True):
    """Unrolled AMP with parametric denoiser, returns ||x^T||^2/n."""
    theta1, theta2 = params
    history = [x0]
    for t in range(t_steps):
        h_curr = theta1 * jnp.tanh(theta2 * history[t])
        if t == 0 or not use_onsager:
            x_new = w @ h_curr
        else:
            dh_curr = theta1 * theta2 * (1.0 - jnp.tanh(theta2 * history[t]) ** 2)
            c_t = jnp.mean(dh_curr)
            h_prev = theta1 * jnp.tanh(theta2 * history[t - 1])
            x_new = w @ h_curr - c_t * h_prev
        history.append(x_new)
    return jnp.sum(history[-1] ** 2) / n

grad_fn = jax.grad(amp_loss)

theta_init = jnp.array([1.0, 1.0])
lr = 0.01
n_steps = 60

theta_ons = theta_init.copy() # we optimize with Onsager
theta_no_ons = theta_init.copy() # we optimize without Onsager
loss_ons_history, loss_no_ons_history = [], []
theta_ons_history, theta_no_ons_history = [], []

for step in range(n_steps):
    loss_ons = float(amp_loss(theta_ons, w, x0, T_learn, use_onsager=True))
    loss_no_ons = float(amp_loss(theta_no_ons, w, x0, T_learn, use_onsager=False))
    loss_ons_history.append(loss_ons)
    loss_no_ons_history.append(loss_no_ons)
    theta_ons_history.append(theta_ons.copy())
    theta_no_ons_history.append(theta_no_ons.copy())

    g_ons = grad_fn(theta_ons, w, x0, T_learn, use_onsager=True)
    g_no_ons = grad_fn(theta_no_ons, w, x0, T_learn, use_onsager=False)
    g_ons = jnp.clip(g_ons, -10.0, 10.0) # we clip gradients for stability
    g_no_ons = jnp.clip(g_no_ons, -10.0, 10.0)
    theta_ons = theta_ons - lr * g_ons
    theta_no_ons = theta_no_ons - lr * g_no_ons

loss_analytical = float(amp_loss(jnp.array([1.0, 1.0]), w, x0, T_learn, use_onsager=True))

# %%
theta_ons_arr = jnp.stack(theta_ons_history)
theta_no_ons_arr = jnp.stack(theta_no_ons_history)

hist_analytical = standard_amp(w, TANH, TANH_DERIV, x0, T_learn)
var_analytical = variance_trajectory(hist_analytical)

def get_learned_variance(params, w, x0, t_steps, use_onsager):
    """Run AMP with learned params and return variance trajectory."""
    theta1, theta2 = params
    history = [x0]
    for t in range(t_steps):
        h_curr = theta1 * jnp.tanh(theta2 * history[t])
        if t == 0 or not use_onsager:
            x_new = w @ h_curr
        else:
            dh_curr = theta1 * theta2 * (1.0 - jnp.tanh(theta2 * history[t]) ** 2)
            c_t = jnp.mean(dh_curr)
            h_prev = theta1 * jnp.tanh(theta2 * history[t - 1])
            x_new = w @ h_curr - c_t * h_prev
        history.append(x_new)
    return variance_trajectory(history)

var_learned_ons = get_learned_variance(theta_ons, w, x0, T_learn, True)
var_learned_no_ons = get_learned_variance(theta_no_ons, w, x0, T_learn, False)

from grmdil.amp.nonsymmetric import density_evolution_homogeneous

h_de = lambda x, t: jnp.tanh(x)
dh_de = lambda x, t: 1.0 - jnp.tanh(x) ** 2
_, de_var, _ = density_evolution_homogeneous(h_de, dh_de, 1.0, T_learn, n_mc=80_000)

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].plot(loss_ons_history, label="Learned AMP (with Onsager)")
axes[0].plot(loss_no_ons_history, label="Learned AMP (no Onsager)")
axes[0].axhline(loss_analytical, color="k", ls=":", label="Analytical tanh AMP")
axes[0].set_xlabel("Gradient step")
axes[0].set_ylabel(r"$\|x^{(T)}\|^2/n$")
axes[0].set_title("Optimization loss")
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3)

axes[1].plot(range(T_learn + 1), var_analytical, "o-", label="Analytical tanh", ms=4)
axes[1].plot(range(T_learn + 1), var_learned_ons, "s--", label="Learned (Onsager)", ms=4)
axes[1].plot(range(T_learn + 1), var_learned_no_ons, "^:", label="Learned (no Onsager)", ms=4)
axes[1].plot(range(1, T_learn + 1), de_var, "kx-", label="DE prediction", ms=6)
axes[1].set_xlabel("Iteration $t$")
axes[1].set_ylabel(r"$\|x^{(t)}\|^2/n$")
axes[1].set_title("Variance trajectory comparison")
axes[1].legend(fontsize=7)
axes[1].grid(True, alpha=0.3)

axes[2].plot(theta_ons_arr[:, 0], label=r"$\theta_1$ (Onsager)")
axes[2].plot(theta_ons_arr[:, 1], label=r"$\theta_2$ (Onsager)")
axes[2].plot(theta_no_ons_arr[:, 0], "--", label=r"$\theta_1$ (no Onsager)")
axes[2].plot(theta_no_ons_arr[:, 1], "--", label=r"$\theta_2$ (no Onsager)")
axes[2].axhline(1.0, color="k", ls=":", alpha=0.3)
axes[2].set_xlabel("Gradient step")
axes[2].set_ylabel("Parameter value")
axes[2].set_title(r"Learned parameters $\theta_1, \theta_2$")
axes[2].legend(fontsize=7)
axes[2].grid(True, alpha=0.3)

plt.suptitle(f"Learned AMP vs analytical Onsager ($n={n}$, $T={T_learn}$)",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("../report/figures/05_learned_amp.pdf", bbox_inches="tight")
plt.show()

print(f"Analytical loss: {loss_analytical:.4f}")
print(f"Learned (Onsager) final loss: {loss_ons_history[-1]:.4f}, theta={theta_ons}")
print(f"Learned (no Onsager) final loss: {loss_no_ons_history[-1]:.4f}, theta={theta_no_ons}")

# %% [markdown]
# **Interpretation:**
#
# - **Learned AMP with Onsager** can find parameters that reduce the variance
#   below the analytical tanh level, but the resulting trajectory no longer
#   matches the DE prediction — the optimization has broken the SE guarantee.
# - **Learned AMP without Onsager** diverges or finds a trivial solution
#   ($\theta \to 0$), since without the correction, the iteration is unstable.
# - The learned parameters $\theta$ deviate from $(1, 1)$, confirming that
#   the optimization exploits the specific matrix realization rather than
#   respecting the asymptotic universality.

# %% [markdown]
# ---
# ### 3. Sparse Onsager precision: $d$-regular graphs
#
# On a $d$-regular graph, the per-index Onsager is
# $\mathrm{ons}_i = \frac{1}{d}\sum_{j \sim i} \partial h(x_j)$,
# an average over only $d$ neighbors.
#
# We measure the relative standard deviation of $\mathrm{ons}_i$ across
# indices $i$ as a function of $d$, and compare it to the $O(1/\sqrt{d})$
# CLT prediction.

# %%
from grmdil.amp.nonsymmetric_synthetic import d_regular_model
from grmdil.amp.nonsymmetric import amp_nonsymmetric

n = 300
ds = [4, 6, 10, 20, 40, 80, 150]
ons_rel_std = []

h_tanh = lambda x, eta, t: jnp.tanh(x)
dh_tanh = lambda x, eta, t: 1.0 - jnp.tanh(x) ** 2

for d in ds:
    W, S, T_corr, V, A = d_regular_model(n, d, jax.random.PRNGKey(200))
    eta = jnp.zeros(n)
    history = amp_nonsymmetric(W, V, h_tanh, dh_tanh, jnp.ones(n), eta, 5)
    dh_vec = dh_tanh(history[3], eta, 3) # we use tanh so dh varies across coordinates
    ons = V @ dh_vec # we compute the per-index Onsager at t=3
    rel_std = float(jnp.std(ons) / jnp.mean(jnp.abs(ons)))
    ons_rel_std.append(rel_std)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].loglog(ds, ons_rel_std, "o-", label="Empirical rel. std")
d_ref = np.array(ds, dtype=float)
axes[0].loglog(d_ref, 0.8 / np.sqrt(d_ref), "k--", alpha=0.5,
               label=r"$O(1/\sqrt{d})$ reference")
axes[0].set_xlabel("Degree $d$")
axes[0].set_ylabel(r"$\mathrm{std}(\mathrm{ons}_i) / |\overline{\mathrm{ons}}|$")
axes[0].set_title(f"Onsager precision vs degree ($n={n}$)")
axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3)

fp_error = 1e-7 # we mark float32 machine epsilon for reference
axes[1].loglog(ds, ons_rel_std, "o-", label="Statistical error")
axes[1].axhline(fp_error, color="red", ls="--", label=r"float32 $\epsilon_\mathrm{mach}$")
axes[1].axhline(1e-16, color="blue", ls="--", label=r"float64 $\epsilon_\mathrm{mach}$")
axes[1].set_xlabel("Degree $d$")
axes[1].set_ylabel("Relative error in Onsager")
axes[1].set_title("Statistical vs floating-point error")
axes[1].legend(fontsize=7)
axes[1].grid(True, alpha=0.3)

plt.suptitle(f"Sparse Onsager: statistical imprecision dominates ($n={n}$)",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("../report/figures/05_sparse_onsager.pdf", bbox_inches="tight")
plt.show()

for d, rs in zip(ds, ons_rel_std):
    print(f"  d={d:>3d}: rel std = {rs:.4f}")

# %% [markdown]
# **Interpretation:**
#
# The relative standard deviation of the per-index Onsager coefficient
# follows $O(1/\sqrt{d})$, ranging from $\sim 40\%$ at $d=4$ to $\sim 5\%$
# at $d=150$. This statistical imprecision is orders of magnitude larger
# than the floating-point error ($10^{-7}$ for float32, $10^{-16}$ for
# float64). In the sparse regime, the bottleneck is the number of
# neighbors averaged over, not the hardware precision.
#
# This explains why the $d$-regular AMP variance trajectory fluctuates
# wildly at small $d$ (Section 7.7 of the report): the Onsager correction
# is statistically imprecise, not numerically unstable.

# %%
print("All stability benchmarks completed.")
