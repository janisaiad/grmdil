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
# ## Non-Gaussian Wigner-like matrices: where state evolution is only a heuristic
#
# Standard AMP theory for Wigner matrices assumes **subgaussian** (often Gaussian)
# entries. We generate a **Laplace** symmetric matrix with the **same** entry-wise
# variance scaling as GOE and run **identity** denoiser AMP. The **state evolution**
# prediction for $\|x^{(t)}\|^2/n$ need not track the empirical trajectory — a
# methodological warning when porting algorithms to **heavy-tailed** or **structured**
# real data.

# %%
from __future__ import annotations

from pathlib import Path

import grmdil.amp  # noqa: F401

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

jax.config.update("jax_enable_x64", True)

from grmdil.amp.standard import standard_amp, state_evolution_identity, variance_trajectory
from grmdil.amp.synthetic import goe_matrix, laplace_wigner

IDENTITY = lambda x: x
IDENTITY_DERIV = lambda x: jnp.ones_like(x)


def main() -> None:
    n = 900
    t_steps = 100
    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)
    w_g = goe_matrix(n, k1)
    w_l = laplace_wigner(n, k2)
    x0 = jnp.ones(n)
    hist_g = standard_amp(w_g, IDENTITY, IDENTITY_DERIV, x0, t_steps)
    hist_l = standard_amp(w_l, IDENTITY, IDENTITY_DERIV, x0, t_steps)
    v_g = variance_trajectory(hist_g)
    v_l = variance_trajectory(hist_l)
    tau0 = float(jnp.mean(x0**2))
    se = state_evolution_identity(tau0, t_steps)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    t_axis = range(t_steps + 1)
    axes[0].plot(t_axis, v_g, "o-", label="empirical GOE")
    axes[0].plot(t_axis, se, "k--", label="SE (identity denoiser)")
    axes[0].set_title("GOE: SE matches (sanity)")
    axes[0].set_xlabel(r"$t$")
    axes[0].set_ylabel(r"$\|x^{(t)}\|^2/n$")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_axis, v_l, "s-", color="#c44e52", label="empirical Laplace")
    axes[1].plot(t_axis, se, "k--", label="same SE curve (Gaussian theory)")
    axes[1].set_title("Laplace entries: mismatch vs Gaussian SE")
    axes[1].set_xlabel(r"$t$")
    axes[1].set_ylabel(r"$\|x^{(t)}\|^2/n$")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    root = Path(__file__).resolve().parents[1]
    out = root / "report" / "figures" / "09_laplace_vs_goe_variance.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
