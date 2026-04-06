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
# ## Alternative corruption models vs the $\varepsilon$-principal minor threat model
#
# The robust AMP paper~\cite{ivkov2024robust} analyzes **principal-minor** corruption.
# Real adversaries might instead inject **sparse scattered** noise or **dense small**
# perturbations. This script compares naive AMP vs the **same** spectral-cleaning +
# clipped pipeline on three mechanisms (same $n$, comparable run). The point is
# **methodological**: the theory is sharp for one model; performance on other models
# is an **empirical** question.

# %%
from __future__ import annotations

from pathlib import Path

import grmdil.amp  # noqa: F401 — configure JAX logging before jax import

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

jax.config.update("jax_enable_x64", True)

from grmdil.amp.principal_minor import run_robust_amp_principal_minor
from grmdil.amp.standard import standard_amp
from grmdil.amp.synthetic import (
    dense_symmetric_gaussian_noise,
    entrywise_sparse_corruption,
    goe_matrix,
    principal_minor_corruption,
)

IDENTITY = lambda x: x
IDENTITY_DERIV = lambda x: jnp.ones_like(x)


def relative_mse_to_clean(
    y: jax.Array,
    x_clean: jax.Array,
    key_r: jax.Array,
    eps_robust: float,
    t_steps: int,
) -> tuple[float, float]:
    """Return (mse_naive, mse_robust) relative to standard AMP on x_clean."""
    n = x_clean.shape[0]
    x0 = jnp.ones(n)
    std_hist = standard_amp(x_clean, IDENTITY, IDENTITY_DERIV, x0, t_steps)
    ref = std_hist[-1]
    sig = float(jnp.sum(ref**2))
    naive_hist = standard_amp(y, IDENTITY, IDENTITY_DERIV, x0, t_steps)
    rob_hist, _, _ = run_robust_amp_principal_minor(
        y,
        IDENTITY,
        IDENTITY_DERIV,
        x0,
        t_steps,
        eps=eps_robust,
        c_t=16.0,
        key=key_r,
        max_removals=n,
    )
    m_n = float(jnp.sum((naive_hist[-1] - ref) ** 2)) / max(sig, 1e-12)
    m_r = float(jnp.sum((rob_hist[-1] - ref) ** 2)) / max(sig, 1e-12)
    return m_n, m_r


def main() -> None:
    n = 260
    t_steps = 10
    n_seeds = 10
    labels = [
        r"$\varepsilon$-principal minor",
        "entrywise sparse",
        "dense GOE noise",
    ]

    mse_naive = np.zeros((n_seeds, 3))
    mse_robust = np.zeros((n_seeds, 3))

    for s in range(n_seeds):
        k0 = jax.random.PRNGKey(1000 + s)
        kx, k1, k2, k3, kr1, kr2, kr3 = jax.random.split(k0, 7)
        x = goe_matrix(n, kx)

        y_pm, _ = principal_minor_corruption(x, k1, eps=0.05, block_strength=12.0)
        y_sp = entrywise_sparse_corruption(x, k2, p=0.012, strength=14.0)
        y_dn = dense_symmetric_gaussian_noise(x, k3, sigma=0.22)

        keys_rob = (kr1, kr2, kr3)
        for j, (y, eps_r) in enumerate(
            [
                (y_pm, 0.05),
                (y_sp, 0.05),
                (y_dn, 0.05),
            ]
        ):
            mn, mr = relative_mse_to_clean(y, x, keys_rob[j], eps_r, t_steps)
            mse_naive[s, j] = mn
            mse_robust[s, j] = mr

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    xpos = np.arange(3)
    w = 0.35
    ax.bar(
        xpos - w / 2,
        np.median(mse_naive, axis=0),
        width=w,
        label="naive AMP on $Y$",
        color="#c44e52",
        alpha=0.9,
    )
    ax.bar(
        xpos + w / 2,
        np.median(mse_robust, axis=0),
        width=w,
        label="robust pipeline (clean + clip)",
        color="#4c72b0",
        alpha=0.9,
    )
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("relative MSE to AMP on clean $X$ (median over seeds)")
    ax.set_yscale("log")
    ax.set_title(
        rf"Same $n={n}$, $T={t_steps}$ steps; three corruption mechanisms "
        "(methodological stress test)"
    )
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    root = Path(__file__).resolve().parents[1]
    out = root / "report" / "figures" / "08_alternative_corruption_mse.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
