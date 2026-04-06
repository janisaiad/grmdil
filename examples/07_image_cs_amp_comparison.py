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
# ## Natural image, sparse DCT, AMP vs ISTA (compressed sensing)
#
# This notebook is **not** classical AWGN image denoising (BM3D / DnCNN). It is the
# standard **compressed sensing** pipeline: sparse coefficients $\theta$ in an
# orthonormal DCT basis, Gaussian measurements $y = A\theta + w$, reconstruction
# with **AMP** (Donoho–Maleki–Montanari) and **ISTA** as baseline. The Wigner AMP
# in `standard_amp` is a different algorithm; here we use **CS-AMP** from
# `grmdil.amp.compressed_sensing`.
#
# The test image is a **synthetic** smooth pattern (no extra downloads). Run time:
# ~1–3 minutes on CPU for $96\times 96$ ($n=9216$).

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import grmdil.amp  # noqa: F401 — silence JAX GPU probe log before jax import

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dctn, idctn

jax.config.update("jax_enable_x64", True)

from grmdil.amp.compressed_sensing import amp_cs, ista_cs, soft_threshold, soft_threshold_prime


def _psnr(x: np.ndarray, ref: np.ndarray, peak: float = 1.0) -> float:
    mse = float(np.mean((x - ref) ** 2))
    if mse <= 1e-16:
        return 99.0
    return 10.0 * np.log10((peak**2) / mse)


def main() -> None:
    rng = np.random.default_rng(7)
    h = w = 96
    n = h * w
    k = int(0.06 * n)
    # i.i.d. sparse coefficients in an orthonormal DCT basis (CS-AMP theory assumes
    # separable priors / i.i.d. structure; truncating a single natural image's DCT
    # gives a fixed, highly structured pattern and can destabilize AMP at finite n).
    theta_sparse = np.zeros(n, dtype=np.float64)
    sup = rng.choice(n, size=k, replace=False)
    theta_sparse[sup] = rng.standard_normal(k)
    target_img = idctn(theta_sparse.reshape(h, w), norm="ortho", type=2)
    target_img = target_img - target_img.min()
    target_img = target_img / (target_img.max() + 1e-12)

    m = int(0.36 * n)
    delta = m / n
    a = rng.standard_normal((m, n)) / np.sqrt(m)
    sigma = 0.08 * float(np.linalg.norm(a @ theta_sparse) / np.sqrt(m))
    y = a @ theta_sparse + sigma * rng.standard_normal(m)

    a_j = jnp.asarray(a)
    y_j = jnp.asarray(y)
    lam = float(0.12 * np.median(np.abs(a.T @ y)))
    t_steps = 100

    eta = lambda r: soft_threshold(r, lam)
    etap = lambda r: soft_threshold_prime(r, lam)
    hist_amp = amp_cs(a_j, y_j, eta, etap, t_steps=t_steps)
    lip = float(jnp.linalg.norm(a_j, ord=2) ** 2)
    hist_ista = ista_cs(a_j, y_j, eta, t_steps=t_steps, step=0.9 / lip)

    psnr_amp: list[float] = []
    psnr_ista: list[float] = []
    for x_hat in hist_amp:
        th = np.asarray(x_hat.reshape(h, w))
        rec = idctn(th, norm="ortho", type=2)
        rec = np.clip(rec, 0.0, 1.0)
        psnr_amp.append(_psnr(rec, target_img))
    for x_hat in hist_ista:
        th = np.asarray(x_hat.reshape(h, w))
        rec = idctn(th, norm="ortho", type=2)
        rec = np.clip(rec, 0.0, 1.0)
        psnr_ista.append(_psnr(rec, target_img))

    th_amp = np.asarray(hist_amp[-1].reshape(h, w))
    th_ista = np.asarray(hist_ista[-1].reshape(h, w))
    rec_amp = np.clip(idctn(th_amp, norm="ortho", type=2), 0.0, 1.0)
    rec_ista = np.clip(idctn(th_ista, norm="ortho", type=2), 0.0, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0))
    axes[0, 0].imshow(theta_sparse.reshape(h, w), cmap="coolwarm")
    axes[0, 0].set_title(r"Ground-truth $\theta$ (sparse DCT coeffs)")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(target_img, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Ground-truth image = IDCT$(\theta)$")
    axes[0, 1].axis("off")
    axes[0, 2].imshow(np.abs(theta_sparse.reshape(h, w)), cmap="magma")
    axes[0, 2].set_title(r"$|\theta|$ (only $k$ nonzero)")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(rec_amp, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title(f"AMP–CS reconstruction\nPSNR={psnr_amp[-1]:.2f} dB")
    axes[1, 0].axis("off")
    axes[1, 1].imshow(rec_ista, cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title(f"ISTA reconstruction\nPSNR={psnr_ista[-1]:.2f} dB")
    axes[1, 1].axis("off")
    ax = axes[1, 2]
    t_axis = np.arange(len(psnr_amp))
    ax.plot(t_axis, psnr_amp, label="AMP–CS", linewidth=2)
    ax.plot(t_axis, psnr_ista, label="ISTA", linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("PSNR vs sparse-DCT target (dB)")
    ax.set_title(f"Measurements $m={m}$, $n={n}$, $\\delta=m/n={delta:.3f}$")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    root = Path(__file__).resolve().parents[1]
    out = root / "report" / "figures" / "07_image_cs_amp_comparison.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight")
    print("saved", out)
    print("final PSNR AMP", psnr_amp[-1], "ISTA", psnr_ista[-1])


if __name__ == "__main__":
    main()
