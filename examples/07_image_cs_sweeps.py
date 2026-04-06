from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import grmdil.amp  # noqa: F401

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import dctn, idctn

from grmdil.amp.compressed_sensing import amp_cs, ista_cs, soft_threshold, soft_threshold_prime

jax.config.update("jax_enable_x64", True)


def psnr(x: np.ndarray, ref: np.ndarray, peak: float = 1.0) -> float:
    mse = float(np.mean((x - ref) ** 2))
    if mse <= 1e-16:
        return 99.0
    return 10.0 * np.log10((peak**2) / mse)


def theta_nmse(x_hat: np.ndarray, theta_ref: np.ndarray) -> float:
    denom = float(np.sum(theta_ref**2))
    return float(np.sum((x_hat - theta_ref) ** 2)) / max(denom, 1e-12)


def build_problem(
    seed: int,
    side: int,
    sparsity_frac: float,
    delta: float,
    noise_level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = side * side
    k = max(1, int(sparsity_frac * n))
    theta = np.zeros(n, dtype=np.float64)
    support = rng.choice(n, size=k, replace=False)
    theta[support] = rng.standard_normal(k)
    img = idctn(theta.reshape(side, side), norm="ortho", type=2)
    img = img - img.min()
    img = img / (img.max() + 1e-12)
    m = max(4, int(delta * n))
    a = rng.standard_normal((m, n)) / np.sqrt(m)
    sigma = noise_level * float(np.linalg.norm(a @ theta) / np.sqrt(m))
    y = a @ theta + sigma * rng.standard_normal(m)
    return theta, img, a, y


def run_case(
    seed: int,
    side: int,
    sparsity_frac: float,
    delta: float,
    noise_level: float,
    lam_scale: float,
    t_steps: int,
) -> dict[str, float | np.ndarray]:
    theta, img, a, y = build_problem(seed, side, sparsity_frac, delta, noise_level)
    a_j = jnp.asarray(a)
    y_j = jnp.asarray(y)
    lam0 = float(np.median(np.abs(a.T @ y)))
    lam = lam_scale * lam0
    eta = lambda r: soft_threshold(r, lam)
    etap = lambda r: soft_threshold_prime(r, lam)
    hist_amp = amp_cs(a_j, y_j, eta, etap, t_steps=t_steps)
    lip = float(jnp.linalg.norm(a_j, ord=2) ** 2)
    hist_ista = ista_cs(a_j, y_j, eta, t_steps=t_steps, step=0.9 / lip)

    psnr_amp: list[float] = []
    psnr_ista: list[float] = []
    nmse_amp: list[float] = []
    nmse_ista: list[float] = []

    for x_hat in hist_amp:
        theta_hat = np.asarray(x_hat)
        rec = np.clip(idctn(theta_hat.reshape(side, side), norm="ortho", type=2), 0.0, 1.0)
        psnr_amp.append(psnr(rec, img))
        nmse_amp.append(theta_nmse(theta_hat, theta))
    for x_hat in hist_ista:
        theta_hat = np.asarray(x_hat)
        rec = np.clip(idctn(theta_hat.reshape(side, side), norm="ortho", type=2), 0.0, 1.0)
        psnr_ista.append(psnr(rec, img))
        nmse_ista.append(theta_nmse(theta_hat, theta))

    return {
        "psnr_amp_final": psnr_amp[-1],
        "psnr_ista_final": psnr_ista[-1],
        "psnr_amp_best": float(np.max(psnr_amp)),
        "psnr_ista_best": float(np.max(psnr_ista)),
        "nmse_amp_final": nmse_amp[-1],
        "nmse_ista_final": nmse_ista[-1],
        "psnr_amp_curve": np.asarray(psnr_amp),
        "psnr_ista_curve": np.asarray(psnr_ista),
    }


def aggregate_sweep(
    values: list[float],
    make_params,
    seeds: list[int],
) -> dict[str, np.ndarray]:
    amp_psnr_final = []
    ista_psnr_final = []
    amp_psnr_best = []
    ista_psnr_best = []
    amp_nmse_final = []
    ista_nmse_final = []
    for value in values:
        cur_amp_psnr_final = []
        cur_ista_psnr_final = []
        cur_amp_psnr_best = []
        cur_ista_psnr_best = []
        cur_amp_nmse_final = []
        cur_ista_nmse_final = []
        for seed in seeds:
            params = make_params(value, seed)
            result = run_case(**params)
            cur_amp_psnr_final.append(result["psnr_amp_final"])
            cur_ista_psnr_final.append(result["psnr_ista_final"])
            cur_amp_psnr_best.append(result["psnr_amp_best"])
            cur_ista_psnr_best.append(result["psnr_ista_best"])
            cur_amp_nmse_final.append(result["nmse_amp_final"])
            cur_ista_nmse_final.append(result["nmse_ista_final"])
        amp_psnr_final.append([np.mean(cur_amp_psnr_final), np.std(cur_amp_psnr_final)])
        ista_psnr_final.append([np.mean(cur_ista_psnr_final), np.std(cur_ista_psnr_final)])
        amp_psnr_best.append([np.mean(cur_amp_psnr_best), np.std(cur_amp_psnr_best)])
        ista_psnr_best.append([np.mean(cur_ista_psnr_best), np.std(cur_ista_psnr_best)])
        amp_nmse_final.append([np.mean(cur_amp_nmse_final), np.std(cur_amp_nmse_final)])
        ista_nmse_final.append([np.mean(cur_ista_nmse_final), np.std(cur_ista_nmse_final)])
    return {
        "amp_psnr_final": np.asarray(amp_psnr_final),
        "ista_psnr_final": np.asarray(ista_psnr_final),
        "amp_psnr_best": np.asarray(amp_psnr_best),
        "ista_psnr_best": np.asarray(ista_psnr_best),
        "amp_nmse_final": np.asarray(amp_nmse_final),
        "ista_nmse_final": np.asarray(ista_nmse_final),
    }


def plot_band(ax, x, stats: np.ndarray, label: str, color: str, linestyle: str = "-") -> None:
    mean = stats[:, 0]
    std = stats[:, 1]
    ax.plot(x, mean, linestyle=linestyle, color=color, linewidth=2, label=label)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)


def main() -> None:
    side = 32
    t_steps = 25
    noise_level = 0.05
    seeds = [11]

    delta_values = [0.22, 0.40, 0.62]
    sparsity_values = [0.03, 0.06, 0.10]
    lam_scales = [0.06, 0.12, 0.24]

    delta_stats = aggregate_sweep(
        delta_values,
        lambda value, seed: {
            "seed": seed,
            "side": side,
            "sparsity_frac": 0.06,
            "delta": value,
            "noise_level": noise_level,
            "lam_scale": 0.12,
            "t_steps": t_steps,
        },
        seeds,
    )
    sparsity_stats = aggregate_sweep(
        sparsity_values,
        lambda value, seed: {
            "seed": seed,
            "side": side,
            "sparsity_frac": value,
            "delta": 0.40,
            "noise_level": noise_level,
            "lam_scale": 0.12,
            "t_steps": t_steps,
        },
        seeds,
    )
    lam_stats = aggregate_sweep(
        lam_scales,
        lambda value, seed: {
            "seed": seed,
            "side": side,
            "sparsity_frac": 0.06,
            "delta": 0.40,
            "noise_level": noise_level,
            "lam_scale": value,
            "t_steps": t_steps,
        },
        seeds,
    )

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.3))

    plot_band(axes[0, 0], delta_values, delta_stats["amp_psnr_final"], "AMP final", "#1f77b4")
    plot_band(axes[0, 0], delta_values, delta_stats["ista_psnr_final"], "ISTA final", "#d62728")
    plot_band(axes[0, 0], delta_values, delta_stats["amp_psnr_best"], "AMP best", "#1f77b4", "--")
    plot_band(axes[0, 0], delta_values, delta_stats["ista_psnr_best"], "ISTA best", "#d62728", "--")
    axes[0, 0].set_title("Measurement ratio sweep")
    axes[0, 0].set_xlabel(r"$\delta = m/n$")
    axes[0, 0].set_ylabel("PSNR (dB)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    plot_band(axes[0, 1], sparsity_values, sparsity_stats["amp_psnr_final"], "AMP final", "#1f77b4")
    plot_band(axes[0, 1], sparsity_values, sparsity_stats["ista_psnr_final"], "ISTA final", "#d62728")
    plot_band(axes[0, 1], sparsity_values, sparsity_stats["amp_psnr_best"], "AMP best", "#1f77b4", "--")
    plot_band(axes[0, 1], sparsity_values, sparsity_stats["ista_psnr_best"], "ISTA best", "#d62728", "--")
    axes[0, 1].set_title("Coefficient sparsity sweep")
    axes[0, 1].set_xlabel(r"$k/n$")
    axes[0, 1].set_ylabel("PSNR (dB)")
    axes[0, 1].grid(True, alpha=0.3)

    plot_band(axes[0, 2], lam_scales, lam_stats["amp_psnr_final"], "AMP final", "#1f77b4")
    plot_band(axes[0, 2], lam_scales, lam_stats["ista_psnr_final"], "ISTA final", "#d62728")
    plot_band(axes[0, 2], lam_scales, lam_stats["amp_psnr_best"], "AMP best", "#1f77b4", "--")
    plot_band(axes[0, 2], lam_scales, lam_stats["ista_psnr_best"], "ISTA best", "#d62728", "--")
    axes[0, 2].set_title("Threshold scale sweep")
    axes[0, 2].set_xlabel(r"$\lambda / \mathrm{median}(|A^\top y|)$")
    axes[0, 2].set_ylabel("PSNR (dB)")
    axes[0, 2].grid(True, alpha=0.3)

    plot_band(axes[1, 0], delta_values, delta_stats["amp_nmse_final"], "AMP", "#1f77b4")
    plot_band(axes[1, 0], delta_values, delta_stats["ista_nmse_final"], "ISTA", "#d62728")
    axes[1, 0].set_title("Final coefficient error")
    axes[1, 0].set_xlabel(r"$\delta = m/n$")
    axes[1, 0].set_ylabel(r"NMSE on $\theta$")
    axes[1, 0].set_yscale("log")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8)

    plot_band(axes[1, 1], sparsity_values, sparsity_stats["amp_nmse_final"], "AMP", "#1f77b4")
    plot_band(axes[1, 1], sparsity_values, sparsity_stats["ista_nmse_final"], "ISTA", "#d62728")
    axes[1, 1].set_title("Final coefficient error")
    axes[1, 1].set_xlabel(r"$k/n$")
    axes[1, 1].set_ylabel(r"NMSE on $\theta$")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(True, alpha=0.3)

    plot_band(axes[1, 2], lam_scales, lam_stats["amp_nmse_final"], "AMP", "#1f77b4")
    plot_band(axes[1, 2], lam_scales, lam_stats["ista_nmse_final"], "ISTA", "#d62728")
    axes[1, 2].set_title("Final coefficient error")
    axes[1, 2].set_xlabel(r"$\lambda / \mathrm{median}(|A^\top y|)$")
    axes[1, 2].set_ylabel(r"NMSE on $\theta$")
    axes[1, 2].set_yscale("log")
    axes[1, 2].grid(True, alpha=0.3)

    fig.suptitle(
        f"Synthetic sparse-DCT compressed sensing sweeps (side={side}, steps={t_steps}, noise={noise_level}, {len(seeds)} seeds)",
        y=1.01,
    )
    plt.tight_layout()

    root = Path(__file__).resolve().parents[1]
    out_summary = root / "report" / "figures" / "07_image_cs_sweeps_summary.pdf"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_summary, bbox_inches="tight")

    fig2, axes2 = plt.subplots(1, 3, figsize=(14.8, 4.0))
    regimes = [
        ("easy delta", {"seed": 31, "side": side, "sparsity_frac": 0.06, "delta": 0.62, "noise_level": noise_level, "lam_scale": 0.12, "t_steps": t_steps}),
        ("baseline", {"seed": 37, "side": side, "sparsity_frac": 0.06, "delta": 0.40, "noise_level": noise_level, "lam_scale": 0.12, "t_steps": t_steps}),
        ("hard sparse", {"seed": 41, "side": side, "sparsity_frac": 0.10, "delta": 0.40, "noise_level": noise_level, "lam_scale": 0.12, "t_steps": t_steps}),
    ]
    for ax, (title, params) in zip(axes2, regimes):
        result = run_case(**params)
        ax.plot(result["psnr_amp_curve"], label="AMP", linewidth=2)
        ax.plot(result["psnr_ista_curve"], label="ISTA", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("PSNR (dB)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    out_conv = root / "report" / "figures" / "07_image_cs_convergence_regimes.pdf"
    plt.savefig(out_conv, bbox_inches="tight")

    print("saved", out_summary)
    print("saved", out_conv)
    print("delta final PSNR AMP", delta_stats["amp_psnr_final"][:, 0])
    print("delta final PSNR ISTA", delta_stats["ista_psnr_final"][:, 0])
    print("sparsity final PSNR AMP", sparsity_stats["amp_psnr_final"][:, 0])
    print("sparsity final PSNR ISTA", sparsity_stats["ista_psnr_final"][:, 0])
    print("lambda final PSNR AMP", lam_stats["amp_psnr_final"][:, 0])
    print("lambda final PSNR ISTA", lam_stats["ista_psnr_final"][:, 0])


if __name__ == "__main__":
    main()
