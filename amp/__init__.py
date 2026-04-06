"""AMP algorithms: standard symmetric, robust (arXiv:2411.02764v1), non-symmetric (v7), and CS-AMP."""

from .jax_logging import silence_xla_gpu_probe_warning

silence_xla_gpu_probe_warning()

from .compressed_sensing import (
    amp_cs,
    ista_cs,
    soft_threshold,
    soft_threshold_prime,
)
from .nonsymmetric import (
    amp_nonsymmetric,
    amp_w_nonsymmetric,
    amp_z_nonsymmetric,
    density_evolution_homogeneous,
    variance_trajectory,
)
from .nonsymmetric_synthetic import (
    block_correlated_model,
    circulant_adjacency,
    compute_V,
    d_regular_model,
    form_matrix,
    t_correlated_gaussian,
)
from .principal_minor import (
    clip_coordinate,
    cutoff_eps,
    expected_op_norm_goe,
    op_norm_symmetric,
    robust_amp,
    run_robust_amp_principal_minor,
    spectral_cleaning,
    spectral_threshold_k,
)
from .standard import (
    power_iteration,
    standard_amp,
    state_evolution_identity,
)
from .synthetic import (
    dense_symmetric_gaussian_noise,
    entrywise_sparse_corruption,
    goe_matrix,
    laplace_wigner,
    principal_minor_corruption,
)

__all__ = [
    "amp_cs",
    "ista_cs",
    "soft_threshold",
    "soft_threshold_prime",
    "amp_nonsymmetric",
    "amp_w_nonsymmetric",
    "amp_z_nonsymmetric",
    "block_correlated_model",
    "circulant_adjacency",
    "clip_coordinate",
    "compute_V",
    "cutoff_eps",
    "d_regular_model",
    "dense_symmetric_gaussian_noise",
    "density_evolution_homogeneous",
    "entrywise_sparse_corruption",
    "expected_op_norm_goe",
    "form_matrix",
    "goe_matrix",
    "laplace_wigner",
    "op_norm_symmetric",
    "power_iteration",
    "principal_minor_corruption",
    "robust_amp",
    "run_robust_amp_principal_minor",
    "spectral_cleaning",
    "spectral_threshold_k",
    "standard_amp",
    "state_evolution_identity",
    "t_correlated_gaussian",
    "variance_trajectory",
]
