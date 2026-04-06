"""JAX logging helpers (no dependency on jax)."""

from __future__ import annotations

import logging


def silence_xla_gpu_probe_warning() -> None:
    """Drop the \"NVIDIA GPU may be present... CUDA-enabled jaxlib is not installed\" INFO/WARNING.

    Call this before the first ``import jax`` in the process. When you only have the CPU
    ``jaxlib`` wheel but the machine exposes CUDA devices, JAX probes the GPU and logs that
    message; forcing CPU with ``JAX_PLATFORMS=cpu`` is an alternative.
    """
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.ERROR)
