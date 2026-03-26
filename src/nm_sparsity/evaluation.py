"""Evaluation utilities for sparsity methods."""

from __future__ import annotations

import torch


def measure_sparsity(mask: torch.Tensor) -> float:
    """Compute actual sparsity ratio (fraction of zeros)."""
    return 1.0 - mask.float().mean().item()


def compute_output_error(
    Y_dense: torch.Tensor,
    Y_sparse: torch.Tensor,
) -> dict[str, float]:
    """Compute relative output error from sparsification."""
    diff = Y_sparse - Y_dense
    mse = (diff ** 2).mean().item()
    rel = diff.norm() / Y_dense.norm().clamp(min=1e-8)
    return {"mse": mse, "relative_error": rel.item()}


def compute_performance_drop(
    original_acc: float,
    sparse_acc: float,
) -> float:
    """Compute relative performance drop (%)."""
    if original_acc == 0:
        return 0.0
    return (original_acc - sparse_acc) / original_acc * 100


def nm_pattern_info(n: int, m: int) -> dict:
    """Get info about an N:M sparsity pattern."""
    from math import comb
    density = n / m
    sparsity = 1 - density
    num_configs = comb(m, n)
    # Metadata bits per element
    metadata_bits = 0
    if m == 4:
        metadata_bits = 0.5  # 2 bits per 4 elements
    elif m == 8:
        metadata_bits = 0.375  # 3 bits per 8 elements
    elif m == 16:
        metadata_bits = 0.5  # 8 bits per 16 elements (approximate)
    elif m == 32:
        metadata_bits = 0.875  # 28 bits per 32 elements (approximate)

    return {
        "pattern": f"{n}:{m}",
        "density": density,
        "sparsity": sparsity,
        "num_configurations": num_configs,
        "metadata_bits_per_element": metadata_bits,
        "bandwidth_reduction": f"{1/density:.1f}x" if density > 0 else "inf",
    }
