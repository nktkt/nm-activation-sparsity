"""Pruning criteria and N:M mask generation (Section 2.1-2.2).

Pruning criteria:
  ACT:  S_ACT(X_ij) = |X_ij|                                       (magnitude)
  WT:   S_WT(W_ij) = |W_ij|                                        (weight magnitude)
  CLACT: S_CLACT(X_ij) = |X_ij|/√(Σ_k X²_ik) · √(Σ_p X²_pj)     (Eq 4)
  Amber-Pruner: S = |X_ij| · L(W̃_{:,j})                            (weight-informed)

Masking (Eq 2):
  M_ij = 1{S(X_ij) >= t}

N:M sparsity patterns: 2:4, 4:8, 8:16, 16:32
  Keep top-N elements per block of M.
"""

from __future__ import annotations

import torch


def score_act(X: torch.Tensor) -> torch.Tensor:
    """ACT: Activation magnitude. S(X_ij) = |X_ij|."""
    return X.abs()


def score_wt(W: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """WT: Weight magnitude. Expand W scores to match X shape.

    For each activation X_ij, the score is |W_ij| (column j's importance).
    """
    # W: (out, in), X: (batch*seq, in) → score by column norms of W
    col_scores = W.abs().sum(dim=0)  # (in,)
    return col_scores.unsqueeze(0).expand_as(X)


def score_clact(X: torch.Tensor) -> torch.Tensor:
    """CLACT: Cosine-Loss-inspired ACTivation score (Eq 4).

    S_CLACT(X_ij) = |X_ij| / √(Σ_k X²_ik) · √(Σ_p X²_pj)

    Row energy normalizes for token magnitude.
    Column energy captures context-awareness across sequence.
    """
    row_energy = torch.sqrt((X ** 2).sum(dim=1, keepdim=True).clamp(min=1e-12))  # (batch, 1)
    col_energy = torch.sqrt((X ** 2).sum(dim=0, keepdim=True).clamp(min=1e-12))  # (1, hidden)
    normalized = X.abs() / row_energy
    return normalized * col_energy


def score_amber_pruner(
    X: torch.Tensor,
    W: torch.Tensor,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
) -> torch.Tensor:
    """Amber-Pruner: Weight-informed activation scoring.

    1. Remove weight outliers outside [low_pct, high_pct] percentiles
    2. Standardize remaining weights
    3. Score = |X_ij| · L(W̃_{:,j})  where L is channel-wise ℓ₂ norm
    """
    # Clip weight outliers
    low = torch.quantile(W.flatten().float(), low_pct / 100)
    high = torch.quantile(W.flatten().float(), high_pct / 100)
    W_clipped = W.clone()
    W_clipped[(W < low) | (W > high)] = 0

    # Standardize
    mean = W_clipped.mean()
    std = W_clipped.std().clamp(min=1e-12)
    W_std = (W_clipped - mean) / std

    # Channel-wise L2 norm
    channel_norms = W_std.norm(dim=0)  # (in,)

    return X.abs() * channel_norms.unsqueeze(0)


def generate_unstructured_mask(
    scores: torch.Tensor,
    sparsity: float,
) -> torch.Tensor:
    """Generate unstructured sparsity mask (Eq 2).

    Keep top (1-sparsity) fraction of elements.
    """
    k = max(1, int(scores.numel() * (1 - sparsity)))
    threshold = scores.flatten().topk(k).values[-1]
    return scores >= threshold


def generate_nm_mask(
    scores: torch.Tensor,
    n: int,
    m: int,
) -> torch.Tensor:
    """Generate N:M semi-structured sparsity mask.

    Partition each row into non-overlapping blocks of size M.
    Keep top-N elements per block.

    Common patterns: 2:4, 4:8, 8:16, 16:32
    """
    batch, hidden = scores.shape
    assert hidden % m == 0, f"Hidden dim {hidden} not divisible by M={m}"

    mask = torch.zeros_like(scores, dtype=torch.bool)

    # Process each block of size M
    num_blocks = hidden // m
    scores_reshaped = scores.view(batch, num_blocks, m)
    _, topk_indices = scores_reshaped.topk(n, dim=2)

    # Create mask from topk indices
    mask_reshaped = torch.zeros_like(scores_reshaped, dtype=torch.bool)
    mask_reshaped.scatter_(2, topk_indices, True)
    mask = mask_reshaped.view(batch, hidden)

    return mask


def apply_mask(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply sparsity mask: Y_p = X ⊙ M (Eq 3 first part)."""
    return X * mask.float()


def sparse_matmul(
    X: torch.Tensor,
    W: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Sparse matrix multiplication: Y_p = (X ⊙ M) W^T (Eq 3)."""
    X_sparse = apply_mask(X, mask)
    return X_sparse @ W.T
