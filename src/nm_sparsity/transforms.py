"""Error mitigation transformations (Section 2.3).

D-PTS:  Dynamic per-token shift (calibration-free)
S-PTS:  Static per-token shift (fixed η from calibration data)
L-PTS:  Learnable per-token shift (learned η)
VAR:    Variance correction ν = √(Var[X] / Var[X⊙M]) (Eq 5)
VAR+L-PTS: VAR scaling + learnable shift
R-Sparse: Sparse activations + low-rank weight approximation
"""

from __future__ import annotations

import torch


def dynamic_per_token_shift(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """D-PTS: Center activations per token.

    X̃ = X - η  where η = mean(X, dim=-1)

    No calibration required.

    Returns:
        (shifted_X, eta) where eta is the per-token mean.
    """
    eta = X.mean(dim=-1, keepdim=True)
    return X - eta, eta


def compensate_shift(
    Y_sparse: torch.Tensor,
    eta: torch.Tensor,
    W: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compensate for per-token shift in output.

    Y = ((X̃ ⊙ M) + η) W^T
    """
    return Y_sparse + eta @ W.T


def static_per_token_shift(
    X: torch.Tensor,
    eta: torch.Tensor,
) -> torch.Tensor:
    """S-PTS: Static per-token shift with fixed η from calibration.

    X̃ = X - η  where η is pre-computed from calibration data.
    """
    return X - eta


def learn_per_token_shift(
    calibration_data: list[torch.Tensor],
) -> torch.Tensor:
    """L-PTS: Learn per-channel shift from calibration data.

    η = mean across all calibration tokens per channel.

    Args:
        calibration_data: List of (seq_len, hidden) tensors.

    Returns:
        eta: (1, hidden) learned shift vector.
    """
    all_data = torch.cat(calibration_data, dim=0)  # (total_tokens, hidden)
    eta = all_data.mean(dim=0, keepdim=True)  # (1, hidden)
    return eta


def variance_correction(
    X: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """VAR: Variance correction after pruning (Eq 5).

    ν = √(Var[X] / Var[X ⊙ M])

    Scales pruned activations to preserve output variance.

    Args:
        X: (batch, hidden) original activations.
        mask: (batch, hidden) boolean sparsity mask.

    Returns:
        ν: scalar correction factor.
    """
    var_x = X.var().clamp(min=1e-12)
    X_masked = X * mask.float()
    var_masked = X_masked.var().clamp(min=1e-12)
    nu = torch.sqrt(var_x / var_masked)
    return nu


def apply_var_correction(
    X_sparse: torch.Tensor,
    nu: torch.Tensor,
) -> torch.Tensor:
    """Apply variance correction: Y_p = ν(X ⊙ M) W^T."""
    return nu * X_sparse


class PerTokenShift:
    """Unified per-token shift handler supporting D-PTS, S-PTS, L-PTS."""

    def __init__(self, mode: str = "dynamic", eta: torch.Tensor | None = None):
        """
        Args:
            mode: "dynamic" (D-PTS), "static" (S-PTS), or "learnable" (L-PTS).
            eta: Pre-computed shift for static/learnable modes.
        """
        assert mode in ("dynamic", "static", "learnable")
        self.mode = mode
        self.eta = eta

    def shift(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply per-token shift.

        Returns (shifted_X, eta_used).
        """
        if self.mode == "dynamic":
            return dynamic_per_token_shift(X)
        elif self.mode in ("static", "learnable"):
            if self.eta is None:
                raise ValueError(f"{self.mode} mode requires pre-computed eta")
            return X - self.eta, self.eta
        raise ValueError(f"Unknown mode: {self.mode}")


class SparsePipeline:
    """Complete sparsification pipeline combining pruning + transformation.

    Applies: shift → prune → variance correction → compensate → matmul.
    """

    def __init__(
        self,
        criterion: str = "act",
        n: int = 2,
        m: int = 4,
        shift_mode: str = "none",
        use_var: bool = False,
        eta: torch.Tensor | None = None,
    ):
        self.criterion = criterion
        self.n = n
        self.m = m
        self.shift_mode = shift_mode
        self.use_var = use_var
        self.shifter = PerTokenShift(shift_mode, eta) if shift_mode != "none" else None

    def forward(
        self,
        X: torch.Tensor,
        W: torch.Tensor,
    ) -> torch.Tensor:
        """Full sparse forward pass."""
        from nm_sparsity.pruning import (
            score_act, score_wt, score_clact, score_amber_pruner,
            generate_nm_mask, sparse_matmul, apply_mask,
        )

        # Step 1: Optional shift
        eta = None
        if self.shifter is not None:
            X, eta = self.shifter.shift(X)

        # Step 2: Score and mask
        if self.criterion == "act":
            scores = score_act(X)
        elif self.criterion == "wt":
            scores = score_wt(W, X)
        elif self.criterion == "clact":
            scores = score_clact(X)
        elif self.criterion == "amber":
            scores = score_amber_pruner(X, W)
        else:
            scores = score_act(X)

        mask = generate_nm_mask(scores, self.n, self.m)

        # Step 3: Optional variance correction
        X_sparse = apply_mask(X, mask)
        if self.use_var:
            nu = variance_correction(X, mask)
            X_sparse = apply_var_correction(X_sparse, nu)

        # Step 4: Matmul
        Y = X_sparse @ W.T

        # Step 5: Compensate shift
        # eta may be (batch,1) from D-PTS or (1,hidden) from S/L-PTS
        if eta is not None:
            if eta.shape[-1] == 1:
                # D-PTS: eta is per-token scalar mean → broadcast to all channels
                eta_full = eta.expand(-1, W.shape[1])  # (batch, hidden)
            else:
                eta_full = eta.expand(X_sparse.shape[0], -1)
            Y = Y + eta_full @ W.T

        return Y
