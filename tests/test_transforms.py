"""Tests for error mitigation transformations (Section 2.3)."""
import torch
import pytest
from nm_sparsity.transforms import (
    dynamic_per_token_shift, static_per_token_shift,
    learn_per_token_shift, variance_correction,
    apply_var_correction, PerTokenShift, SparsePipeline,
)


class TestDynamicPTS:
    def test_zero_mean(self):
        X = torch.randn(4, 8)
        X_shifted, eta = dynamic_per_token_shift(X)
        # Each row should have approximately zero mean
        assert X_shifted.mean(dim=1).abs().max() < 1e-5

    def test_eta_shape(self):
        X = torch.randn(4, 8)
        _, eta = dynamic_per_token_shift(X)
        assert eta.shape == (4, 1)


class TestLearnPTS:
    def test_shape(self):
        data = [torch.randn(10, 8), torch.randn(20, 8)]
        eta = learn_per_token_shift(data)
        assert eta.shape == (1, 8)

    def test_approximates_mean(self):
        data = [torch.ones(10, 4) * 5.0]
        eta = learn_per_token_shift(data)
        assert torch.allclose(eta, torch.tensor([[5.0, 5.0, 5.0, 5.0]]))


class TestVarianceCorrection:
    def test_correction_factor(self):
        """Eq 5: ν = √(Var[X] / Var[X⊙M])."""
        X = torch.randn(100, 64)
        mask = torch.ones(100, 64, dtype=torch.bool)
        mask[:, 32:] = False  # 50% sparsity
        nu = variance_correction(X, mask)
        # Correction should be > 1 since masking reduces variance
        assert nu.item() > 1.0

    def test_full_mask_no_correction(self):
        X = torch.randn(50, 32)
        mask = torch.ones(50, 32, dtype=torch.bool)
        nu = variance_correction(X, mask)
        assert abs(nu.item() - 1.0) < 0.01

    def test_preserves_variance(self):
        """After VAR correction, output variance should be closer to original."""
        X = torch.randn(200, 64)
        mask = torch.ones(200, 64, dtype=torch.bool)
        mask[:, 32:] = False
        nu = variance_correction(X, mask)
        X_sparse = X * mask.float()
        X_corrected = apply_var_correction(X_sparse, nu)
        # Corrected variance should be closer to original
        var_orig = X.var().item()
        var_sparse = X_sparse.var().item()
        var_corrected = X_corrected.var().item()
        assert abs(var_corrected - var_orig) < abs(var_sparse - var_orig)


class TestPerTokenShift:
    def test_dynamic(self):
        pts = PerTokenShift(mode="dynamic")
        X = torch.randn(4, 8)
        X_shifted, eta = pts.shift(X)
        assert X_shifted.shape == X.shape

    def test_static_requires_eta(self):
        pts = PerTokenShift(mode="static")
        with pytest.raises(ValueError):
            pts.shift(torch.randn(4, 8))

    def test_static_with_eta(self):
        eta = torch.zeros(1, 8)
        pts = PerTokenShift(mode="static", eta=eta)
        X = torch.randn(4, 8)
        X_shifted, _ = pts.shift(X)
        assert torch.allclose(X_shifted, X)


class TestSparsePipeline:
    def test_basic_forward(self):
        pipe = SparsePipeline(criterion="act", n=2, m=4)
        X = torch.randn(4, 8)
        W = torch.randn(16, 8)
        Y = pipe.forward(X, W)
        assert Y.shape == (4, 16)

    def test_with_var(self):
        pipe = SparsePipeline(criterion="act", n=2, m=4, use_var=True)
        X = torch.randn(4, 8)
        W = torch.randn(16, 8)
        Y = pipe.forward(X, W)
        assert Y.shape == (4, 16)

    def test_with_shift_and_var(self):
        pipe = SparsePipeline(criterion="clact", n=4, m=8,
                             shift_mode="dynamic", use_var=True)
        X = torch.randn(4, 16)
        W = torch.randn(32, 16)
        Y = pipe.forward(X, W)
        assert Y.shape == (4, 32)

    def test_different_criteria(self):
        for crit in ["act", "wt", "clact", "amber"]:
            pipe = SparsePipeline(criterion=crit, n=2, m=4)
            X = torch.randn(2, 8)
            W = torch.randn(4, 8)
            Y = pipe.forward(X, W)
            assert Y.shape == (2, 4)
