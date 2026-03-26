"""Tests for pruning criteria and mask generation."""
import torch
import pytest
from nm_sparsity.pruning import (
    score_act, score_wt, score_clact, score_amber_pruner,
    generate_nm_mask, generate_unstructured_mask, apply_mask, sparse_matmul,
)


class TestScoreACT:
    def test_shape(self):
        X = torch.randn(4, 16)
        assert score_act(X).shape == (4, 16)

    def test_non_negative(self):
        assert (score_act(torch.randn(4, 8)) >= 0).all()

    def test_values(self):
        X = torch.tensor([[1.0, -2.0, 3.0]])
        assert torch.allclose(score_act(X), torch.tensor([[1.0, 2.0, 3.0]]))


class TestScoreCLACT:
    def test_shape(self):
        X = torch.randn(8, 16)
        assert score_clact(X).shape == (8, 16)

    def test_non_negative(self):
        assert (score_clact(torch.randn(4, 8).abs() + 0.01) >= 0).all()

    def test_context_awareness(self):
        """Columns with higher energy should get higher scores."""
        X = torch.zeros(4, 8)
        X[:, 0] = 10.0  # High energy column
        X[:, 7] = 0.1   # Low energy column
        scores = score_clact(X)
        # Column 0 should have much higher total score than column 7
        assert scores[:, 0].sum() > scores[:, 7].sum()


class TestNMMask:
    def test_2_4_sparsity(self):
        scores = torch.randn(4, 16)
        mask = generate_nm_mask(scores, n=2, m=4)
        assert mask.shape == (4, 16)
        # Each block of 4 should have exactly 2 True
        for i in range(4):
            for b in range(4):
                block = mask[i, b*4:(b+1)*4]
                assert block.sum() == 2

    def test_4_8_sparsity(self):
        scores = torch.randn(2, 16)
        mask = generate_nm_mask(scores, n=4, m=8)
        for i in range(2):
            for b in range(2):
                assert mask[i, b*8:(b+1)*8].sum() == 4

    def test_8_16_sparsity(self):
        scores = torch.randn(2, 32)
        mask = generate_nm_mask(scores, n=8, m=16)
        for i in range(2):
            for b in range(2):
                assert mask[i, b*16:(b+1)*16].sum() == 8

    def test_16_32_sparsity(self):
        scores = torch.randn(1, 32)
        mask = generate_nm_mask(scores, n=16, m=32)
        assert mask[0].sum() == 16

    def test_top_n_selected(self):
        """Highest scores should be selected."""
        scores = torch.tensor([[10.0, 1.0, 2.0, 3.0]])
        mask = generate_nm_mask(scores, n=2, m=4)
        assert mask[0, 0]  # 10.0 should be selected
        assert mask[0, 3]  # 3.0 should be selected

    def test_indivisible_raises(self):
        with pytest.raises(AssertionError):
            generate_nm_mask(torch.randn(1, 5), n=2, m=4)


class TestUnstructuredMask:
    def test_sparsity_ratio(self):
        scores = torch.randn(100, 100)
        mask = generate_unstructured_mask(scores, sparsity=0.5)
        actual = 1.0 - mask.float().mean().item()
        assert abs(actual - 0.5) < 0.02


class TestSparseMatmul:
    def test_shape(self):
        X = torch.randn(4, 8)
        W = torch.randn(16, 8)
        mask = torch.ones(4, 8, dtype=torch.bool)
        Y = sparse_matmul(X, W, mask)
        assert Y.shape == (4, 16)

    def test_full_mask_equals_dense(self):
        X = torch.randn(2, 4)
        W = torch.randn(6, 4)
        mask = torch.ones(2, 4, dtype=torch.bool)
        Y_sparse = sparse_matmul(X, W, mask)
        Y_dense = X @ W.T
        assert torch.allclose(Y_sparse, Y_dense)

    def test_zero_mask_gives_zero(self):
        X = torch.randn(2, 4)
        W = torch.randn(6, 4)
        mask = torch.zeros(2, 4, dtype=torch.bool)
        Y = sparse_matmul(X, W, mask)
        assert torch.allclose(Y, torch.zeros(2, 6))
