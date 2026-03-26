"""Tests for evaluation utilities."""
import torch
import pytest
from nm_sparsity.evaluation import measure_sparsity, compute_output_error, nm_pattern_info


class TestMeasureSparsity:
    def test_full_mask(self):
        mask = torch.ones(4, 8, dtype=torch.bool)
        assert measure_sparsity(mask) == 0.0

    def test_empty_mask(self):
        mask = torch.zeros(4, 8, dtype=torch.bool)
        assert measure_sparsity(mask) == 1.0

    def test_half(self):
        mask = torch.zeros(1, 4, dtype=torch.bool)
        mask[0, :2] = True
        assert abs(measure_sparsity(mask) - 0.5) < 1e-6


class TestOutputError:
    def test_identical(self):
        Y = torch.randn(4, 8)
        result = compute_output_error(Y, Y)
        assert result["mse"] < 1e-12

    def test_different(self):
        result = compute_output_error(torch.zeros(2, 4), torch.ones(2, 4))
        assert result["mse"] == 1.0


class TestPatternInfo:
    def test_2_4(self):
        info = nm_pattern_info(2, 4)
        assert info["density"] == 0.5
        assert info["sparsity"] == 0.5
        assert info["num_configurations"] == 6

    def test_4_8(self):
        info = nm_pattern_info(4, 8)
        assert info["density"] == 0.5
        assert info["num_configurations"] == 70

    def test_8_16(self):
        info = nm_pattern_info(8, 16)
        assert info["density"] == 0.5
        assert info["num_configurations"] == 12870

    def test_16_32(self):
        info = nm_pattern_info(16, 32)
        assert info["density"] == 0.5
