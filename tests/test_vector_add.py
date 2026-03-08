"""
Correctness tests for the vector_add kernel.

This validates the ENTIRE pipeline:
  Python → pybind11 → C++ dispatch → CUDA kernel → result
"""

import pytest
import torch
from flash_kernels import vector_add


class TestVectorAddCorrectness:
    """Verify output matches torch.add exactly."""

    def test_basic(self, device):
        a = torch.randn(1024, device=device)
        b = torch.randn(1024, device=device)

        result = vector_add(a, b)
        expected = a + b

        assert torch.allclose(result, expected, atol=1e-6), \
            f"Max diff: {(result - expected).abs().max().item()}"

    def test_large(self, device):
        n = 10_000_000
        a = torch.randn(n, device=device)
        b = torch.randn(n, device=device)

        result = vector_add(a, b)
        expected = a + b

        assert torch.allclose(result, expected, atol=1e-6)

    def test_2d(self, device):
        a = torch.randn(512, 768, device=device)
        b = torch.randn(512, 768, device=device)

        result = vector_add(a, b)
        expected = a + b

        assert torch.allclose(result, expected, atol=1e-6)

    def test_fp16(self, device):
        a = torch.randn(4096, device=device, dtype=torch.float16)
        b = torch.randn(4096, device=device, dtype=torch.float16)

        result = vector_add(a, b)
        expected = a + b

        assert torch.allclose(result, expected, atol=1e-3)

    @pytest.mark.parametrize("n", [1, 7, 33, 127, 255, 256, 257, 1023])
    def test_non_aligned_sizes(self, device, n):
        """Kernels must handle sizes that aren't multiples of block size."""
        a = torch.randn(n, device=device)
        b = torch.randn(n, device=device)

        result = vector_add(a, b)
        expected = a + b

        assert torch.allclose(result, expected, atol=1e-6)

    def test_zeros(self, device):
        a = torch.zeros(1024, device=device)
        b = torch.zeros(1024, device=device)

        result = vector_add(a, b)
        assert (result == 0).all()

    def test_negative_values(self, device):
        a = torch.full((1024,), -1.0, device=device)
        b = torch.full((1024,), -2.0, device=device)

        result = vector_add(a, b)
        expected = torch.full((1024,), -3.0, device=device)

        assert torch.allclose(result, expected)


class TestVectorAddValidation:
    """Verify error handling works correctly."""

    def test_cpu_tensor_rejected(self):
        a = torch.randn(1024)  # CPU tensor
        b = torch.randn(1024)

        with pytest.raises(RuntimeError, match="CUDA"):
            vector_add(a, b)

    def test_shape_mismatch_rejected(self, device):
        a = torch.randn(1024, device=device)
        b = torch.randn(2048, device=device)

        with pytest.raises(RuntimeError, match="same shape"):
            vector_add(a, b)

    def test_dtype_mismatch_rejected(self, device):
        a = torch.randn(1024, device=device, dtype=torch.float32)
        b = torch.randn(1024, device=device, dtype=torch.float16)

        with pytest.raises(RuntimeError, match="same dtype"):
            vector_add(a, b)

    def test_empty_tensor(self, device):
        a = torch.empty(0, device=device)
        b = torch.empty(0, device=device)

        result = vector_add(a, b)
        assert result.numel() == 0