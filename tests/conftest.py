"""Shared pytest fixtures for all tests."""

import pytest
import torch


@pytest.fixture
def device():
    """Return CUDA device, skip if unavailable."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


@pytest.fixture
def dtype_fp32():
    return torch.float32


@pytest.fixture
def dtype_fp16():
    return torch.float16


@pytest.fixture
def dtype_bf16():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 not supported on this GPU")
    return torch.bfloat16


@pytest.fixture(params=["small", "medium", "large"])
def tensor_size(request):
    """Parameterized tensor sizes for stress testing."""
    sizes = {
        "small": 128,
        "medium": 65536,
        "large": 16_777_216,  # 16M elements
    }
    return sizes[request.param]