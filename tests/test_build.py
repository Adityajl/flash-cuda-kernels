"""Test that the CUDA extension compiles and loads correctly."""

import pytest


def test_import_extension():
    """Can we import the compiled module?"""
    from flash_kernels import _flash_kernels_C
    assert hasattr(_flash_kernels_C, "vector_add")


def test_import_package():
    """Can we import from the top-level package?"""
    from flash_kernels import vector_add
    assert callable(vector_add)


def test_cuda_available():
    """Is CUDA available? (Not a failure, but informational.)"""
    import torch
    print(f"\n  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Compute capability: "
              f"{torch.cuda.get_device_capability(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory
        print(f"  Total memory: {mem / 1e9:.1f} GB")