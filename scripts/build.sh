#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "══════════════════════════════════════════════════"
echo "  Building flash-kernels"
echo "══════════════════════════════════════════════════"

# Print environment info
echo ""
echo "  Python:    $(python3 --version)"
echo "  nvcc:      $(nvcc --version | tail -1)"
echo "  PyTorch:   $(python3 -c 'import torch; print(torch.__version__)')"
echo "  CUDA:      $(python3 -c 'import torch; print(torch.version.cuda)')"
echo ""

# Create build directory
BUILD_DIR="${PROJECT_ROOT}/build"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Configure
cmake "$PROJECT_ROOT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPYTHON_EXECUTABLE="$(which python3)"

# Build
cmake --build . -j"$(nproc)"

echo ""
echo "══════════════════════════════════════════════════"
echo "  Build complete!"
echo "  Running quick smoke test..."
echo "══════════════════════════════════════════════════"

cd "$PROJECT_ROOT"
python3 -c "
from flash_kernels import vector_add
import torch

a = torch.randn(1024, device='cuda')
b = torch.randn(1024, device='cuda')
c = vector_add(a, b)
expected = a + b
assert torch.allclose(c, expected, atol=1e-6)
print('  ✓ Smoke test passed!')
"

echo ""
echo "  Run tests:      pytest tests/ -v"
echo "  Run benchmarks:  python benchmarks/bench_vector_add.py"
echo "══════════════════════════════════════════════════"