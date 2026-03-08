#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "Cleaning build artifacts..."

rm -rf "$PROJECT_ROOT/build"
rm -rf "$PROJECT_ROOT/python/flash_kernels/_flash_kernels_C"*.so
rm -rf "$PROJECT_ROOT/python/*.egg-info"

find "$PROJECT_ROOT" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

echo "Clean complete."