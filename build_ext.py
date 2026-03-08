import os
import torch
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
from setuptools import setup

ROOT = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(ROOT, "csrc")

sources = [
    os.path.join(CSRC, "bindings", "pybind_module.cpp"),
    os.path.join(CSRC, "kernels", "test_kernels", "vector_add.cu"),
    os.path.join(CSRC, "kernels", "fused", "layernorm.cu"),
    os.path.join(CSRC, "kernels", "fused", "gelu.cu"),
    os.path.join(CSRC, "kernels", "fused", "fused_residual_layernorm.cu"),
    os.path.join(CSRC, "kernels", "fused", "fused_bias_gelu.cu"),
    os.path.join(CSRC, "kernels", "fused", "softmax.cu"),
    os.path.join(CSRC, "kernels", "fused", "rope.cu"),
    os.path.join(CSRC, "kernels", "fused", "matmul.cu"),
    os.path.join(CSRC, "kernels", "fused", "cross_entropy.cu"),
    os.path.join(CSRC, "kernels", "attention", "flash_fwd.cu"),
]

include_dirs = [os.path.join(CSRC, "include")]

if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    gpu_arch = f"-gencode=arch=compute_{cc[0]}{cc[1]},code=sm_{cc[0]}{cc[1]}"
else:
    gpu_arch = "-gencode=arch=compute_75,code=sm_75"

print(f"Building for: {gpu_arch}")

setup(
    name="flash_kernels_cuda",
    ext_modules=[
        CUDAExtension(
            name="flash_kernels._flash_kernels_C",
            sources=sources,
            include_dirs=include_dirs,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3", "-std=c++17", gpu_arch,
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)