# ── Collect all CUDA source files ────────────────────────────
file(GLOB_RECURSE KERNEL_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/**/*.cu"
)

file(GLOB_RECURSE BINDING_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/bindings/*.cpp"
)

# ── Build as pybind11 module ─────────────────────────────────
pybind11_add_module(_flash_kernels_C
    ${BINDING_SOURCES}
    ${KERNEL_SOURCES}
)

target_include_directories(_flash_kernels_C PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${TORCH_INCLUDE_DIRS}"
)

target_link_libraries(_flash_kernels_C PRIVATE
    "${TORCH_LIBRARIES}"
    CUDA::cudart
    CUDA::cublas
)

# Ensure .cu files are compiled with nvcc
set_source_files_properties(${KERNEL_SOURCES}
    PROPERTIES LANGUAGE CUDA
)

# Output the .so to python package directory
set_target_properties(_flash_kernels_C PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/flash_kernels"
)