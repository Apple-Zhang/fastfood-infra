import os

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


CXX_FLAGS = ["/O2", "/std:c++17"] if os.name == "nt" else ["-O3", "-std=c++17"]
CUDA_FLAGS = [
    "-O3",
    "-std=c++17",
    "-lineinfo",
    "-gencode",
    "arch=compute_86,code=sm_86",
    "-gencode",
    "arch=compute_89,code=sm_89",
]

setup(
    name="fastfood-infra",
    version="0.1.0",
    description="Fused Fastfood random features for RTX 3090 and RTX 4090",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="fastfood._C",
            sources=[
                "csrc/binding.cpp",
                "csrc/fastfood_fwht.cu",
                "csrc/fastfood_transform.cu",
                "csrc/fastfood_reduce.cu",
                "csrc/fastfood_apply.cu",
            ],
            extra_compile_args={"cxx": CXX_FLAGS, "nvcc": CUDA_FLAGS},
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    python_requires=">=3.10",
    install_requires=["torch>=2.0"],
)
