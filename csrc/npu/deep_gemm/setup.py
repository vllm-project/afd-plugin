# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Build the Ascend asynchronous MegaMoE C++ bindings."""

import os
from importlib.util import find_spec
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ROOT = Path(__file__).resolve().parent
ASCEND = Path(os.environ["ASCEND_HOME_PATH"])
TORCH_NPU = Path(find_spec("torch_npu").origin).parent

setup(
    name="afd-deep-gemm",
    version="0.1.6+afd.fd5d22d",
    packages=["afd_deep_gemm", "afd_deep_gemm.mega"],
    package_data={
        "afd_deep_gemm": ["include/deep_gemm/*.hpp", "include/deep_gemm/*/*.hpp"]
    },
    license_files=["LICENSE", "third-party/deep-jit/LICENSE"],
    ext_modules=[
        CppExtension(
            "afd_deep_gemm._C",
            ["csrc/python_api.cpp"],
            include_dirs=[
                str(p)
                for p in (
                    ASCEND / "include",
                    TORCH_NPU / "include",
                    TORCH_NPU / "include/third_party/acl/inc",
                    ROOT / "afd_deep_gemm/include",
                    ROOT / "third-party/deep-jit/include",
                )
            ],
            libraries=[
                "ascendcl",
                "hccl_fwk",
                "hccl",
                "hcomm",
                "torch_npu",
                "opapi",
                "dl",
            ],
            library_dirs=[str(ASCEND / "lib64"), str(TORCH_NPU / "lib")],
            extra_compile_args=[
                "-std=c++20",
                "-O3",
                "-g1",
                "-fvisibility=hidden",
                "-fno-gnu-unique",
                "-DFMT_HEADER_ONLY",
                "-Wno-psabi",
                "-Wno-deprecated-declarations",
            ],
            extra_link_args=["-Wl,-Bsymbolic-functions"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
