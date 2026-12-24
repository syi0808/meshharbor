import tempfile

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# The source may be read-only, so everything that the build writes goes to another place.
scratch = tempfile.TemporaryDirectory()

setup(
    options={"build": {"build_base": scratch.name}, "egg_info": {"egg_base": scratch.name}},
    packages=["cumesh"],
    ext_modules=[
        CUDAExtension(
            name="cumesh._C",
            sources=[
                "src/atlas.cu",
                "src/clean_up.cu",
                "src/cumesh.cu",
                "src/connectivity.cu",
                "src/geometry.cu",
                "src/io.cu",
                "src/simplify.cu",
                "src/shared.cu",
                "src/ext.cpp",
            ],
            extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": ["-O3", "-std=c++17"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
