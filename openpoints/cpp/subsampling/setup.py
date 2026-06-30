'''from distutils.core import setup, Extension
import numpy.distutils.misc_util

# Adding OpenCV to project
# ************************

# Adding sources of the project
# *****************************

m_name = "grid_subsampling"

SOURCES = ["cpp_utils/cloud/cloud.cpp",
           "grid_subsampling/grid_subsampling.cpp",
           "wrapper.cpp"]

module = Extension(m_name,
                   sources=SOURCES,
                   extra_compile_args=['-std=c++11',
                                       '-D_GLIBCXX_USE_CXX11_ABI=0'])

setup(ext_modules=[module], include_dirs=numpy.distutils.misc_util.get_numpy_include_dirs())

'''
from distutils.core import setup, Extension
import numpy
import platform

m_name = "grid_subsampling"
SOURCES = [
    "cpp_utils/cloud/cloud.cpp",
    "grid_subsampling/grid_subsampling.cpp",
    "wrapper.cpp"
]

# 移除无效的/std:c++11，仅保留ABI定义（Windows无需额外C++标准选项）
extra_compile_args = []
if platform.system() == "Windows":
    extra_compile_args = ["/D_GLIBCXX_USE_CXX11_ABI=0"]
else:
    extra_compile_args = ["-std=c++11", "-D_GLIBCXX_USE_CXX11_ABI=0"]

module = Extension(
    m_name,
    sources=SOURCES,
    extra_compile_args=extra_compile_args
)

setup(
    ext_modules=[module],
    include_dirs=[numpy.get_include()]
)