# Installation

## Default Python installation

In a Python 3.10 or later environment, install the package from PyPI. Pip installs NumPy and SciPy, including the HiGHS solver used by the Python LP methods.

```bash
python -m pip install analog-ecc-heights
```

## Install optional native backends

Run native build commands from a checkout, in the directory containing `pyproject.toml`.

```bash
git clone https://github.com/EricYJA/Analog-ECC-height-profile-methods.git
cd Analog-ECC-height-profile-methods
```

All native builds require a C++17 compiler, CMake 3.18 or later, and Python development headers. Choose the backends you need in one build.

| Backend | Additional requirements | CMake option |
| --- | --- | --- |
| `cpp` | Eigen headers and OpenMP | `BUILD_CPP_COMB=ON` (default for native builds) |
| `cpp-glpk` | Eigen and GLPK development headers, GLPK library | `USE_GLPK=ON` |
| `cpp-highs` | Eigen and HiGHS development headers, HiGHS library, OpenMP | `USE_HIGHS=ON` |
| `cuda` | CUDA Toolkit with nvcc, CUB headers and CUDA runtime, compatible NVIDIA GPU and driver | `BUILD_CUDA_COMB=ON` |

To build the C++ combinatorial backend, run the following command.

```bash
python -m pip install . -Cwheel.cmake=true
```

Append `-Ccmake.define.USE_GLPK=ON` or `-Ccmake.define.USE_HIGHS=ON` to include an LP solver. For an LP-only build, also append `-Ccmake.define.BUILD_CPP_COMB=OFF`. If a dependency is in a nonstandard directory, set the `CMAKE_PREFIX_PATH` environment variable to its installation prefix.

### CUDA build from a checkout

On Linux, you can use Conda’s CUDA 12.4 toolkit with your installed NVIDIA driver. From your active Python environment, create a toolkit prefix and point the build at its compiler.

```bash
toolkit_prefix="$HOME/.conda/envs/ecc-cuda124"
conda create -p "$toolkit_prefix" --override-channels \
  -c nvidia/label/cuda-12.4.1 -c defaults \
  cuda-nvcc cuda-cudart-dev cuda-cudart-static cuda-driver-dev cuda-cccl

CUDACXX="$toolkit_prefix/bin/nvcc" python -m pip install . -Cwheel.cmake=true \
  -Ccmake.define.BUILD_CUDA_COMB=ON -Ccmake.define.BUILD_CPP_COMB=OFF \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=86
```

Replace `86` with the architecture code for your GPU (`86` fits an RTX 3090). Set `BUILD_CPP_COMB=ON` to include the C++ combinatorial backend. Keep the toolkit libraries accessible at runtime.

## Check an installation

```python
from analog_ecc_heights import available_backends

print(available_backends())
```

A default installation lists `["python"]`. Select an installed native backend with the `backend` keyword. [Backend options and thread counts](api.md#backend-availability-and-threads)
