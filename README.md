# analog-ecc-heights

Python and C++ methods for computing the height profile of analog error-correcting codes, including Jiang's LP formulations and Roth's LP and combinatorial formulations. The distribution is **`analog-ecc-heights`**; the Python import is **`analog_ecc_heights`**.

One package provides a NumPy/SciPy implementation by default and optional native backends. Installing native support does not change the default backend.

## Install

Requires Python 3.10 or later. Install the published package from [PyPI](https://pypi.org/project/analog-ecc-heights/):

```bash
python -m pip install analog-ecc-heights
```

Pip installs NumPy >=1.23 and SciPy >=1.9 automatically. Version [0.1.2](https://pypi.org/project/analog-ecc-heights/0.1.2/) is available as a Python wheel and source archive.

Use an existing Python environment or follow the [environment setup guide](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/docs/installation.md#choose-a-python-environment) to create a virtual environment or use Conda. If your Python command is `python3` or `py`, use it in place of `python`.

The default installation does not invoke CMake or require a compiler, Eigen, GLPK, or a separately installed HiGHS library. Native support is an optional source build of this same distribution; see [native installation](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/docs/installation.md#install-optional-native-backends). To install from a checkout, see [source installation](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/docs/installation.md#get-the-source).

**Recommended for C++ combinatorial methods.** First make sure Eigen headers, Python development headers, and a C++17 compiler with OpenMP support are installed. From the root of a cloned repository or extracted source release, run

```bash
python -m pip install . -Cwheel.cmake=true
```

The `.` refers to the current directory containing `pyproject.toml`. The flag enables the native build, which builds the combinatorial extension by default. After installation, pass `backend="cpp"` when calling a combinatorial method.

## Use

```python
import numpy as np
from analog_ecc_heights import (
    available_backends,
    h_m_roth_primal_lp,
    h_m_roth_primal_combinatorial,
)

G = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])

print(h_m_roth_primal_lp(G, 1))                         # 2.0
print(h_m_roth_primal_lp(G, 1, early_quit_threshold=1.5)) # 1.5
print(h_m_roth_primal_combinatorial(G))                # [2.0]
print(available_backends())                           # ["python"] in a default install
```

With `m=None`, the primal combinatorial method returns the finite profile `[h_1, ..., h_(d-1)]`, where `d` is the minimum distance under `tol`. Its length is `d-1`; codes with `d=1` return `[]`.

For a native-enabled installation, select the implementation explicitly:

```python
h_m_roth_primal_lp(G, 1, backend="cpp-glpk")
h_m_roth_primal_lp(G, 1, backend="cpp-highs", num_threads=1)
h_m_roth_primal_combinatorial(G, 1, backend="cpp", num_threads=1)
```

| Backend | Methods | Separately installed native dependencies |
| --- | --- | --- |
| `python` | LP and combinatorial | None; LP uses the HiGHS solver included with SciPy |
| `cpp` | Combinatorial | Eigen headers at build time; OpenMP |
| `cpp-glpk` | LP | Eigen headers at build time; GLPK headers and library |
| `cpp-highs` | LP | Eigen headers at build time; HiGHS headers and library; OpenMP |

An unavailable backend raises an installation error. Unsupported combinations raise an argument error. Calls never switch to another backend automatically.

## Evaluation

**Primal combinatorial** (`h_m_roth_primal_combinatorial`) is the default
method for computing the height profile. It uses the Python backend by
default; native-enabled installations can select `backend="cpp"`.

The evaluation figures compare method runtimes across `(n, k, m)`
configurations, with separate plots for Python and C++ implementations.
Linear plots show absolute runtimes, while logarithmic plots make
differences across orders of magnitude easier to compare.

See [evaluation results](evaluation/README.md) for the figures, benchmark
setup, and main observations.

## Documentation and examples

- [Installation and native builds](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/docs/installation.md)
- [API, backend selection, and numerical behavior](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/docs/api.md)
- Runnable examples: [basic usage](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/examples/basic_usage.py), [height profiles](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/examples/height_profile.py), and [backend comparison](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/examples/compare_backends.py)

## License

Licensed under the [MIT License](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/LICENSE).

## References

The height definitions and published formulations come from these papers; the [method-to-formula mapping](docs/api.md#relationship-to-the-papers) also identifies derived variants:

1. Ron M. Roth, “[Analog Error-Correcting Codes](https://doi.org/10.1109/TIT.2020.2977918),” *IEEE Transactions on Information Theory*, 66(7), 4075–4088, 2020.
2. Anxiao Jiang, “[Analog Error-Correcting Codes: Designs and Analysis](https://doi.org/10.1109/TIT.2024.3454059),” *IEEE Transactions on Information Theory*, 70(11), 7740–7756, 2024.
3. Ron M. Roth, Ziyuan Zhu, Changcheng Yuan, Paul H. Siegel, and Anxiao Jiang, “[On the Height Profile of Analog Error-Correcting Codes](https://arxiv.org/abs/2602.20366),” *2026 IEEE International Symposium on Information Theory (ISIT)*, also available as arXiv:2602.20366.

## LLM related disclaimer
This project uses LLM to help write code and generate documents, while the review/commit/management of the project is done by hand. 
