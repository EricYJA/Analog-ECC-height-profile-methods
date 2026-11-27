# analog-ecc-heights

Compute an individual height or the finite height profile of an analog error-correcting code. The package implements Jiang’s and Roth’s linear-programming (LP) methods and Roth’s combinatorial methods.

## Quick start

Install the Python backend with Python 3.10 or later.

```bash
python -m pip install analog-ecc-heights
```

To enable the C++ combinatorial backend, install from the repository root with the native build prerequisites in place. [Build requirements](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/docs/installation.md#install-optional-native-backends)

```bash
python -m pip install . -Cwheel.cmake=true
```

Select it with `backend="cpp"` when calling a combinatorial method.

Pass a generator matrix to the primal combinatorial method. Omit `m` for the finite profile, or give an index for a single height.

```python
from analog_ecc_heights import h_m_roth_primal_combinatorial

G = [[1.0, -2.0, 4.0]]
print(h_m_roth_primal_combinatorial(G))     # [2.0, 4.0]
print(h_m_roth_primal_combinatorial(G, 2))  # 4.0
```

## Backends

| `backend` | Supported methods |
| --- | --- |
| `"python"` (default) | All LP and combinatorial methods |
| `"cpp"` | All combinatorial methods, including primal with pruning |
| `"cpp-glpk"`, `"cpp-highs"` | All LP methods |
| `"cuda"` | Exhaustive primal (single height or profile), dual and MDS (generator or parity-check matrix) |

For combinatorial methods, prefer C++ when the code length `n` and dimension `k` are small. For larger `n` and `k`, CUDA is worth trying on your workload.

Build optional backends from source and select one with the `backend` keyword. `available_backends()` lists the choices on your machine. [Installation](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/docs/installation.md) · [API reference](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/docs/api.md) · [Examples](https://github.com/EricYJA/Analog-ECC-height-profile-methods/tree/main/examples) · [Performance guidance](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/evaluation/README.md)

## References

- Ron M. Roth (2020). [Analog Error-Correcting Codes](https://doi.org/10.1109/TIT.2020.2977918)
- Anxiao Jiang (2024). [Analog Error-Correcting Codes: Designs and Analysis](https://doi.org/10.1109/TIT.2024.3454059)
- Ron M. Roth, Ziyuan Zhu, Changcheng Yuan, Paul H. Siegel, and Anxiao Jiang (2026). [On the Height Profile of Analog Error-Correcting Codes](https://arxiv.org/abs/2602.20366)

## License

[MIT License](https://github.com/EricYJA/Analog-ECC-height-profile-methods/blob/main/LICENSE). The project uses LLM assistance for code and documentation. The maintainers review and manage the project.
