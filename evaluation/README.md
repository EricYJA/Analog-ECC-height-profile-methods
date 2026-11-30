# Evaluation results

**Primal combinatorial** (`h_m_roth_primal_combinatorial`) is the default
method for computing the height profile. The default backend is `python`.
Native-enabled installations can select `backend="cpp"`.

## Benchmark and figures

The benchmark compares Roth's methods on random systematic integer generator
matrices `G = [I_k | P]`. For each code length `n`, dimension `k`, and height
index `m`, it keeps matrices with minimum distance `d > m` so the height is
finite. Each point is the average runtime of successful calls for a single
`m`, including method validation and excluding sampling and parity conversion.
MDS methods are evaluated only at `m = n - k`. [Benchmark script](eval_all_methods.py)

| Code length | Python | C++ and CUDA | All backends |
| --- | --- | --- | --- |
| `5 <= n <= 10` | [Linear](figures/5-10/runtime_python.pdf), [log](figures/5-10/runtime_python_log.pdf) | [Linear](figures/5-10/runtime_cpp.pdf), [log](figures/5-10/runtime_cpp_log.pdf) | [Linear](figures/5-10/runtime_all.pdf), [log](figures/5-10/runtime_all_log.pdf) |
| `10 <= n <= 16` | [Linear](figures/10-16/runtime_python.pdf), [log](figures/10-16/runtime_python_log.pdf) | [Linear](figures/10-16/runtime_cpp.pdf), [log](figures/10-16/runtime_cpp_log.pdf) | [Linear](figures/10-16/runtime_all.pdf), [log](figures/10-16/runtime_all_log.pdf) |

Linear plots show absolute runtimes. Log plots make it easier to compare
methods whose runtimes differ by orders of magnitude. The benchmark and plots
include primal and dual LP timings only for `n < 10` across all backends.
At `n = 16`, the benchmark and plots exclude Python. Resuming a run keeps
earlier Python results in its checkpoints and uses the selected native methods
for completion and agreement at `n = 16`.

## Main observations

- For the plotted cases with `5 <= n < 10`, Python primal combinatorial was
  faster than both Python LP methods. C++ primal combinatorial was faster
  than its Python counterpart throughout that range.
- C++ pruning helped most in some high-dimension cases. At
  `(n, k, m) = (16, 14, 2)`, it reduced average primal runtime from about
  2.57 ms to 0.19 ms. At `(14, 7, 2)`, both versions took about 1.3 ms.
- Dual and MDS methods can be faster when `m = n - k`. At `(16, 14, 2)`,
  the C++ parity-check forms of both methods took about 0.06 ms each.
- For primal combinatorial, C++ was faster on the plotted small codes, while
  CUDA was faster on some larger cases, including `(16, 8, 2)`.
