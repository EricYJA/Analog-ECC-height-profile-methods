# Evaluation results

**Primal combinatorial** (`h_m_roth_primal_combinatorial`) is the default
method for computing the height profile. The default backend is `python`.
With the corresponding native backend installed, select `backend="cpp"` or `backend="cuda"`.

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

At `n = 16` and `m = 2`, CUDA sped up exhaustive primal at both dimensions
shown below. The fastest method changed with the code rate. Times are mean
milliseconds per single-height call over 50 samples, with 16 threads for C++.
The dual timings use a precomputed parity-check matrix `H`.
[Source CSV](figures/10-16/summary.csv) · [C++ and CUDA figure (log scale)](figures/10-16/runtime_cpp_log.pdf)

| `(n, k, m)` | C++ exhaustive primal | CUDA exhaustive primal | C++ pruned primal | C++ dual from `H` | CUDA dual from `H` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(16, 8, 2)` | 4.42 | 2.05 | 3.33 | 14.48 | **1.02** |
| `(16, 13, 2)` | 4.04 | 1.36 | 0.58 | **0.095** | 0.23 |

The CUDA primal kernel evaluates sign patterns in parallel across GPU lanes.
Python and C++ also offer a pruned primal method that uses bounds to skip
whole branches of the sign search. The savings depend on the input. At
`(14, 7, 2)`, pruning reduced the C++ mean from 1.38 to 1.18 ms. At
`(16, 14, 2)`, it reduced the mean from 1.80 to 0.174 ms.

For high-rate codes, the parity-check dual method avoids the primal sign
search and factors matrices of size `(n - k) × (n - k)`. At `(16, 13, 2)`
these are only `3 × 3`, and C++ dual from `H` was the fastest measured method.
At `(16, 14, 2)`, the height index equals the redundancy, so the specialized
MDS method also applies to the sampled codes. The C++ parity-check forms of
dual and MDS each took about 0.06 ms.

For the plotted small codes (`5 <= n < 10`), C++ exhaustive primal was faster
than CUDA exhaustive primal. It also outperformed Python primal combinatorial,
which was faster than both Python LP methods in that range. [Source CSV](figures/5-10/summary.csv)
