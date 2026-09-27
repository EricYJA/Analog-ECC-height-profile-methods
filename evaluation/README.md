# Evaluation results

**Primal combinatorial** (`h_m_roth_primal_combinatorial`) is the default
method for computing the height profile. The default backend is `python`;
native-enabled installations can select `backend="cpp"`.

## Benchmark and figures

[The benchmark](eval_all_methods.py) compares Roth's methods on random
systematic integer generator matrices `G = [I_k | P]`, retaining matrices
with minimum distance `d > m` so that the evaluated heights are finite.
Here, `n` is the code length, `k` is its dimension, and `m` is the height
index. Each plotted value is the average runtime of successful finite
calls, including method validation but excluding sampling and parity
conversion. MDS methods are evaluated only at `m = n - k`.

| Code length | Python | C++ |
| --- | --- | --- |
| `5 <= n <= 10` | [Linear](figures/5-10/runtime_python.pdf), [log](figures/5-10/runtime_python_log.pdf) | [Linear](figures/5-10/runtime_cpp.pdf), [log](figures/5-10/runtime_cpp_log.pdf) |
| `10 <= n <= 16` | [Linear](figures/10-16/runtime_python.pdf), [log](figures/10-16/runtime_python_log.pdf) | [Linear](figures/10-16/runtime_cpp.pdf), [log](figures/10-16/runtime_cpp_log.pdf) |

Linear plots show absolute runtimes; log plots reveal differences across
orders of magnitude. The committed C++ figures contain combinatorial
methods only. The `10-16` Python figures contain no runtime data.

## Main observations

- For `5 <= n <= 10`, primal combinatorial is generally faster than the
  Python LP methods and avoids many large runtime peaks of the dual
  combinatorial methods. The C++ combinatorial implementations have much
  lower runtimes than their Python counterparts in these figures.
- In the larger C++ sweep, pruning reduces primal combinatorial runtime
  substantially in some configurations, especially at larger `k` for a
  fixed `n`. Its benefit depends on the configuration and backend.
- Dual and MDS variants can be faster for particular configurations,
  especially near `m = n - k`; the default method is not always the fastest.

These figures report runtimes for individual `h_m` evaluations, not timings
for a full-profile call with `m=None`.
