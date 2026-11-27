# Python API

Import functions from `analog_ecc_heights`. Pass a real, finite, two-dimensional matrix and an integer height index `m`. A generator matrix `G` has shape `(k, n)` and generates codewords `u @ G`. A parity-check matrix `H` has shape `(r, n)` and defines the code by `H @ c = 0`.

## Combinatorial methods

| Function and positional arguments | Result |
| --- | --- |
| `h_m_roth_primal_combinatorial(G, m=None)` | Finite profile when `m` is omitted or `None`, or a scalar height at index `m` |
| `h_m_roth_primal_combinatorial_pruning(G, m)` | Scalar primal height with pruning (Python and C++) |
| `h_m_roth_dual_combinatorial_generator(G, m)` | Scalar dual height from a generator matrix |
| `h_m_roth_dual_combinatorial_parity(H, m)` | Scalar dual height from a parity-check matrix |
| `h_m_roth_mds_combinatorial(G, m)` | MDS height at `m=n-k` |
| `h_m_roth_mds_combinatorial_parity(H, m)` | MDS height at `m=r` |

All six accept the keyword-only options `backend="python"`, `tol=1e-10` and `num_threads=None`. Matrices must have full row rank, with `1 <= k <= n` or `0 <= r < n`. Rank is judged using `tol` times the largest absolute entry in the input matrix. A finite, nonnegative `tol` is required. Changing it can affect the minimum distance and the MDS check.

### Finite profiles

For minimum distance `d`, the primal profile is the list `[h_1, ..., h_(d-1)]`. It is empty when `d=1`. The general scalar methods accept `0 <= m < n` and return a `float`. At `m=0` the height is `1.0`. At `m >= d` it is positive infinity. For example, a distance-two code has one finite positive-index height.

```python
from analog_ecc_heights import h_m_roth_primal_combinatorial

G = [[0.0, 1.0, 2.0]]
print(h_m_roth_primal_combinatorial(G))     # [2.0]
print(h_m_roth_primal_combinatorial(G, 2))  # inf
```

The two MDS methods require an MDS code and the index shown in the table. They raise `ValueError` if either condition fails and return `1.0` for a full-space code at zero redundancy.

## Linear-programming methods

All four LP functions take a generator matrix `G` and an integer `m`, return a `float`, and accept the keyword-only options `backend="python"` and `num_threads=None`. Rank-deficient generators are allowed.

| Function and positional arguments | Valid index | `early_quit_threshold` |
| --- | --- | --- |
| `h_m_jiang_original_lp(G, m)` | `1 <= m < n`, and every column of `G` must be nonzero | Unsupported |
| `h_m_jiang_simplified_lp(G, m)` | `1 <= m < n` | Supported |
| `h_m_roth_primal_lp(G, m)` | `0 <= m < n` | Supported |
| `h_m_roth_dual_lp(G, m)` | `0 <= m < n` | Supported |

Where supported, `early_quit_threshold` is keyword-only and defaults to `float("inf")`. The result is `min(h_m, early_quit_threshold)`. For Roth’s LP methods, `h_0` is zero for the all-zero generator and one otherwise. An unbounded height is positive infinity. Solver failures raise `RuntimeError`.

## Backend availability and threads

`available_backends()` lists the installed, usable backends. Python is the default for every call. Requesting an unavailable backend raises `ImportError`. An unsupported method/backend combination raises `ValueError`. [Installation guide](installation.md)

| `backend` | Supported methods | `num_threads` (host workers) |
| --- | --- | --- |
| `"python"` | All methods | `None` or `1` |
| `"cpp"` | All combinatorial | Positive integer, default 16 |
| `"cuda"` | Exhaustive primal, dual and MDS, including the primal profile | `None` or `1` |
| `"cpp-glpk"` | All LP | `None` or `1` |
| `"cpp-highs"` | All LP | Positive integer, default 16 |

Existing native callers can use the `solve_m_height_cpp` compatibility module with the corresponding C++ backends.

## Relationship to the papers

The Roth primal and dual LPs implement equations (4) and (5)–(7). The primal combinatorial methods implement Theorem 5, the dual forms implement Theorem 8, and the MDS forms implement Corollary 11. [Roth et al. (2026), arXiv v1](https://arxiv.org/html/2602.20366v1)

The original Jiang LP enumerates sign patterns and coordinate orderings. The simplified Jiang-style LP is a package-derived variant. [Source papers](../README.md#references)
