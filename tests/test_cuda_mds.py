"""Public MDS workflow, including CUDA batch boundaries and pivot semantics."""
from itertools import combinations

import numpy as np
import pytest

import analog_ecc_heights as h


@pytest.fixture
def cuda():
    if "cuda" not in h.available_backends():
        pytest.skip("CUDA backend or device unavailable")
    return {"backend": "cuda"}


def test_cuda_method_scope():
    with pytest.raises(ValueError, match="Unsupported backend"):
        h.h_m_roth_primal_lp([[1, 2]], 1, backend="cuda")
    with pytest.raises(ValueError, match="num_threads"):
        h.h_m_roth_mds_combinatorial([[1, 2]], 1, backend="cuda", num_threads=2)


@pytest.mark.parametrize("k,r", [(1, 3), (3, 1), (3, 2), (2, 3), (3, 3), (4, 4),
                                (6, 9), (8, 8)])
def test_cuda_both_forms_against_all_numpy_bases(cuda, k, r):
    # C(15,6)=5005 spans a full 4096-basis batch and a partial final batch.
    p = np.random.default_rng(714).normal(size=(k, r))
    G = np.column_stack((np.eye(k), p))
    H = np.column_stack((-p.T, np.eye(r)))
    basis = np.array(list(combinations(range(k + r), k)))
    others = np.array([np.setdiff1d(np.arange(k + r), cols) for cols in basis])
    coefficients = np.linalg.solve(G.T[basis].transpose(0, 2, 1),
                                   G.T[others].transpose(0, 2, 1))
    expected = np.abs(coefficients).sum(axis=1).max()
    for fn, matrix in [(h.h_m_roth_mds_combinatorial, G),
                       (h.h_m_roth_mds_combinatorial_parity, H)]:
        # Reversed columns also exercise a strided Python input.
        assert fn(matrix[:, ::-1], r, **cuda) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("method,m", [(h.h_m_roth_mds_combinatorial, 2),
                                     (h.h_m_roth_mds_combinatorial_parity, 1)])
def test_cuda_parent_scale_and_last_singular_basis(cuda, method, m):
    for scale in (1e-4, 1.0, 1e4):
        matrix = scale * np.array([[1., 1., 1e-12]])
        with pytest.raises(ValueError, match="MDS"):
            method(matrix, m, tol=1e-10, **cuda)
        expected = method(matrix, m, tol=1e-14)
        assert method(matrix, m, tol=1e-14, **cuda) == pytest.approx(expected)
        matrix[0, -1] = 0.
        with pytest.raises(ValueError, match="MDS"):
            method(matrix, m, tol=0., **cuda)


def test_cuda_zero_redundancy_and_rank(cuda):
    assert h.h_m_roth_mds_combinatorial(np.eye(3), 0, **cuda) == 1.
    assert h.h_m_roth_mds_combinatorial_parity(np.empty((0, 3)), 0, **cuda) == 1.
    with pytest.raises(ValueError, match="rank"):
        h.h_m_roth_mds_combinatorial(np.ones((3, 3)), 0, **cuda)
    for method in (h.h_m_roth_mds_combinatorial, h.h_m_roth_mds_combinatorial_parity):
        with pytest.raises(ValueError, match="MDS"):
            method([[1., 0., 1., 2.], [0., 1., 1., 2.]], 2, **cuda)


def test_every_pair_is_visited(cuda):
    # Each input has exactly one singular 2-column basis. Move it through
    # all possible positions so skipping any pair changes the result.
    for left, right in combinations(range(7), 2):
        matrix = np.vstack((np.ones(7), np.arange(7, dtype=float)))
        matrix[:, right] = matrix[:, left]
        for method, m in [(h.h_m_roth_mds_combinatorial, 5),
                          (h.h_m_roth_mds_combinatorial_parity, 2)]:
            with pytest.raises(ValueError, match="MDS"):
                method(matrix, m, **cuda)


def test_complete_pivot_tolerance(cuda):
    # On the first two columns complete pivoting selects 11, then 1/11.
    # Row-only pivoting would see pivots of magnitude 1 and 1.
    matrix = [[1., 10., 1.], [1., 11., 0.]]
    with pytest.raises(ValueError, match="MDS"):
        h.h_m_roth_mds_combinatorial(matrix, 1, tol=.05, **cuda)
    expected = h.h_m_roth_mds_combinatorial(matrix, 1, tol=.001)
    assert h.h_m_roth_mds_combinatorial(matrix, 1, tol=.001, **cuda) == pytest.approx(expected)


@pytest.mark.parametrize("method,m", [(h.h_m_roth_mds_combinatorial, 9),
                                     (h.h_m_roth_mds_combinatorial_parity, 6)])
def test_fused_last_basis_at_rank_boundary(cuda, method, m):
    # All six trailing columns lie in the same hyperplane until we perturb
    # the last entry. This basis is the last warp in a partial second batch.
    matrix = np.random.default_rng(31).normal(size=(6, 15))
    matrix[-1, -6:] = 0.
    for last_entry in (0., 1e-13):
        matrix[-1, -1] = last_entry
        with pytest.raises(ValueError, match="MDS"):
            method(matrix, m, tol=1e-10, **cuda)
    matrix[-1, -1] = 1e-7
    basis = matrix[:, -6:]
    coefficients = np.linalg.solve(basis, matrix[:, :-6])
    # The perturbed basis dominates the final maximum at this scale.
    expected = np.abs(coefficients).sum(axis=1 if m == 6 else 0).max()
    assert method(matrix, m, tol=1e-10, **cuda) == pytest.approx(expected, rel=1e-8)


def test_subset_count_overflow(cuda):
    matrix = np.column_stack((np.eye(34), np.eye(34)))
    with pytest.raises(OverflowError, match="64-bit"):
        h.h_m_roth_mds_combinatorial(matrix, 34, **cuda)
