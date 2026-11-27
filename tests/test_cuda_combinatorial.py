"""CUDA combinatorial regressions at subset, sign-tile and workspace boundaries."""
import numpy as np
import pytest

import analog_ecc_heights as h


@pytest.fixture
def cuda():
    if "cuda" not in h.available_backends():
        pytest.skip("CUDA backend or device unavailable")
    return {"backend": "cuda"}


def test_parity_basis_larger_than_one_warp(cuda):
    # A one-dimensional code has heights equal to ratios of ordered coordinates.
    # H has 44 rows, so its augmented solve also exercises the global workspace.
    g = np.arange(1., 46.)
    parity = np.column_stack((-g[1:], np.eye(44)))
    for m in (1, 2, 44):
        assert h.h_m_roth_dual_combinatorial_parity(parity, m, **cuda) == pytest.approx(45/(45-m))
    assert h.h_m_roth_mds_combinatorial_parity(parity, 44, **cuda) == pytest.approx(45.)
    assert h.h_m_roth_mds_combinatorial(g[None, :], 44, **cuda) == pytest.approx(45.)


def test_primal_sign_tiles(cuda):
    p = np.random.default_rng(173).integers(-3, 4, size=(8, 3))
    matrix = np.column_stack((np.eye(8), p))
    profile = h.h_m_roth_primal_combinatorial(matrix, **cuda)
    expected = [h.h_m_roth_primal_lp(matrix, m) for m in (1, 2, 3)]
    assert profile == pytest.approx([x for x in expected if np.isfinite(x)])
    for m, height in enumerate(expected, 1):
        assert h.h_m_roth_primal_combinatorial(matrix, m, **cuda) == pytest.approx(height)


def test_cuda_pruning_directs_callers_to_exhaustive_primal():
    with pytest.raises(ValueError, match=r"For CUDA, use h_m_roth_primal_combinatorial\."):
        h.h_m_roth_primal_combinatorial_pruning([[1., 2.]], 1, backend="cuda")


def test_general_zero_row_parity(cuda):
    matrix = np.empty((0, 4))
    assert h.h_m_roth_dual_combinatorial_parity(matrix, 0, **cuda) == 1.
    assert h.h_m_roth_dual_combinatorial_parity(matrix, 1, **cuda) == float("inf")


def test_dual_target_tile_boundary(cuda):
    # 22 choose 11 target sets exceed the 32 MiB minima buffer. Each element of G is a different coordinate
    # of the same codeword, giving an independent closed-form reference.
    g = np.arange(1., 23.)[None, :]
    assert h.h_m_roth_dual_combinatorial_generator(g, 11, **cuda) == pytest.approx(2.)
