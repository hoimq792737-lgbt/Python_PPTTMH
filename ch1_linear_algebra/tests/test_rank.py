"""Kiểm thử Mục D: hạng ma trận bằng biến đổi sơ cấp. Oracle: np.linalg.matrix_rank + ma trận dựng sẵn hạng r."""
import numpy as np
import pytest

from mlmath import is_row_echelon, multiply, rank, row_echelon_form, transpose


def low_rank_matrix(m, n, r, seed):
    """Dựng ma trận m×n có hạng r bằng tích U(m×r)·V(r×n) (hạng đã biết trước, độc lập với rank)."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(m, r)) @ rng.normal(size=(r, n))


# ---------- Cố định ----------
def test_lecture_style_3x5_fixed():
    A = [[1, 2, 3, 1, 2], [2, 4, 6, 2, 4], [1, 0, 1, 1, 0]]  # hàng 2 = 2*hàng 1 ⇒ hạng 2
    assert rank(A) == 2
    assert np.linalg.matrix_rank(np.array(A, dtype=float)) == 2


def test_lecture_3x3_full_rank():
    assert rank([[1, 2, -1], [1, 2, 1], [2, 3, 0]]) == 3  # det = 2 ≠ 0


def test_classic_rank_2_3x3():
    assert rank([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == 2


# ---------- Toàn 0, 1×1, hạng đầy đủ / thiếu ----------
@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (2, 5), (5, 2)])
def test_zero_matrix_rank_zero(shape):
    assert rank(np.zeros(shape)) == 0


def test_one_by_one():
    assert rank([[5]]) == 1 and rank([[0]]) == 0


@pytest.mark.parametrize("m,n", [(3, 3), (4, 6), (6, 4), (1, 5), (5, 1), (8, 8)])
def test_full_rank_random(m, n):
    A = np.random.default_rng(m * 10 + n).normal(size=(m, n))
    assert rank(A) == min(m, n) == np.linalg.matrix_rank(A)


@pytest.mark.parametrize("m,n,r", [(5, 5, 2), (4, 7, 3), (7, 4, 1), (6, 6, 5), (3, 5, 2)])
def test_rank_deficient_constructed(m, n, r):
    A = low_rank_matrix(m, n, r, seed=m + n + r)
    assert rank(A) == r
    assert rank(A) == np.linalg.matrix_rank(A)


# ---------- Ma trận không vuông & tính chất ----------
@pytest.mark.parametrize("shape", [(2, 5), (5, 2), (3, 8), (10, 3)])
def test_non_square_bounded_by_min_dimension(shape):
    for seed in range(5):
        A = np.random.default_rng(seed).integers(-3, 4, size=shape).astype(float)
        r = rank(A)
        assert 0 <= r <= min(shape)
        assert r == np.linalg.matrix_rank(A)


def test_rank_of_transpose_equal():
    A = low_rank_matrix(4, 7, 3, 5)
    assert rank(A) == rank(transpose(A)) == 3


def test_rank_of_product_bounded():
    rng = np.random.default_rng(6)
    A, B = low_rank_matrix(5, 5, 3, 7), rng.normal(size=(5, 5))
    assert rank(multiply(A, B)) <= min(rank(A), rank(B))


def test_rank_invariant_to_row_permutation_and_scaling():
    A = low_rank_matrix(5, 6, 3, 8)
    assert rank(A[[4, 2, 0, 1, 3]]) == 3
    assert rank(1e6 * A) == 3 and rank(1e-6 * A) == 3


# ---------- Cần đổi hàng chọn pivot ----------
def test_requires_row_swap():
    A = [[0, 0, 1], [0, 2, 3], [4, 5, 6]]
    U, pivots, swaps = row_echelon_form(A)
    assert rank(A) == 3 and swaps >= 1
    assert pivots == [0, 1, 2]


def test_zero_leading_column():
    A = [[0, 1, 2], [0, 3, 4], [0, 5, 6]]
    assert rank(A) == 2  # cột 1 toàn 0 ⇒ pivot ở cột 2, 3


@pytest.mark.parametrize("pivoting", ["partial", "first_nonzero"])
def test_pivoting_strategies_agree_on_rank(pivoting):
    A = low_rank_matrix(6, 8, 4, 9)
    assert rank(A, pivoting=pivoting) == 4


# ---------- Dạng bậc thang ----------
@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (4, 4), (2, 6)])
def test_output_is_row_echelon_and_pivots_match(shape):
    A = np.random.default_rng(sum(shape)).integers(-4, 5, size=shape).astype(float)
    U, pivots, _ = row_echelon_form(A)
    assert U.shape == A.shape
    assert is_row_echelon(U, tol=0.0)
    nonzero_rows = int(np.sum(np.any(U != 0, axis=1)))
    assert nonzero_rows == len(pivots) == np.linalg.matrix_rank(A)


def test_steps_are_recorded():
    steps = []
    row_echelon_form([[0, 1], [2, 3]], steps=steps)
    assert steps and "Đổi chỗ" in steps[0]


def test_echelon_does_not_modify_input():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    before = A.copy()
    row_echelon_form(A)
    assert np.array_equal(A, before)


# ---------- Sai số số thực ----------
def test_near_zero_noise_treated_as_zero():
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0 + 1e-14], [1.0, 0.0, 1.0]])
    assert rank(A) == 2


def test_explicit_tolerance_changes_decision():
    A = np.array([[1.0, 0.0], [0.0, 1e-6]])
    assert rank(A) == 2
    assert rank(A, tol=1e-3) == 1


def test_complex_rank():
    rng = np.random.default_rng(10)
    u, v = rng.normal(size=(4, 1)) + 1j * rng.normal(size=(4, 1)), rng.normal(size=(1, 4)) + 1j * rng.normal(size=(1, 4))
    assert rank(u @ v) == 1


# ---------- Dữ liệu không hợp lệ ----------
def test_invalid_inputs():
    with pytest.raises(ValueError):
        rank([])
    with pytest.raises(ValueError):
        rank([[1, np.inf], [1, 1]])
    with pytest.raises(TypeError):
        rank([["x"]])
    with pytest.raises(ValueError):
        rank(np.eye(2), tol=-1e-3)
    with pytest.raises(ValueError):
        rank(np.eye(2), pivoting="max")
