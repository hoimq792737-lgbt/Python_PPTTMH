"""Kiểm thử Mục C: định thức Laplace (O(n!)) và Gauss (O(n^3)). Oracle: np.linalg.det + tính chất toán học."""
import numpy as np
import pytest

from mlmath import (cofactor, det_gauss, det_laplace, minor_matrix, multiply,
                    transpose)

LECTURE_A = [[1, 2, -1], [1, 2, 1], [2, 3, 0]]


# ---------- Dữ liệu cố định (tính tay) ----------
def test_fixed_1x1_2x2():
    assert det_laplace([[7]]) == 7 and det_gauss([[7]]) == 7
    assert det_laplace([[1, 2], [3, 4]]) == -2 and det_gauss([[1, 2], [3, 4]]) == pytest.approx(-2)


def test_lecture_example_det_is_2():
    # Khai triển hàng 1 bằng tay: 1*(0-3) - 2*(0-2) + (-1)*(3-4) = -3 + 4 + 1 = 2
    assert det_laplace(LECTURE_A) == pytest.approx(2.0)
    assert det_gauss(LECTURE_A) == pytest.approx(2.0)
    assert np.linalg.det(LECTURE_A) == pytest.approx(2.0)


def test_fixed_4x4_known_value():
    A = [[2, 0, 0, 1], [0, 3, 0, 0], [0, 0, 4, 0], [1, 0, 0, 5]]
    # khối [[2,1],[1,5]] có det 9; nhân với 3*4 = 12 ⇒ 108
    assert det_laplace(A) == pytest.approx(108.0)
    assert det_gauss(A) == pytest.approx(108.0)


# ---------- So với NumPy ----------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7])
def test_laplace_random_vs_numpy(n):
    for seed in range(5):
        A = np.random.default_rng(100 * n + seed).normal(size=(n, n))
        assert det_laplace(A) == pytest.approx(np.linalg.det(A), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 15, 30])
def test_gauss_random_vs_numpy(n):
    for seed in range(5):
        A = np.random.default_rng(200 * n + seed).normal(size=(n, n))
        assert det_gauss(A) == pytest.approx(np.linalg.det(A), rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("pivoting", ["partial", "first_nonzero"])
def test_gauss_both_pivoting_strategies(pivoting):
    A = np.random.default_rng(3).normal(size=(6, 6))
    assert det_gauss(A, pivoting=pivoting) == pytest.approx(np.linalg.det(A), rel=1e-7)


def test_two_methods_agree_with_each_other():
    A = np.random.default_rng(8).integers(-5, 6, size=(6, 6)).astype(float)
    assert det_laplace(A) == pytest.approx(det_gauss(A), rel=1e-8, abs=1e-8)


def test_integer_input_gives_integer_valued_det():
    A = np.random.default_rng(9).integers(-9, 10, size=(5, 5))
    assert det_gauss(A) == pytest.approx(round(np.linalg.det(A)), abs=1e-6)
    assert det_laplace(A) == pytest.approx(round(np.linalg.det(A)), abs=1e-6)


# ---------- Cần đổi hàng / pivot bằng 0 ----------
def test_zero_pivot_needs_row_swap():
    A = [[0, 1], [1, 0]]
    assert det_gauss(A) == pytest.approx(-1.0)
    assert det_gauss(A, pivoting="first_nonzero") == pytest.approx(-1.0)
    assert det_laplace(A) == -1


def test_zero_pivot_3x3_with_sign_tracking():
    A = [[0, 2, 1], [1, 0, 3], [4, 5, 0]]
    expected = np.linalg.det(np.array(A, dtype=float))  # = 2*(−12)... NumPy tính độc lập
    assert det_gauss(A) == pytest.approx(expected)
    assert det_gauss(A, pivoting="first_nonzero") == pytest.approx(expected)


def test_one_swap_flips_sign():
    A = np.random.default_rng(11).normal(size=(5, 5))
    B = A[[2, 1, 0, 3, 4]]  # đổi hàng 1 và 3
    assert det_gauss(B) == pytest.approx(-det_gauss(A))
    assert det_laplace(B) == pytest.approx(-det_laplace(A))


# ---------- Suy biến ----------
@pytest.mark.parametrize("A", [
    [[1, 2], [2, 4]],                       # hàng tỉ lệ
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],      # hạng 2
    [[0, 0], [0, 0]],                       # toàn 0
    [[1, 2, 3], [0, 0, 0], [4, 5, 6]],      # hàng 0
    [[1, 0, 2], [3, 0, 4], [5, 0, 6]],      # cột 0
])
def test_singular_matrices_have_zero_det(A):
    assert det_laplace(A) == pytest.approx(0.0, abs=1e-12)
    assert det_gauss(A) == pytest.approx(0.0, abs=1e-12)


def test_equal_rows_gives_zero():
    A = np.random.default_rng(12).normal(size=(5, 5))
    A[3] = A[0]
    assert det_gauss(A) == pytest.approx(0.0, abs=1e-12)
    assert det_laplace(A) == pytest.approx(0.0, abs=1e-12)


# ---------- Tính chất toán học ----------
@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_det_of_product(n):
    rng = np.random.default_rng(300 + n)
    A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    assert det_gauss(multiply(A, B)) == pytest.approx(det_gauss(A) * det_gauss(B), rel=1e-8)


def test_det_transpose_and_row_scaling():
    A = np.random.default_rng(13).normal(size=(5, 5))
    assert det_gauss(transpose(A)) == pytest.approx(det_gauss(A), rel=1e-9)
    B = A.copy()
    B[2] *= 3.5
    assert det_gauss(B) == pytest.approx(3.5 * det_gauss(A), rel=1e-9)


def test_det_scalar_multiple():
    A = np.random.default_rng(14).normal(size=(4, 4))
    assert det_gauss(2 * A) == pytest.approx(2 ** 4 * det_gauss(A), rel=1e-9)


def test_triangular_det_is_diagonal_product():
    U = np.triu(np.random.default_rng(15).normal(size=(6, 6)))
    assert det_gauss(U) == pytest.approx(np.prod(np.diag(U)), rel=1e-9)
    assert det_laplace(U) == pytest.approx(np.prod(np.diag(U)), rel=1e-9)


def test_row_addition_keeps_det():
    A = np.random.default_rng(16).normal(size=(5, 5))
    B = A.copy()
    B[4] += 2.0 * B[1]
    assert det_gauss(B) == pytest.approx(det_gauss(A), rel=1e-8)


# ---------- Laplace: khai triển theo hàng/cột khác nhau, phần bù đại số ----------
@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_laplace_any_row_or_column(axis, index):
    A = np.random.default_rng(17).normal(size=(4, 4))
    assert det_laplace(A, axis=axis, index=index) == pytest.approx(np.linalg.det(A), rel=1e-9)


def test_minor_and_cofactor_fixed():
    A = np.array(LECTURE_A)
    assert np.array_equal(minor_matrix(A, 0, 1), [[1, 1], [2, 0]])
    # A_12 = (-1)^(1+2) * det([[1,1],[2,0]]) = -(0-2) = 2
    assert cofactor(A, 0, 1) == pytest.approx(2.0)
    # A_11 = +det([[2,1],[3,0]]) = -3
    assert cofactor(A, 0, 0) == pytest.approx(-3.0)


def test_cofactor_expansion_formula():
    A = np.random.default_rng(18).normal(size=(4, 4))
    expansion = sum(A[1, j] * cofactor(A, 1, j) for j in range(4))
    assert expansion == pytest.approx(np.linalg.det(A), rel=1e-9)
    # Hàng i, cột k ≠ i: tổng a_ij*A_kj = 0 (công thức (1.2b))
    assert sum(A[1, j] * cofactor(A, 2, j) for j in range(4)) == pytest.approx(0.0, abs=1e-10)


def test_complex_determinant():
    rng = np.random.default_rng(19)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert det_gauss(A) == pytest.approx(np.linalg.det(A), rel=1e-9)
    assert det_laplace(A) == pytest.approx(np.linalg.det(A), rel=1e-9)


# ---------- Biên & sai số số thực ----------
def test_scaling_invariance_tiny_and_huge_entries():
    A = np.random.default_rng(20).normal(size=(4, 4))
    for c in (1e-8, 1e8):
        assert det_gauss(c * A) == pytest.approx(c ** 4 * np.linalg.det(A), rel=1e-8)


def test_ill_conditioned_hilbert_matrix():
    n = 6
    H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
    assert det_gauss(H) == pytest.approx(np.linalg.det(H), rel=1e-6)  # det Hilbert_6 ≈ 5.37e-18


def test_near_singular_not_reported_as_zero_by_default():
    A = [[1.0, 0.0], [0.0, 1e-9]]
    assert det_gauss(A) == pytest.approx(1e-9)


def test_partial_pivoting_better_than_first_nonzero():
    # a11 rất nhỏ: nếu không đổi hàng, hệ số khử 1e20 làm mất thông tin ở các phần tử còn lại.
    A = np.array([[1e-20, 1.0, 2.0], [1.0, 1.0, 3.0], [2.0, 5.0, 1.0]])
    exact = np.linalg.det(A)
    err_partial = abs(det_gauss(A, pivoting="partial") - exact)
    assert err_partial < 1e-9


def test_does_not_modify_input():
    A = np.random.default_rng(21).normal(size=(4, 4))
    before = A.copy()
    det_gauss(A), det_laplace(A)
    assert np.array_equal(A, before)


# ---------- Dữ liệu không hợp lệ ----------
@pytest.mark.parametrize("f", [det_laplace, det_gauss])
def test_non_square_rejected(f):
    with pytest.raises(ValueError, match="vuông"):
        f(np.ones((2, 3)))


@pytest.mark.parametrize("f", [det_laplace, det_gauss])
def test_invalid_data_rejected(f):
    with pytest.raises(ValueError):
        f([[1, np.nan], [2, 3]])
    with pytest.raises(TypeError):
        f([["a", "b"], ["c", "d"]])
    with pytest.raises(ValueError):
        f([])


def test_invalid_parameters():
    with pytest.raises(ValueError):
        det_gauss(np.eye(2), pivoting="random")
    with pytest.raises(ValueError):
        det_gauss(np.eye(2), tol=-1)
    with pytest.raises(ValueError):
        det_laplace(np.eye(3), axis="diag")
    with pytest.raises(ValueError):
        det_laplace(np.eye(3), index=3)
    with pytest.raises(ValueError):
        minor_matrix(np.eye(3), 3, 0)
    with pytest.raises(ValueError):
        minor_matrix([[5]], 0, 0)
