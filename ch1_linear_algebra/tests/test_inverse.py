"""Kiểm thử Mục E: nghịch đảo Gauss–Jordan, nghịch đảo adj(A)/det(A), giải hệ. Oracle: np.linalg.inv/solve."""
import numpy as np
import pytest

from mlmath import (SingularMatrixError, adjugate, classify_linear_system, cofactor_matrix,
                    det_gauss, identity, inverse_adj, inverse_gj, inverse_residual,
                    multiply, solve_gj)

LECTURE_A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
# Tính tay (phần bù đại số): A^-1 = (1/2)[[-3,-3,4],[2,2,-2],[-1,1,0]]
LECTURE_INV = 0.5 * np.array([[-3, -3, 4], [2, 2, -2], [-1, 1, 0]], dtype=float)

BOTH = pytest.mark.parametrize("inv", [inverse_gj, inverse_adj], ids=["gauss_jordan", "adjugate"])


# ---------- Dữ liệu cố định ----------
@BOTH
def test_lecture_example(inv):
    out = inv(LECTURE_A)
    assert np.allclose(out, LECTURE_INV)                 # tính tay
    assert np.allclose(out, np.linalg.inv(LECTURE_A))    # NumPy
    assert np.allclose(multiply(LECTURE_A, out), np.eye(3))


@BOTH
def test_2x2_formula(inv):
    # [[a,b],[c,d]]^-1 = 1/(ad-bc) [[d,-b],[-c,a]]
    a, b, c, d = 4.0, 7.0, 2.0, 6.0
    expected = np.array([[d, -b], [-c, a]]) / (a * d - b * c)
    assert np.allclose(inv([[a, b], [c, d]]), expected)


@BOTH
def test_1x1_and_identity(inv):
    assert np.allclose(inv([[4.0]]), [[0.25]])
    assert np.allclose(inv(np.eye(4)), np.eye(4))


@BOTH
def test_needs_row_swap(inv):
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(inv(A), A)
    B = np.array([[0.0, 2.0, 1.0], [1.0, 0.0, 3.0], [4.0, 5.0, 0.0]])
    assert np.allclose(inv(B), np.linalg.inv(B))


# ---------- Ngẫu nhiên, đối chiếu NumPy ----------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 12])
def test_gauss_jordan_random_vs_numpy(n):
    for seed in range(4):
        A = np.random.default_rng(1000 * n + seed).normal(size=(n, n))
        out = inverse_gj(A)
        assert np.allclose(out, np.linalg.inv(A), rtol=1e-7, atol=1e-9)
        assert np.allclose(multiply(A, out), np.eye(n), atol=1e-8)
        assert np.allclose(multiply(out, A), np.eye(n), atol=1e-8)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("method", ["gauss", "laplace"])
def test_adjugate_random_vs_numpy(n, method):
    A = np.random.default_rng(2000 + n).normal(size=(n, n))
    out = inverse_adj(A, method=method)
    assert np.allclose(out, np.linalg.inv(A), rtol=1e-7, atol=1e-9)


def test_two_methods_agree():
    A = np.random.default_rng(3).integers(-5, 6, size=(5, 5)).astype(float)
    assert np.linalg.matrix_rank(A) == 5
    assert np.allclose(inverse_gj(A), inverse_adj(A), rtol=1e-8, atol=1e-10)


def test_integer_input_accepted():
    A = [[2, 1], [5, 3]]  # det = 1 ⇒ A^-1 = [[3,-1],[-5,2]]
    assert np.allclose(inverse_gj(A), [[3, -1], [-5, 2]])
    assert np.allclose(inverse_adj(A), [[3, -1], [-5, 2]])


def test_complex_inverse():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    for inv in (inverse_gj, inverse_adj):
        assert np.allclose(inv(A), np.linalg.inv(A), atol=1e-9)


def test_inverse_of_inverse_and_product_rule():
    rng = np.random.default_rng(5)
    A, B = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
    assert np.allclose(inverse_gj(inverse_gj(A)), A, atol=1e-8)
    assert np.allclose(inverse_gj(multiply(A, B)), multiply(inverse_gj(B), inverse_gj(A)), atol=1e-7)


# ---------- Tính chất adj ----------
def test_adjugate_identity_A_adj_equals_det_I():
    A = np.random.default_rng(6).normal(size=(4, 4))
    d = np.linalg.det(A)
    assert np.allclose(multiply(A, adjugate(A)), d * np.eye(4), atol=1e-9)
    assert np.allclose(multiply(adjugate(A), A), d * np.eye(4), atol=1e-9)


def test_cofactor_matrix_fixed_by_hand():
    # Tính tay với A bài mẫu 1: các phần bù đại số
    C = cofactor_matrix(LECTURE_A)
    expected = np.array([[-3, 2, -1], [-3, 2, 1], [4, -2, 0]], dtype=float)
    assert np.allclose(C, expected)
    assert np.allclose(adjugate(LECTURE_A), expected.T)


def test_adjugate_singular_matrix_is_still_defined_and_rank_one():
    # adj(A) tồn tại cả khi A suy biến; với A hạng n-1 thì A·adj(A) = 0
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert np.allclose(multiply(A, adjugate(A)), 0)


def test_adjugate_1x1():
    assert np.allclose(adjugate([[5.0]]), [[1.0]])


# ---------- Suy biến: phải báo lỗi, không trả kết quả sai ----------
SINGULARS = [
    [[1, 2], [2, 4]],
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    [[0, 0], [0, 0]],
    [[1, 2, 3], [0, 0, 0], [4, 5, 6]],
    [[0.0]],
]


@BOTH
@pytest.mark.parametrize("A", SINGULARS)
def test_singular_raises(inv, A):
    with pytest.raises(SingularMatrixError):
        inv(A)


def test_singular_error_is_value_error():
    with pytest.raises(ValueError):
        inverse_gj([[1, 2], [2, 4]])


def test_singular_message_mentions_det_for_adjugate():
    with pytest.raises(SingularMatrixError, match="det"):
        inverse_adj([[1, 2], [2, 4]])


def test_duplicate_row_random_singular():
    A = np.random.default_rng(7).normal(size=(6, 6))
    A[4] = A[1]
    with pytest.raises(SingularMatrixError):
        inverse_gj(A)
    with pytest.raises(SingularMatrixError):
        inverse_adj(A)


# ---------- Ma trận không vuông & dữ liệu không hợp lệ ----------
@pytest.mark.parametrize("f", [inverse_gj, inverse_adj, cofactor_matrix, adjugate])
def test_non_square_rejected(f):
    with pytest.raises(ValueError, match="vuông"):
        f(np.ones((2, 3)))


@pytest.mark.parametrize("f", [inverse_gj, inverse_adj])
def test_invalid_data(f):
    with pytest.raises(ValueError):
        f([[1, np.nan], [0, 1]])
    with pytest.raises(TypeError):
        f([["a", 1], [0, 1]])
    with pytest.raises(ValueError):
        f([])


def test_invalid_parameters():
    with pytest.raises(ValueError):
        inverse_gj(np.eye(2), pivoting="x")
    with pytest.raises(ValueError):
        inverse_gj(np.eye(2), tol=-1)
    with pytest.raises(ValueError):
        cofactor_matrix(np.eye(2), method="x")


# ---------- Sai số số thực / điều kiện ----------
def test_ill_conditioned_hilbert_residual_small_but_error_grows():
    n = 8
    H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
    out = inverse_gj(H)
    cond = np.linalg.cond(H)
    assert cond > 1e9
    assert inverse_residual(H, out) < 1e-5            # phần dư vẫn nhỏ
    rel_err = np.max(np.abs(out - np.linalg.inv(H))) / np.max(np.abs(np.linalg.inv(H)))
    assert rel_err < 1e-4                              # sai số tương đối chịu ảnh hưởng của cond


def test_near_singular_still_invertible():
    A = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-8]])
    out = inverse_gj(A)
    assert np.allclose(multiply(A, out), np.eye(2), atol=1e-6)


def test_scaling_invariance_of_singular_detection():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    for c in (1e-9, 1.0, 1e9):
        with pytest.raises(SingularMatrixError):
            inverse_gj(c * A)
    B = np.array([[3.0, 1.0], [1.0, 2.0]]) * 1e-9
    assert np.allclose(inverse_gj(B) * 1e-9, np.linalg.inv(B / 1e-9) , rtol=1e-9)


def test_pivoting_matters_for_accuracy():
    # a11 = 1e-20: bỏ qua pivot lớn nhất cho nghiệm sai; chọn pivot lớn nhất cho nghiệm đúng.
    A = np.array([[1e-20, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 2.0])
    x_partial = solve_gj(A, b, pivoting="partial")
    # tol=0.0: nếu không, ngưỡng tương đối 1e-12 đã coi 1e-20 là "bằng 0" và tự bỏ qua pivot xấu.
    x_first = solve_gj(A, b, tol=0.0, pivoting="first_nonzero")
    exact = np.linalg.solve(A, b)  # ≈ [1, 1]
    assert np.allclose(x_partial, exact, atol=1e-9)
    assert not np.allclose(x_first, exact, atol=1e-3)


def test_inverse_residual_function():
    assert inverse_residual(LECTURE_A, LECTURE_INV) < 1e-12
    assert inverse_residual(LECTURE_A, np.eye(3)) > 0.5


def test_does_not_modify_input():
    A = np.random.default_rng(8).normal(size=(4, 4))
    before = A.copy()
    inverse_gj(A), inverse_adj(A)
    assert np.array_equal(A, before)


# ---------- solve_gj ----------
@pytest.mark.parametrize("n", [1, 2, 5, 10])
def test_solve_vs_numpy(n):
    rng = np.random.default_rng(50 + n)
    A, b = rng.normal(size=(n, n)), rng.normal(size=n)
    x = solve_gj(A, b)
    assert x.shape == (n,)
    assert np.allclose(x, np.linalg.solve(A, b), rtol=1e-7, atol=1e-9)
    assert np.allclose(multiply(A, x.reshape(-1, 1)).ravel(), b, atol=1e-9)


def test_solve_multiple_right_hand_sides():
    rng = np.random.default_rng(9)
    A, B = rng.normal(size=(4, 4)), rng.normal(size=(4, 3))
    X = solve_gj(A, B)
    assert X.shape == (4, 3)
    assert np.allclose(X, np.linalg.solve(A, B), atol=1e-9)


def test_solve_errors():
    with pytest.raises(SingularMatrixError):
        solve_gj([[1, 2], [2, 4]], [1, 2])
    with pytest.raises(ValueError):
        solve_gj(np.eye(3), [1, 2])
    with pytest.raises(ValueError):
        solve_gj(np.ones((2, 3)), [1, 2])


# ---------- Phân loại hệ phương trình ----------
def test_classify_unique_none_infinite():
    A = [[1, 1], [1, -1]]
    assert classify_linear_system(A, [2, 0]).status == "unique"
    S = [[1, 2], [2, 4]]
    assert classify_linear_system(S, [3, 6]).status == "infinite"   # b = 3*cột 1
    assert classify_linear_system(S, [3, 7]).status == "none"
    info = classify_linear_system(S, [3, 7])
    assert (info.rank_A, info.rank_Ab, info.n_unknowns) == (1, 2, 2)


def test_classify_matches_numpy_ranks_random():
    rng = np.random.default_rng(11)
    for _ in range(20):
        A = rng.integers(-2, 3, size=(4, 5)).astype(float)
        b = rng.integers(-2, 3, size=4).astype(float)
        info = classify_linear_system(A, b)
        ra = np.linalg.matrix_rank(A)
        rab = np.linalg.matrix_rank(np.column_stack([A, b]))
        assert (info.rank_A, info.rank_Ab) == (ra, rab)
        assert info.status == ("none" if ra < rab else "unique" if ra == 5 else "infinite")


def test_classify_overdetermined_and_underdetermined():
    assert classify_linear_system([[1, 0], [0, 1], [1, 1]], [1, 2, 3]).status == "unique"
    assert classify_linear_system([[1, 0], [0, 1], [1, 1]], [1, 2, 4]).status == "none"
    assert classify_linear_system([[1, 2, 3]], [6]).status == "infinite"


def test_identity_helper():
    assert np.array_equal(identity(3, dtype=int), np.eye(3, dtype=int))
    with pytest.raises(ValueError):
        identity(0)
    with pytest.raises(TypeError):
        identity(2.5)
