"""Kiểm thử Mục A: chuyển vị, chuyển vị liên hợp, cộng, nhân, lũy thừa + kiểm tra đầu vào.

Đáp án kỳ vọng: giá trị tính tay (cố định) hoặc NumPy (A.T, A + B, A @ B, matrix_power).
"""
import ast
from pathlib import Path

import numpy as np
import pytest

import mlmath
from mlmath import (add, conjugate_transpose, identity, matrix_power, multiply,
                    transpose)


# ---------- Chuyển vị ----------
def test_transpose_fixed_rectangular():
    A = [[1, 2, 3], [4, 5, 6]]
    expected = np.array([[1, 4], [2, 5], [3, 6]])  # tính tay
    out = transpose(A)
    assert out.shape == (3, 2)
    assert np.array_equal(out, expected)


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1), (4, 4), (3, 7)])
def test_transpose_random_vs_numpy(shape):
    A = np.random.default_rng(1).normal(size=shape)
    assert np.array_equal(transpose(A), A.T)
    assert np.array_equal(transpose(transpose(A)), A)  # (Aᵀ)ᵀ = A


def test_transpose_does_not_modify_input():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    before = A.copy()
    transpose(A)
    assert np.array_equal(A, before)


def test_transpose_product_rule():
    rng = np.random.default_rng(2)
    A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    assert np.allclose(transpose(multiply(A, B)), multiply(transpose(B), transpose(A)))


# ---------- Chuyển vị liên hợp ----------
def test_conjugate_transpose_fixed():
    A = [[1 + 2j, 3], [4j, 5 - 1j]]
    expected = np.array([[1 - 2j, -4j], [3, 5 + 1j]])  # tính tay
    assert np.allclose(conjugate_transpose(A), expected)


def test_conjugate_transpose_random_vs_numpy():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))
    assert np.allclose(conjugate_transpose(A), A.conj().T)


def test_conjugate_transpose_real_equals_transpose():
    A = np.random.default_rng(4).normal(size=(3, 4))
    assert np.array_equal(conjugate_transpose(A), transpose(A))


# ---------- Cộng ----------
def test_add_fixed():
    assert np.array_equal(add([[1, 2], [3, 4]], [[10, 20], [30, 40]]), [[11, 22], [33, 44]])


def test_add_random_and_commutative():
    rng = np.random.default_rng(5)
    A, B = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    assert np.allclose(add(A, B), A + B)
    assert np.allclose(add(A, B), add(B, A))


def test_add_shape_mismatch():
    with pytest.raises(ValueError, match="cộng"):
        add(np.zeros((2, 3)), np.zeros((3, 2)))


# ---------- Nhân ----------
def test_multiply_fixed():
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    assert np.array_equal(multiply(A, B), [[19, 22], [43, 50]])  # tính tay


def test_multiply_rectangular_fixed():
    A = [[1, 2, 3], [4, 5, 6]]          # 2×3
    B = [[7, 8], [9, 10], [11, 12]]     # 3×2
    out = multiply(A, B)
    assert out.shape == (2, 2)
    assert np.array_equal(out, [[58, 64], [139, 154]])  # tính tay


@pytest.mark.parametrize("m,p,n", [(1, 1, 1), (2, 3, 4), (5, 5, 5), (1, 6, 1), (7, 2, 3)])
def test_multiply_random_vs_numpy(m, p, n):
    rng = np.random.default_rng(m * 100 + p * 10 + n)
    A, B = rng.normal(size=(m, p)), rng.normal(size=(p, n))
    assert np.allclose(multiply(A, B), A @ B, atol=1e-12)


def test_multiply_complex_vs_numpy():
    rng = np.random.default_rng(6)
    A = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    B = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    assert np.allclose(multiply(A, B), A @ B)


def test_multiply_identity_and_zero():
    A = np.random.default_rng(7).normal(size=(4, 4))
    assert np.allclose(multiply(A, identity(4)), A)
    assert np.allclose(multiply(identity(4), A), A)
    assert np.allclose(multiply(A, np.zeros((4, 4))), 0)


def test_multiply_not_commutative_and_associative():
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[0, 1], [1, 0]])
    assert not np.array_equal(multiply(A, B), multiply(B, A))
    C = np.array([[2, 0], [1, 3]])
    assert np.array_equal(multiply(multiply(A, B), C), multiply(A, multiply(B, C)))


def test_multiply_integer_exact_dtype():
    out = multiply([[2, 3]], [[4], [5]])
    assert out.dtype.kind == "i" and out[0, 0] == 23


def test_multiply_dimension_mismatch_message():
    with pytest.raises(ValueError, match="Không thể nhân"):
        multiply(np.ones((2, 3)), np.ones((2, 3)))


def test_multiply_integer_overflow_reported():
    big = np.array([[2 ** 40]], dtype=np.int64)
    with pytest.raises(OverflowError):
        multiply(big, big)


# ---------- Lũy thừa ----------
def test_power_fixed_fibonacci():
    # [[1,1],[1,0]]^n = [[F(n+1),F(n)],[F(n),F(n-1)]]; F(10)=55, F(11)=89, F(9)=34
    assert np.array_equal(matrix_power([[1, 1], [1, 0]], 10), [[89, 55], [55, 34]])


@pytest.mark.parametrize("k", [0, 1, 2, 3, 7, 10])
def test_power_random_vs_numpy(k):
    A = np.random.default_rng(10 + k).normal(size=(4, 4))
    assert np.allclose(matrix_power(A, k), np.linalg.matrix_power(A, k))


def test_power_zero_is_identity_even_for_zero_matrix():
    assert np.array_equal(matrix_power(np.zeros((3, 3)), 0), np.eye(3))


def test_power_diagonal_closed_form():
    d = np.array([2.0, -1.0, 0.5])
    assert np.allclose(matrix_power(np.diag(d), 9), np.diag(d ** 9))


@pytest.mark.parametrize("bad_k", [-1, 2.0, "3", None, True])
def test_power_invalid_k(bad_k):
    with pytest.raises((ValueError, TypeError)):
        matrix_power(np.eye(2), bad_k)


def test_power_non_square():
    with pytest.raises(ValueError, match="vuông"):
        matrix_power(np.ones((2, 3)), 2)


# ---------- Dữ liệu không hợp lệ ----------
@pytest.mark.parametrize("bad", [
    [[1, 2], [3]],                 # hàng không đều
    [1, 2, 3],                     # 1 chiều
    [[[1]]],                       # 3 chiều
    [],                            # rỗng
    [[1.0, float("nan")], [1, 2]], # NaN
    [[1.0, float("inf")], [1, 2]], # inf
])
def test_invalid_shape_or_values(bad):
    with pytest.raises(ValueError):
        transpose(bad)


@pytest.mark.parametrize("bad", ["abc", [["a", "b"], ["c", "d"]], [[None, 1], [2, 3]],
                                 [[True, False], [False, True]], [[object(), 1], [2, 3]]])
def test_invalid_types(bad):
    with pytest.raises(TypeError):
        transpose(bad)


# ---------- Ràng buộc cài đặt (kiểm tra tĩnh bằng AST) ----------
def _ch1_tree():
    path = Path(mlmath.__file__).with_name("ch1.py")
    return ast.parse(path.read_text(encoding="utf-8"))


def test_static_no_matmul_operator():
    assert not [n for n in ast.walk(_ch1_tree()) if isinstance(n, ast.MatMult)]


def test_static_no_forbidden_numpy_calls():
    forbidden = {"dot", "matmul", "linalg", "einsum", "inner", "tensordot", "vdot", "eye"}
    used = {n.attr for n in ast.walk(_ch1_tree()) if isinstance(n, ast.Attribute)}
    assert not (used & forbidden), used & forbidden
    imports = [n for n in ast.walk(_ch1_tree()) if isinstance(n, ast.ImportFrom)]
    assert all("linalg" not in (n.module or "") for n in imports)
