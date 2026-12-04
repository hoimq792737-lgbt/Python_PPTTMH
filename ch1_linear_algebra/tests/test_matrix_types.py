"""Kiểm thử Mục B: nhận dạng dạng ma trận. Ma trận được dựng bằng np.triu/np.tril/np.diag... (độc lập)."""
import numpy as np
import pytest

from mlmath import (is_diagonal, is_hermitian, is_identity, is_lower_triangular,
                    is_row_echelon, is_symmetric, is_upper_triangular)

RNG = np.random.default_rng(42)


# ---------- Bậc thang (ví dụ từ bài giảng) ----------
@pytest.mark.parametrize("M", [
    [[0, 3, 0], [0, 0, 0]],                    # bậc thang, có hàng 0 cuối
    [[0, 3, 0, 0], [0, 0, 0, 0]],
    [[0, -1, 9], [0, 0, 4]],
    [[1, 2, 3], [0, 4, 5], [0, 0, 6]],
    [[1, 2, 3, 4], [0, 0, 5, 6], [0, 0, 0, 7]],  # chữ nhật, bậc nhảy
    [[0, 0], [0, 0]],                          # ma trận 0
    [[5]],
])
def test_row_echelon_true(M):
    assert is_row_echelon(M)


@pytest.mark.parametrize("M", [
    [[0, 0, 0], [1, 2, 3]],            # hàng 0 nằm trên hàng khác 0
    [[1, 2], [1, 3]],                  # hai pivot cùng cột
    [[0, 1], [1, 0]],                  # pivot hàng dưới nằm trái hàng trên
    [[1, 2, 3], [0, 4, 5], [0, 6, 7]], # hai hàng cùng cột pivot
    [[1, 0], [0, 0], [0, 1]],          # hàng 0 xen giữa
])
def test_row_echelon_false(M):
    assert not is_row_echelon(M)


def test_row_echelon_tolerance():
    M = [[1.0, 2.0], [1e-13, 3.0]]
    # Khi coi 1e-13 ≈ 0: hàng 2 = [0, 3] ⇒ pivot ở cột 2, bên phải pivot cột 1 ⇒ bậc thang.
    assert is_row_echelon(M, tol=1e-9) is True
    # Với tol = 0 phần tử 1e-13 là khác 0 ⇒ hai pivot cùng cột 1 ⇒ KHÔNG bậc thang.
    assert is_row_echelon(M, tol=0.0) is False
    # Mặc định (tol=None) coi nhiễu 1e-13 là 0.
    assert is_row_echelon(M) is True


# ---------- Tam giác ----------
@pytest.mark.parametrize("n", [1, 2, 4, 6])
def test_upper_lower_diagonal_built_with_numpy(n):
    B = RNG.normal(size=(n, n)) + 5
    U, L, D = np.triu(B), np.tril(B), np.diag(np.diag(B))
    assert is_upper_triangular(U) and not (n > 1 and is_lower_triangular(U))
    assert is_lower_triangular(L) and not (n > 1 and is_upper_triangular(L))
    assert is_diagonal(D) and is_upper_triangular(D) and is_lower_triangular(D)
    if n > 1:
        assert not is_diagonal(U) and not is_diagonal(L)


def test_triangular_fixed():
    assert is_upper_triangular([[1, 2, 3], [0, 4, 5], [0, 0, 6]])
    assert not is_upper_triangular([[1, 2, 3], [0, 4, 5], [0, 1, 6]])
    assert is_lower_triangular([[1, 0, 0], [2, 3, 0], [4, 5, 6]])
    assert not is_lower_triangular([[1, 0, 1], [2, 3, 0], [4, 5, 6]])


def test_zero_and_identity_matrices():
    Z, I = np.zeros((4, 4)), np.eye(4)
    for f in (is_upper_triangular, is_lower_triangular, is_diagonal, is_symmetric, is_hermitian):
        assert f(Z) and f(I)
    assert is_identity(I) and not is_identity(Z) and not is_identity(2 * I)


def test_non_square_is_never_square_type():
    A = np.ones((2, 3))
    for f in (is_upper_triangular, is_lower_triangular, is_diagonal, is_symmetric, is_hermitian, is_identity):
        assert f(A) is False


# ---------- Đối xứng / Hermitian ----------
def test_symmetric():
    B = RNG.normal(size=(5, 5))
    S = B + B.T
    assert is_symmetric(S) and is_hermitian(S)
    assert not is_symmetric(B)
    assert not is_symmetric([[1, 2], [3, 1]])


def test_hermitian_vs_symmetric_complex():
    H = np.array([[2, 1 - 1j], [1 + 1j, 3]])        # Hermitian, KHÔNG đối xứng
    assert is_hermitian(H) and not is_symmetric(H)
    S = np.array([[2, 1 - 1j], [1 - 1j, 3]])        # đối xứng phức, KHÔNG Hermitian
    assert is_symmetric(S) and not is_hermitian(S)
    B = RNG.normal(size=(4, 4)) + 1j * RNG.normal(size=(4, 4))
    assert is_hermitian(B + B.conj().T)
    assert not is_hermitian(B)


def test_hermitian_requires_real_diagonal():
    assert not is_hermitian([[1j, 0], [0, 1]])
    assert is_hermitian([[1, 0], [0, 1]])


def test_relations_diagonal_implies_symmetric():
    D = np.diag(RNG.normal(size=5))
    assert is_diagonal(D) and is_symmetric(D) and is_hermitian(D)


# ---------- Dung sai số thực ----------
def test_tolerance_accepts_rounding_noise():
    B = RNG.normal(size=(4, 4))
    S = B + B.T
    S_noisy = S + 1e-12 * RNG.normal(size=(4, 4))   # nhiễu làm tròn
    assert is_symmetric(S_noisy)
    assert not is_symmetric(S_noisy, tol=0.0)
    U = np.triu(B) + 1e-13 * np.tril(np.ones((4, 4)), -1)
    assert is_upper_triangular(U)


def test_tolerance_rejects_real_difference():
    B = RNG.normal(size=(4, 4))
    S = B + B.T
    S[0, 1] += 1e-3
    assert not is_symmetric(S)
    assert is_symmetric(S, tol=1e-2)


def test_tolerance_invalid():
    with pytest.raises(ValueError):
        is_symmetric(np.eye(2), tol=-1.0)


def test_matrix_types_invalid_input():
    with pytest.raises(ValueError):
        is_diagonal([[1, np.nan], [0, 1]])
    with pytest.raises(TypeError):
        is_symmetric([["a", "b"], ["b", "a"]])
