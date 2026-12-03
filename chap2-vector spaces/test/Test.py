import numpy as np
import pytest
import scipy.linalg as sla
from sklearn.decomposition import PCA

from Cthucpp import (
    analyze_vector_system,
    characteristic_polynomial,
    cholesky_hermitian,
    eigenspace_basis,
    solve_custom_basic_p2x,
    verify_same_span,
)
from Cthucp import (
    im_and_ker_basis,
    linear_map_change_basis,
    matrix_power_diag,
    orthogonal_diagonalization_jacobi,
    pca_from_scratch,
    standard_matrix_of_linear_map,
)
from Cthuc import (
    change_of_basis_matrix,
    check_sylvester,
    frobenius_norm,
    gram_schmidt,
    transform_coordinates,
    vector_norm,
)


def test_vector_system_rank_and_basis():
    V = np.array([
        [1.0, 0.0, 1.0, 0.0],
        [1.0, 1.0, 2.0, 0.0],
        [0.0, 1.0, 1.0, 1.0],
    ])
    info = analyze_vector_system(V)
    assert info["is_linearly_independent"] is False
    assert info["rank"] == np.linalg.matrix_rank(V) == 3
    assert info["extracted_basis"].shape == (3, 3)
    assert np.linalg.matrix_rank(info["extracted_basis"]) == 3


def test_norms_vs_numpy():
    x = np.array([3.0, -4.0, 12.0])
    A = np.array([[1.0, -2.0], [3.0, 4.0]])
    assert np.isclose(vector_norm(x, 2), np.linalg.norm(x, 2))
    assert np.isclose(vector_norm(x, np.inf), np.linalg.norm(x, np.inf))
    assert np.isclose(vector_norm(x, 3), np.linalg.norm(x, 3))
    assert np.isclose(frobenius_norm(A), np.linalg.norm(A, "fro"))


def test_change_of_basis_vd2():
    B = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float)
    S = np.array([[1, 0, 0], [2, 1, 0], [3, 0, 1]], dtype=float)
    u_S = np.array([2.0, -3.0, 5.0])

    P = change_of_basis_matrix(B, S)
    u_B = transform_coordinates(P, u_S)

    assert np.allclose(P, np.linalg.inv(B) @ S, atol=1e-8)
    assert np.allclose(u_B, np.array([6.0, -4.0, 5.0]), atol=1e-8)


def test_gram_schmidt_ortho_and_same_span():
    V = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=float)
    Q = gram_schmidt(V)
    Q_oracle, _ = np.linalg.qr(V)

    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-8)
    assert verify_same_span(V, Q) is True
    assert np.allclose(np.abs(Q), np.abs(Q_oracle), atol=1e-8)


def test_linear_map_im_ker_and_change_basis():
    f = lambda v: [2 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]]
    A = standard_matrix_of_linear_map(f, n=3)
    im_b, ker_b = im_and_ker_basis(A)

    assert im_b.shape[1] + ker_b.shape[1] == 3
    assert im_b.shape[1] == np.linalg.matrix_rank(A)
    assert ker_b.shape[1] == sla.null_space(A).shape[1]

    A2 = np.array([[1.0, 1.0], [-2.0, 4.0]])
    P = np.array([[1.0, 1.0], [1.0, 2.0]])
    A2_new = linear_map_change_basis(A2, P)
    assert np.allclose(A2_new, np.linalg.inv(P) @ A2 @ P, atol=1e-8)


def test_char_poly_eigenspace_and_ortho_diag():
    B = np.array([[3, -2, 0], [-2, 3, 0], [0, 0, 5]], dtype=float)

    p_custom = characteristic_polynomial(B)
    p_oracle = ((-1) ** 3) * np.poly(B)
    assert np.allclose(p_custom, p_oracle, atol=1e-8)

    N_5 = eigenspace_basis(B, lam=5.0)
    assert N_5.shape[1] == 2
    assert np.allclose(B @ N_5, 5.0 * N_5, atol=1e-8)

    eigvals, P = orthogonal_diagonalization_jacobi(B)
    w_oracle, _ = np.linalg.eigh(B)
    assert np.allclose(eigvals, w_oracle[::-1], atol=1e-8)
    assert np.isclose(np.sum(eigvals), np.trace(B), atol=1e-8)
    assert np.isclose(np.prod(eigvals), np.linalg.det(B), atol=1e-8)
    assert np.allclose(matrix_power_diag(B, 4), np.linalg.matrix_power(B, 4), atol=1e-6)


def test_sylvester_and_cholesky_real_and_hermitian():
    A_real = np.array([[4, 2, -2], [2, 10, 2], [-2, 2, 5]], dtype=float)
    is_pd, _ = check_sylvester(A_real)
    assert is_pd is True
    L_real = cholesky_hermitian(A_real)
    assert np.allclose(L_real, np.linalg.cholesky(A_real), atol=1e-8)

    A_complex = np.array([[4.0, 1.0 - 1j], [1.0 + 1j, 3.0]], dtype=complex)
    L_complex = cholesky_hermitian(A_complex)
    assert np.allclose(L_complex @ L_complex.conj().T, A_complex, atol=1e-8)
    assert np.allclose(L_complex, np.linalg.cholesky(A_complex), atol=1e-8)

    A_bad = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError):
        cholesky_hermitian(A_bad)


def test_pca_vs_sklearn():
    rng = np.random.default_rng(42)
    t = rng.normal(0, 3, size=80)
    X = np.column_stack([t, 2 * t + rng.normal(0, 0.5, 80), -0.5 * t + rng.normal(0, 0.2, 80)])

    custom = pca_from_scratch(X, k=2)
    oracle = PCA(n_components=2).fit(X)
    assert np.allclose(custom["explained_variance_ratio"], oracle.explained_variance_ratio_, atol=1e-6)


def test_custom_basic_p2x():
    res = solve_custom_basic_p2x()
    assert np.allclose(res["char_poly_desc"], np.array([-1.0, 6.0, -12.0, 8.0]), atol=1e-8)
    assert res["eigenspace_lam2"].shape == (3, 1)
    assert res["system_S_analysis"]["is_linearly_independent"] is False
    assert res["system_S_analysis"]["dimension"] == 3