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


def test_edge_cases_errors():
    # Hệ cơ sở phụ thuộc tuyến tính -> change_of_basis_matrix phải ném ValueError
    B_sing = np.array([[1.0, 2.0], [2.0, 4.0]])
    S_ok = np.eye(2)
    with pytest.raises(ValueError):
        change_of_basis_matrix(B_sing, S_ok)

    # Hệ vector phụ thuộc tuyến tính -> gram_schmidt phải ném ValueError
    V_dep = np.array([[1.0, 2.0], [1.0, 2.0], [0.0, 0.0]])
    with pytest.raises(ValueError):
        gram_schmidt(V_dep)

    # Ma trận không đối xứng -> Sylvester trả False & Jacobi ném ValueError
    A_nonsym = np.array([[1.0, 2.0], [0.0, 3.0]])
    is_pd, minors = check_sylvester(A_nonsym)
    assert is_pd is False and minors == []
    with pytest.raises(ValueError):
        orthogonal_diagonalization_jacobi(A_nonsym)


def test_plot_unit_balls_r2_saves_png(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from Cthucpp import plot_unit_balls_r2

    out_png = tmp_path / "unit_balls.png"
    plot_unit_balls_r2(p_values=[1, 2, 4, np.inf], save_path=str(out_png))
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_solver_systems_end_to_end(capsys):
    from Cthuc import Chapter2SolverSystem
    from Cthucp import Chapter2SolverPart2

    s1 = Chapter2SolverSystem()
    r_bad = s1.run({"task": "positive_definite_cholesky", "A": [[1.0, 2.0], [0.0, 1.0]]})
    assert r_bad["status"] == "invalid"

    s2 = Chapter2SolverPart2()
    r_diag = s2.run({"task": "orthogonal_diagonalization", "A": [[3.0, -2.0], [-2.0, 3.0]], "power_k": 3})
    assert r_diag["status"] == "solved"
    assert np.allclose(r_diag["result"]["A_k"], np.linalg.matrix_power([[3.0, -2.0], [-2.0, 3.0]], 3), atol=1e-6)


def test_linear_map_linearity_proof_example3():
    from Cthucp import verify_linearity

    f_lin = lambda v: [2 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]]
    ok, max_err = verify_linearity(f_lin, n=3, num_trials=30, seed=42)
    assert ok is True and max_err < 1e-12

    # Ánh xạ phi tuyến f(x, y, z) = (x^2, y + 1, z) phải bị từ chối
    f_nonlin = lambda v: [v[0] ** 2, v[1] + 1.0, v[2]]
    ok_bad, max_err_bad = verify_linearity(f_nonlin, n=3, num_trials=10, seed=42)
    assert ok_bad is False and max_err_bad > 1e-3


def test_sylvester_2x2_and_3x3_and_cholesky_symmetry():
    from Cthuc import cholesky_decomposition

    # 2x2 xác định dương (det1=2 > 0, det2=5 > 0)
    A2_pd = np.array([[2.0, 1.0], [1.0, 3.0]])
    is_pd, minors = check_sylvester(A2_pd)
    assert is_pd is True and np.allclose(minors, [2.0, 5.0])
    L2 = cholesky_decomposition(A2_pd)
    assert np.allclose(L2 @ L2.T, A2_pd, atol=1e-10)
    assert np.allclose(L2, np.linalg.cholesky(A2_pd), atol=1e-10)

    # 2x2 bán xác định dương (det2 = 0 -> không xác định dương chặt)
    A2_psd = np.array([[1.0, 2.0], [2.0, 4.0]])
    is_pd_psd, minors_psd = check_sylvester(A2_psd)
    assert is_pd_psd is False and np.isclose(minors_psd[-1], 0.0, atol=1e-10)

    # 2x2 bất định (det1 = 1 > 0, det2 = -3 < 0)
    A2_indef = np.array([[1.0, 2.0], [2.0, 1.0]])
    is_pd_indef, minors_indef = check_sylvester(A2_indef)
    assert is_pd_indef is False and minors_indef[1] < 0

    # 3x3 không xác định dương (det1=2, det2=3, det3=-15)
    A3_nonpd = np.array([[2.0, 1.0, 3.0], [1.0, 2.0, 3.0], [3.0, 3.0, 1.0]])
    is_pd_3, minors_3 = check_sylvester(A3_nonpd)
    assert is_pd_3 is False and minors_3[2] < 0

    # Ma trận không đối xứng phải bị cholesky_decomposition từ chối ngay cả khi gọi độc lập
    A_nonsym = np.array([[4.0, 100.0], [1.0, 9.0]])
    with pytest.raises(ValueError):
        cholesky_decomposition(A_nonsym)


def test_classical_vs_modified_gram_schmidt_orthogonality_loss():
    from Cthuc import gram_schmidt_modified

    # Ma trận Hilbert H_8 có số điều kiện ~ 1.5e10 -> CGS mất tính trực giao nghiêm trọng hơn MGS
    n = 8
    H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)], dtype=float)
    Q_cgs = gram_schmidt(H)
    Q_mgs = gram_schmidt_modified(H)

    err_cgs = float(np.linalg.norm(Q_cgs.T @ Q_cgs - np.eye(n), "fro"))
    err_mgs = float(np.linalg.norm(Q_mgs.T @ Q_mgs - np.eye(n), "fro"))

    # CGS mất trực giao rõ rệt (> 1e-4) và kém hơn MGS hàng nghìn lần
    assert err_cgs > 1e-4
    assert err_mgs < err_cgs * 1e-3


def test_change_of_basis_direction_not_swapped():
    B = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    S = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    P_B_to_S = change_of_basis_matrix(B, S)
    P_S_to_B = change_of_basis_matrix(S, B)

    # P(B -> S) và P(S -> B) là nghịch đảo của nhau và KHÔNG bằng nhau
    assert np.allclose(P_B_to_S @ P_S_to_B, np.eye(3), atol=1e-10)
    assert not np.allclose(P_B_to_S, P_S_to_B)

    # Kiểm chứng bất biến vector u trong cơ sở chính tắc: B @ [u]_B == S @ [u]_S
    u_S = np.array([2.0, -3.0, 5.0])
    u_B = transform_coordinates(P_B_to_S, u_S)
    assert np.allclose(B @ u_B, S @ u_S, atol=1e-10)