"""Bộ chạy thử & đối chiếu Oracle cho toàn bộ cụm module giải toán `solvers/`.

Chạy trực tiếp từ terminal:
    python3 -m solvers.runner
Hoặc gọi từ `app.py` để kiểm chứng nhanh toàn bộ các nguồn bài toán của 5 chương.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, List

import numpy as np
from scipy import optimize, special, stats
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import CategoricalNB
import sympy as sp

from . import ch1_linear_algebra as ch1
from . import ch2_vector_spaces as ch2
from . import ch3_matrix_calculus as ch3
from . import ch4_probability as ch4
from . import ch5_optimization as ch5
from . import ch6_estimation as ch6


@dataclass
class CheckResult:
    chapter: str
    task_name: str
    passed: bool
    duration_ms: float
    summary: str
    oracle_detail: str


def _run_case(chapter: str, task_name: str, fn: Callable[[], tuple[bool, str, str]]) -> CheckResult:
    t0 = time.perf_counter()
    try:
        ok, summary, oracle = fn()
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return CheckResult(
            chapter=chapter,
            task_name=task_name,
            passed=False,
            duration_ms=elapsed,
            summary=f"EXCEPTION: {type(exc).__name__}: {exc}",
            oracle_detail="Không hoàn tất do lỗi runtime",
        )
    elapsed = (time.perf_counter() - t0) * 1000.0
    return CheckResult(
        chapter=chapter,
        task_name=task_name,
        passed=bool(ok),
        duration_ms=elapsed,
        summary=summary,
        oracle_detail=oracle,
    )


# ---------------------------------------------------------------------------
# Kiểm chứng Chương 1
# ---------------------------------------------------------------------------
def _check_ch1_core() -> tuple[bool, str, str]:
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
    d_lap = float(ch1.det_laplace(A))
    d_gauss = float(ch1.det_gauss(A))
    inv_gj = ch1.inverse_gj(A)
    inv_adj = ch1.inverse_adj(A)
    inv_np = np.linalg.inv(A)
    ok = (
        math.isclose(d_lap, 2.0, abs_tol=1e-12)
        and math.isclose(d_gauss, float(np.linalg.det(A)), abs_tol=1e-12)
        and np.allclose(inv_gj, inv_np, atol=1e-12)
        and np.allclose(inv_adj, inv_np, atol=1e-12)
    )
    err = float(np.max(np.abs(inv_gj - inv_np)))
    return ok, f"det={d_gauss:.4f}, rank={ch1.rank(A)}", f"|inv_gj - np.linalg.inv|_max = {err:.2e}"


def _check_ch1_problems() -> tuple[bool, str, str]:
    p3 = ch1.solve_parametric_3x3()
    p4 = ch1.solve_matrix_equation_XA_At_B(
        [[2, 1, 0], [0, 3, 1], [1, 0, 2]],
        [[1, 2, 3], [0, 1, 4], [5, 6, 0]],
    )
    p_custom = ch1.solve_parametric_4x4()
    X, y = ch1.make_house_price_data()
    w = ch1.fit_normal_equations(X, y)
    w_ref = np.linalg.lstsq(X, y, rcond=None)[0]
    ok = (
        np.allclose(p3["coeffs"], [-2, 3, 0, -1])
        and p4["residual"] < 1e-12
        and math.isclose(p_custom["m0"], 4.0)
        and p_custom["info_unique"].status == "unique"
        and p_custom["info_infinite"].status == "infinite"
        and p_custom["info_none"].status == "none"
        and np.allclose(w, w_ref, atol=1e-9)
    )
    return (
        ok,
        f"m0(4x4)={p_custom['m0']:.1f}, OLS R²={ch1.r_squared(y, ch1.predict_linear(X, w)):.4f}",
        f"|w - lstsq|_max = {np.max(np.abs(w - w_ref)):.2e}",
    )


# ---------------------------------------------------------------------------
# Kiểm chứng Chương 2
# ---------------------------------------------------------------------------
def _check_ch2_basis_gs_chol() -> tuple[bool, str, str]:
    B = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float)
    S = np.array([[1, 0, 0], [2, 1, 0], [3, 0, 1]], dtype=float)
    u_S = np.array([2.0, -3.0, 5.0])
    P = ch2.change_of_basis_matrix(B, S)
    u_B = ch2.transform_coordinates(P, u_S)

    V = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=float)
    Q = ch2.gram_schmidt(V)
    Q_qr, _ = np.linalg.qr(V)

    A_pd = np.array([[4, 2, -2], [2, 10, 2], [-2, 2, 5]], dtype=float)
    is_pd, _ = ch2.check_sylvester(A_pd)
    L = ch2.cholesky_decomposition(A_pd)

    A_c = np.array([[4.0, 1.0 - 1j], [1.0 + 1j, 3.0]], dtype=complex)
    L_c = ch2.cholesky_hermitian(A_c)

    ok = (
        np.allclose(P, np.linalg.inv(B) @ S, atol=1e-10)
        and np.allclose(u_B, [6.0, -4.0, 5.0], atol=1e-10)
        and np.allclose(Q.T @ Q, np.eye(3), atol=1e-10)
        and np.allclose(np.abs(Q), np.abs(Q_qr), atol=1e-8)
        and ch2.verify_same_span(V, Q)
        and is_pd
        and np.allclose(L, np.linalg.cholesky(A_pd), atol=1e-10)
        and np.allclose(L_c, np.linalg.cholesky(A_c), atol=1e-10)
    )
    return (
        ok,
        f"[u]_B={np.round(u_B, 2).tolist()}, Sylvester={is_pd}",
        "Khớp np.linalg.inv, np.linalg.qr, np.linalg.cholesky (thực & Hermitian)",
    )


def _check_ch2_map_diag_pca() -> tuple[bool, str, str]:
    f = lambda v: [2 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]]
    A_map = ch2.standard_matrix_of_linear_map(f, 3)
    im_b, ker_b = ch2.im_and_ker_basis(A_map)

    B_sym = np.array([[3, -2, 0], [-2, 3, 0], [0, 0, 5]], dtype=float)
    p_char = ch2.characteristic_polynomial(B_sym)
    eigvals, P_orth = ch2.orthogonal_diagonalization_jacobi(B_sym)
    B4 = ch2.matrix_power_diag(B_sym, 4)

    rng = np.random.default_rng(42)
    t = rng.normal(0, 3, size=80)
    X_3d = np.column_stack([t, 2 * t + rng.normal(0, 0.5, 80), -0.5 * t + rng.normal(0, 0.2, 80)])
    pca_my = ch2.pca_from_scratch(X_3d, k=2)
    pca_sk = PCA(n_components=2).fit(X_3d)
    p2x = ch2.solve_custom_basic_p2x()

    ok = (
        im_b.shape[1] + ker_b.shape[1] == 3
        and np.allclose(p_char, ((-1) ** 3) * np.poly(B_sym), atol=1e-8)
        and np.allclose(eigvals, np.linalg.eigh(B_sym)[0][::-1], atol=1e-8)
        and np.allclose(B4, np.linalg.matrix_power(B_sym, 4), atol=1e-6)
        and np.allclose(pca_my["explained_variance_ratio"], pca_sk.explained_variance_ratio_, atol=1e-6)
        and p2x["eigenspace_lam2"].shape == (3, 1)
    )
    return (
        ok,
        f"dim(Im)={im_b.shape[1]}, eig={np.round(eigvals, 2).tolist()}, PCA var={np.sum(pca_my['explained_variance_ratio'])*100:.1f}%",
        "Khớp np.poly, np.linalg.eigh, matrix_power & sklearn.PCA",
    )


# ---------------------------------------------------------------------------
# Kiểm chứng Chương 3
# ---------------------------------------------------------------------------
def _check_ch3_symbolic() -> tuple[bool, str, str]:
    x, y, z = sp.symbols("x y z", real=True)
    f1, f2, f3 = sp.symbols("f1 f2 f3", real=True)
    tay = ch3.taylor_expansion(sp.sin(x), x, point=0, order=3, include_remainder=True, eval_at=0.5)
    ext = ch3.analyze_scalar_extrema(x**3 - 3 * x * y + y**3, [x, y])
    prod = ch3.product_rule_vector(sp.Matrix([x, x + y, y]), sp.Matrix([x, x - y, y]), [x, y])
    chain = ch3.chain_rule_composition(sp.Matrix([y, z, x]), [x, y, z], sp.Matrix([f1 + f3, f2 - f3]), [f1, f2, f3])

    ok = (
        sp.simplify(tay["polynomial"] - (x - x**3 / 6)) == 0
        and len(ext["stationary_points"]) == 2
        and prod["matches_direct"]
        and chain["matches_direct"]
    )
    return (
        ok,
        f"Taylor sin(x)={tay['polynomial']}, {len(ext['stationary_points'])} điểm dừng cho x³-3xy+y³",
        "Quy tắc tích & quy tắc chuỗi khớp tính trực tiếp 100%",
    )


def _check_ch3_matrix_grads() -> tuple[bool, str, str]:
    A = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    A_sq = np.array([[2.0, 1.0], [3.0, 4.0]])
    b = np.array([4.0, 1.0, 2.0])
    x0 = np.array([1.0, -1.0])
    a_v = np.array([1.0, 2.0])
    b_v = np.array([-1.0, 3.0])
    X_sq = np.array([[3.0, 1.0], [2.0, 4.0]])
    B_mat = np.array([[1.0, 0.0], [2.0, -1.0], [0.0, 3.0]])

    checks = [
        ch3.verify_common_gradient("a^T x", a=a_v, x=x0),
        ch3.verify_common_gradient("x^T A x", A=A_sq, x=x0),
        ch3.verify_common_gradient("||Ax - b||_2^2", A=A, b=b, x=x0),
        ch3.verify_common_gradient("a^T x x^T b", a=a_v, b=b_v, x=x0),
        ch3.verify_common_gradient("trace(A X)", A=A_sq, X=X_sq),
        ch3.verify_common_gradient("a^T X b", a=a_v, b=b_v, X=X_sq),
        ch3.verify_common_gradient("||X||_F^2", X=X_sq),
        ch3.verify_common_gradient("trace(X^T A X)", A=A_sq, X=X_sq),
        ch3.verify_common_gradient("det(X)", X=X_sq),
        ch3.verify_common_gradient("||AX - B||_F^2", A=A, B=B_mat, X=X_sq),
    ]
    max_err = max(c["max_abs_error"] for c in checks if c["max_abs_error"] is not None)
    ok = max_err < 1e-6
    return ok, f"Đã kiểm tra {len(checks)}/10 dạng hàm vô hướng mục 3.6", f"Sai số max (giải tích vs sai phân trung tâm) = {max_err:.2e}"


# ---------------------------------------------------------------------------
# Kiểm chứng Chương 4
# ---------------------------------------------------------------------------
def _check_ch4_comb_dist_bayes() -> tuple[bool, str, str]:
    log_c = float(ch4.combination(2000, 1000, use_log=True))
    log_c_ora = float(special.gammaln(2001) - 2.0 * special.gammaln(1001))
    b_p = ch4.binomial_prob(3, 10, 0.3)
    h_p = ch4.hypergeometric_prob(2, 20, 5, 4)
    n_cdf = float(ch4.normal_cdf(1.96, 0.0, 1.0))
    mc = ch4.simulate_bayes_monte_carlo([0.5, 0.3, 0.2], [0.02, 0.03, 0.05], n_samples=60_000, seed=42)
    ok = (
        math.isclose(log_c, log_c_ora, rel_tol=1e-12)
        and math.isclose(b_p, float(stats.binom.pmf(3, 10, 0.3)), abs_tol=1e-12)
        and math.isclose(h_p, float(stats.hypergeom.pmf(2, 20, 5, 4)), abs_tol=1e-12)
        and math.isclose(n_cdf, float(stats.norm.cdf(1.96)), abs_tol=1e-12)
        and float(mc["max_abs_err_posterior"]) < 0.025
    )
    return (
        ok,
        f"ln C(2000,1000)={log_c:.2f}, Φ(1.96)={n_cdf:.6f}, P(B)={mc['exact_p_b']:.4f}",
        f"Khớp scipy.special/stats; Bayes MC max err = {mc['max_abs_err_posterior']:.4f}",
    )


def _check_ch4_rv_mvn_nb() -> tuple[bool, str, str]:
    risk = ch4.compare_equal_mean_risk([-10, 10, 30], [0.2, 0.6, 0.2], [-30, 10, 50], [0.25, 0.5, 0.25])
    opt = ch4.optimize_portfolio_weight([0, 1], [0, 1, 2], [[0.10, 0.20, 0.10], [0.20, 0.30, 0.10]])
    med = ch4.sequential_medical_bayes(0.01, 0.99, 0.95, n_positive_tests=2, n_monte_carlo=80_000, seed=42)

    X_tr, y_tr, X_te, min_cats = ch4.get_weather_play_dataset()
    clf = ch4.CategoricalNaiveBayes(alpha=1.0, min_categories=min_cats).fit(X_tr, y_tr)
    sk_clf = CategoricalNB(alpha=1.0, min_categories=list(min_cats)).fit(X_tr, y_tr)
    nb_diff = float(np.max(np.abs(clf.predict_proba(X_te) - sk_clf.predict_proba(X_te))))

    cov_true = np.array([[4.0, 1.2], [1.2, 3.0]])
    L = ch4.cholesky_decomposition(cov_true)
    ok = (
        risk["safer_option"] == "A"
        and math.isclose(opt["optimal_s"], 53.0 / 81.0, abs_tol=1e-12)
        and math.isclose(float(med["analytic_disease_prob_by_step"][1]), 99.0 / 124.0, abs_tol=1e-12)
        and nb_diff < 1e-12
        and np.allclose(L @ L.T, cov_true, atol=1e-12)
    )
    return (
        ok,
        f"s*={opt['optimal_s']:.5f}, P(D|+,+)={med['analytic_disease_prob_by_step'][1]:.4f}",
        f"|NaiveBayes - sklearn.CategoricalNB|_max = {nb_diff:.2e}",
    )


# ---------------------------------------------------------------------------
# Kiểm chứng Chương 6
# ---------------------------------------------------------------------------
def _check_ch6_quantiles_stats_ci() -> tuple[bool, str, str]:
    q_err = max(
        abs(ch6.normal_ppf(0.975) - float(stats.norm.ppf(0.975))),
        abs(ch6.student_t_ppf(0.975, 24) - float(stats.t.ppf(0.975, 24))),
        abs(ch6.chi2_ppf(0.975, 24) - float(stats.chi2.ppf(0.975, 24))),
    )
    st = ch6.raw_sample_stats([2, 4, 4, 4, 6])
    cov = ch6.simulate_ci_coverage(confidence=0.95, n_simulations=10_000, seed=42)
    ok = (
        q_err < 1e-10
        and math.isclose(float(st["mean"]), 4.0)
        and math.isclose(float(st["s2_unbiased"]), float(np.var([2, 4, 4, 4, 6], ddof=1)))
        and 0.935 <= cov["mean_unknown_student_two_sided"] <= 0.965
        and 0.935 <= cov["variance_chi2_two_sided"] <= 0.965
    )
    return (
        ok,
        f"CI coverage Student={cov['mean_unknown_student_two_sided']:.4f}, Chi2={cov['variance_chi2_two_sided']:.4f}",
        f"Sai số phân vị (z, t, chi2) vs scipy.stats = {q_err:.2e}",
    )


def _check_ch6_ols_mle_map_ml() -> tuple[bool, str, str]:
    ols_p = ch6.ols_polynomial_fit([1, 2, 3, 4], [3, 5, 6, 10], degree=1)
    ols_diff = float(np.max(np.abs(ols_p["coefficients_asc"] - ols_p["coefficients_grad_asc"])))

    rng = np.random.default_rng(42)
    m_n = ch6.mle_normal_1d(rng.normal(3.5, 2.0, size=200), verify_numeric=True)
    mle_diff = abs(float(m_n["mu_mle"]) - float(m_n["mu_numeric"]))
    mb = ch6.map_beta_bernoulli(15, 20, alpha=4.0, beta=4.0)

    # Đối chiếu Ridge-MAP vs sklearn Ridge
    X_r = rng.normal(size=(40, 3))
    y_r = X_r @ np.array([1.5, -2.0, 0.5]) + 1.0 + rng.normal(0, 0.3, size=40)
    rr = ch6.linear_regression_mle_map_ridge(X_r, y_r, noise_sigma2=1.0, prior_tau2=0.5, fit_intercept=True)
    sk_ridge = Ridge(alpha=rr["lambda_ridge"], fit_intercept=True).fit(X_r, y_r)
    ridge_ref = np.concatenate([[sk_ridge.intercept_], sk_ridge.coef_])
    ridge_diff = float(np.max(np.abs(rr["beta_map"] - ridge_ref)))

    # Đối chiếu GaussianGenerativeClassifier vs sklearn QDA trên Iris
    iris = load_iris()
    ggc = ch6.GaussianGenerativeClassifier(unbiased_cov=False, reg_eps=0.0).fit(iris.data, iris.target)
    qda = QuadraticDiscriminantAnalysis().fit(iris.data, iris.target)
    qda_diff = float(np.max(np.abs(ggc.predict_proba(iris.data) - qda.predict_proba(iris.data))))
    acc = float(np.mean(ggc.predict(iris.data) == iris.target))

    ok = (
        ols_diff < 1e-6
        and mle_diff < 1e-4
        and math.isclose(mb["theta_map"], (15 + 4 - 1) / (20 + 4 + 4 - 2), abs_tol=1e-12)
        and ridge_diff < 1e-8
        and qda_diff < 1e-8
    )
    return (
        ok,
        f"Iris GGC acc={acc*100:.2f}%, MAP Beta={mb['theta_map']:.4f}",
        f"|Ridge-MAP vs sklearn|={ridge_diff:.2e}, |GGC vs QDA|={qda_diff:.2e}",
    )


# ---------------------------------------------------------------------------
# Kiểm chứng Chương 5
# ---------------------------------------------------------------------------
def _check_ch5_convex_gd_newton_lagrange() -> tuple[bool, str, str]:
    ok_conv, _, _ = ch5.convexity_hessian_scan(lambda z: z[0] ** 2 + 2 * z[1] ** 2, 2)
    ok_nonconv, _, _ = ch5.convexity_hessian_scan(lambda z: np.sin(z[0]) + z[1] ** 2, 2)
    basic = ch5.solve_custom_basic()
    gd, nt = basic["gradient_descent"], basic["newton"]
    lag = ch5.solve_lagrange_quadratic([[2.0, 0.0], [0.0, 1.0]], [0.0, 0.0], 1.0)

    ok = (
        ok_conv
        and (not ok_nonconv)
        and gd["converged"]
        and nt["converged"]
        and np.allclose(gd["x"], [2.0, -1.0], atol=1e-5)
        and np.allclose(nt["x"], [2.0, -1.0], atol=1e-8)
        and np.allclose(lag["x"], [1.0 / 3.0, 2.0 / 3.0], atol=1e-10)
        and lag["kkt_stationarity_err"] < 1e-12
        and lag["kkt_constraint_err"] < 1e-12
    )
    return (
        ok,
        f"GD={gd['iterations']} vòng, Newton={nt['iterations']} vòng, Lagrange x=({lag['x'][0]:.3f}, {lag['x'][1]:.3f})",
        f"KKT residual = {lag['kkt_stationarity_err']:.2e}; Hessian scan bắt đúng hàm không lồi",
    )


def _check_ch5_lp_qp_logistic() -> tuple[bool, str, str]:
    pub = ch5.solve_publisher_transport()
    tr = ch5.solve_transportation([[4, 6, 8], [5, 3, 7]], [30, 40], [20, 25, 25])
    cut = ch5.solve_cutting_stock([[2, 1, 0], [0, 1, 2]], [8, 6], [1, 2, 1])
    qp = ch5.nearest_point_on_polytope([6, 5], [[1, 0], [-1, 0], [0, 1], [0, -1]], [4, 0, 3, 0], x0=[2, 2])

    ml = ch5.solve_custom_ml()
    X = np.array([[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [4.5]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    X1 = np.column_stack([np.ones(len(X)), X])

    def _loss_scipy(w: np.ndarray) -> float:
        p = 1.0 / (1.0 + np.exp(-np.clip(X1 @ w, -30.0, 30.0)))
        return -float(np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))) + 0.005 * float(np.sum(w[1:] ** 2))

    opt_ref = optimize.minimize(_loss_scipy, np.zeros(2), method="BFGS")
    w_diff = float(np.max(np.abs(ml["weights"] - opt_ref.x)))

    ok = (
        math.isclose(pub["value"], 64000.0, abs_tol=1e-6)
        and pub["feasible"]
        and math.isclose(tr["value"], 340.0, abs_tol=1e-6)
        and math.isclose(cut["waste"], 7.0, abs_tol=1e-6)
        and np.allclose(qp["x"], [4.0, 3.0], atol=1e-5)
        and math.isclose(qp["distance"], math.sqrt(8.0), abs_tol=1e-5)
        and ml["converged"]
        and w_diff < 1e-3
    )
    return (
        ok,
        f"LP={pub['value']:.0f}, Vận tải={tr['value']:.0f}, Cắt={cut['waste']:.0f}, QP d={qp['distance']:.4f}",
        f"|Logistic w - scipy.minimize|_max = {w_diff:.2e}",
    )


def run_all_checks() -> List[CheckResult]:
    """Chạy toàn bộ 12 nhóm kiểm chứng phủ 6 chương và trả về danh sách kết quả."""
    cases = [
        ("Chương 1", "1A. Ma trận lõi (Det Laplace/Gauss, Rank, Nghịch đảo GJ & Adj)", _check_ch1_core),
        ("Chương 1", "1B. Bài giảng 3-4, Tham số 4×4 & Hồi quy Phương trình chuẩn", _check_ch1_problems),
        ("Chương 2", "2A. Đổi cơ sở, Gram–Schmidt, Sylvester & Cholesky (Thực/Hermitian)", _check_ch2_basis_gs_chol),
        ("Chương 2", "2B. Ánh xạ tuyến tính, Đa thức đặc trưng, Jacobi & PCA vs sklearn", _check_ch2_map_diag_pca),
        ("Chương 3", "3A. Taylor, Cực trị Hessian/Δ, Quy tắc Tích & Quy tắc Chuỗi", _check_ch3_symbolic),
        ("Chương 3", "3B. 10 công thức đạo hàm ma trận (3.6) vs Numerical Gradient", _check_ch3_matrix_grads),
        ("Chương 4", "4A. Tổ hợp log-space, 5 phân phối & Bayes Monte Carlo", _check_ch4_comb_dist_bayes),
        ("Chương 4", "4B. Rời rạc, Danh mục s*, Y khoa Bayes & Naive Bayes vs sklearn", _check_ch4_rv_mvn_nb),
        ("Chương 5", "5A. Kiểm tra lồi (Hessian scan), GD/Newton & Nhân tử Lagrange (KKT)", _check_ch5_convex_gd_newton_lagrange),
        ("Chương 5", "5B. QHTT (NXB/Vận tải/Cắt), QP Thuyền đến đảo & Logistic L2 vs SciPy", _check_ch5_lp_qp_logistic),
        ("Chương 6", "6A. Phân vị tự cài (z, t, χ²), Đặc trưng mẫu & Độ phủ CI 10,000 mẫu", _check_ch6_quantiles_stats_ci),
        ("Chương 6", "6B. OLS, MLE, MAP Beta–Bernoulli, Ridge-MAP & GGC (Iris vs QDA)", _check_ch6_ols_mle_map_ml),
    ]
    return [_run_case(ch, name, fn) for ch, name, fn in cases]


def main() -> None:
    results = run_all_checks()
    print("=" * 88)
    print("KIỂM CHỨNG TOÀN BỘ CỤM FILE SOLVERS (CHƯƠNG 1, 2, 3, 4, 5, 6)")
    print("=" * 88)
    passed = 0
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        if r.passed:
            passed += 1
        print(f"[{tag}] ({r.duration_ms:6.1f} ms) {r.chapter} | {r.task_name}")
        print(f"       Kết quả : {r.summary}")
        print(f"       Oracle  : {r.oracle_detail}")
    print("-" * 88)
    print(f"TỔNG KẾT: {passed}/{len(results)} nhóm kiểm chứng ĐẠT.")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
