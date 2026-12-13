"""Bộ kiểm thử hợp nhất cho cụm module `solvers/` (6 chương) và giao diện Streamlit `app.py`."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
from scipy import optimize, special, stats
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import CategoricalNB
from streamlit.testing.v1 import AppTest

from solvers import (
    ch1_linear_algebra as ch1,
    ch2_vector_spaces as ch2,
    ch3_matrix_calculus as ch3,
    ch4_probability as ch4,
    ch5_optimization as ch5,
    ch6_estimation as ch6,
)
from solvers.runner import run_all_checks


def test_runner_all_12_groups_pass() -> None:
    results = run_all_checks()
    assert len(results) == 12
    failed = [r for r in results if not r.passed]
    assert not failed, f"Các nhóm kiểm chứng thất bại: {failed}"


def test_ch1_unified_core_and_applications() -> None:
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
    assert math.isclose(float(ch1.det_laplace(A)), 2.0, abs_tol=1e-12)
    assert math.isclose(float(ch1.det_gauss(A)), 2.0, abs_tol=1e-12)
    assert ch1.rank(A) == 3
    assert np.allclose(ch1.inverse_gj(A), np.linalg.inv(A), atol=1e-12)
    assert np.allclose(ch1.inverse_adj(A), np.linalg.inv(A), atol=1e-12)
    assert ch1.inverse_residual(A, ch1.inverse_gj(A)) < 1e-12

    types = ch1.classify_matrix_types(np.eye(3))
    assert all(types.values())

    p4 = ch1.solve_parametric_4x4()
    assert p4["m0"] == pytest.approx(4.0)
    assert p4["info_unique"].status == "unique"
    assert p4["info_infinite"].status == "infinite"
    assert p4["info_none"].status == "none"

    X, y = ch1.make_house_price_data()
    w = ch1.fit_normal_equations(X, y)
    assert np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-9)


def test_ch2_unified_all_features() -> None:
    solver = ch2.Chapter2Solver()
    res_basis = solver.solve(
        {
            "task": "change_of_basis",
            "B": [[1, 1, 0], [0, 1, 1], [1, 0, 1]],
            "S": [[1, 0, 0], [2, 1, 0], [3, 0, 1]],
            "u_S": [2, -3, 5],
        }
    )
    assert res_basis["status"] == "solved"
    assert np.allclose(res_basis["result"]["u_B"], [6.0, -4.0, 5.0], atol=1e-9)

    fig = ch2.plot_unit_balls_r2((1, 2, 4, np.inf))
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)

    rng = np.random.default_rng(42)
    t = rng.normal(0, 3, size=60)
    X = np.column_stack([t, 2 * t + rng.normal(0, 0.5, 60), -0.5 * t + rng.normal(0, 0.2, 60)])
    pca_res = ch2.pca_from_scratch(X, k=2)
    sk_pca = PCA(n_components=2).fit(X)
    assert np.allclose(pca_res["explained_variance_ratio"], sk_pca.explained_variance_ratio_, atol=1e-6)


def test_ch3_unified_symbolic_and_numeric() -> None:
    expr, syms = ch3.parse_sympy_expr("x**3 - 3*x*y + y**3", ["x", "y"])
    ext = ch3.analyze_scalar_extrema(expr, syms)
    assert len(ext["stationary_points"]) == 2
    classes = [p["classification"] for p in ext["stationary_points"]]
    assert any("yên ngựa" in c.lower() for c in classes)
    assert any("cực tiểu" in c.lower() for c in classes)

    A = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    b = np.array([4.0, 1.0, 2.0])
    x0 = np.array([1.0, -1.0])
    ver = ch3.verify_common_gradient("||Ax - b||_2^2", A=A, b=b, x=x0)
    assert ver["max_abs_error"] is not None and ver["max_abs_error"] < 1e-7


def test_ch4_unified_probability() -> None:
    assert math.isclose(
        float(ch4.combination(2000, 1000, use_log=True)),
        float(special.gammaln(2001) - 2.0 * special.gammaln(1001)),
        rel_tol=1e-12,
    )
    assert math.isclose(float(ch4.normal_cdf(1.5)), float(stats.norm.cdf(1.5)), abs_tol=1e-13)
    X_tr, y_tr, X_te, min_cats = ch4.get_weather_play_dataset()
    clf = ch4.CategoricalNaiveBayes(alpha=1.0, min_categories=min_cats).fit(X_tr, y_tr)
    sk = CategoricalNB(alpha=1.0, min_categories=list(min_cats)).fit(X_tr, y_tr)
    assert np.allclose(clf.predict_proba(X_te), sk.predict_proba(X_te), atol=1e-12)


def test_ch5_unified_optimization() -> None:
    ok_conv, _, _ = ch5.convexity_hessian_scan(lambda z: z[0] ** 2 + 2 * z[1] ** 2, 2)
    ok_non, _, _ = ch5.convexity_hessian_scan(lambda z: np.sin(z[0]) + z[1] ** 2, 2)
    assert ok_conv is True and ok_non is False

    pub = ch5.solve_publisher_transport()
    assert pub["value"] == pytest.approx(64000.0) and pub["feasible"]

    tr = ch5.solve_transportation([[4, 6, 8], [5, 3, 7]], [30, 40], [20, 25, 25])
    assert tr["value"] == pytest.approx(340.0)

    cut = ch5.solve_cutting_stock([[2, 1, 0], [0, 1, 2]], [8, 6], [1, 2, 1])
    assert cut["waste"] == pytest.approx(7.0)

    lag = ch5.solve_lagrange_quadratic([[2.0, 0.0], [0.0, 1.0]], [0.0, 0.0], 1.0)
    assert np.allclose(lag["x"], [1.0 / 3.0, 2.0 / 3.0], atol=1e-10)
    assert lag["kkt_stationarity_err"] < 1e-12

    qp = ch5.nearest_point_on_polytope([6, 5], [[1, 0], [-1, 0], [0, 1], [0, -1]], [4, 0, 3, 0], x0=[2, 2])
    assert np.allclose(qp["x"], [4.0, 3.0], atol=1e-5)

    runs = ch5.compare_gd_and_newton_trajectories()
    assert all(r["converged"] and np.allclose(r["x"], [2.0, -1.0], atol=1e-4) for r in runs.values())

    ml = ch5.solve_custom_ml()
    assert ml["converged"]
    X = np.array([[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [4.5]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    X1 = np.column_stack([np.ones(len(X)), X])
    opt_ref = optimize.minimize(
        lambda w: -float(np.mean(y * np.log(1 / (1 + np.exp(-np.clip(X1 @ w, -30, 30))) + 1e-12) + (1 - y) * np.log(1 - 1 / (1 + np.exp(-np.clip(X1 @ w, -30, 30))) + 1e-12))) + 0.005 * float(np.sum(w[1:] ** 2)),
        np.zeros(2),
        method="BFGS",
    )
    assert np.allclose(ml["weights"], opt_ref.x, atol=1e-3)


def test_ch6_unified_estimation() -> None:
    for q in (0.025, 0.05, 0.95, 0.975):
        assert math.isclose(ch6.normal_ppf(q), float(stats.norm.ppf(q)), abs_tol=1e-12)
        assert math.isclose(ch6.student_t_ppf(q, 15), float(stats.t.ppf(q, 15)), rel_tol=1e-9)
        assert math.isclose(ch6.chi2_ppf(q, 15), float(stats.chi2.ppf(q, 15)), rel_tol=1e-9)

    iris = load_iris()
    ggc = ch6.GaussianGenerativeClassifier(unbiased_cov=False, reg_eps=0.0).fit(iris.data, iris.target)
    qda = QuadraticDiscriminantAnalysis().fit(iris.data, iris.target)
    assert np.allclose(ggc.predict_proba(iris.data), qda.predict_proba(iris.data), atol=1e-11)

    rng = np.random.default_rng(7)
    X = rng.normal(size=(35, 3))
    y = 1.0 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.2, 35)
    rr = ch6.linear_regression_mle_map_ridge(X, y, noise_sigma2=1.0, prior_tau2=0.5, fit_intercept=True)
    sk_r = Ridge(alpha=2.0, fit_intercept=True, solver="cholesky").fit(X, y)
    assert np.allclose(rr["beta_map"], np.concatenate([[sk_r.intercept_], sk_r.coef_]), atol=1e-10)


def test_streamlit_app_all_sections_render_and_execute() -> None:
    """Kiểm thử giao diện app.py trên tất cả 7 khu vực điều hướng bằng Streamlit AppTest."""
    sections = [
        "Tổng quan & Kiểm chứng Source",
        "Chương 1: Ma trận – Định thức",
        "Chương 2: Không gian Vector & Ánh xạ",
        "Chương 3: Giải tích Ma trận",
        "Chương 4: Tổ hợp & Xác suất",
        "Chương 5: Các bài toán Tối ưu",
        "Chương 6: Thống kê & Ước lượng",
    ]
    for sec in sections:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
        at.run()
        assert not at.exception, f"Exception on initial load: {at.exception}"
        at.sidebar.radio[0].set_value(sec).run()
        assert not at.exception, f"Exception switching to {sec}: {at.exception}"
        if len(at.button) > 0:
            at.button[0].click().run()
            assert not at.exception, f"Exception clicking primary button in {sec}: {at.exception}"
