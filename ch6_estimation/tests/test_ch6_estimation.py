"""Bộ kiểm thử toàn diện Chương 6 (Unit tests, Property tests & Oracle numpy/scipy/sympy/sklearn)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

_PARENT_ROOT = str(Path(__file__).resolve().parents[2])
if _PARENT_ROOT not in sys.path:
    sys.path.insert(0, _PARENT_ROOT)

import numpy as np
import pytest
from scipy import optimize, stats
import sympy as sp
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import Ridge

from ch6_estimation.src.foundations_ch1_3_5 import (
    cholesky_spd,
    gauss_jordan_inverse,
    gradient_ascent,
    numerical_gradient,
)
from ch6_estimation.src.quantiles import chi2_ppf, normal_ppf, student_t_ppf
from ch6_estimation.src.sample_stats import (
    build_interval_table,
    frequency_table_stats,
    interval_table_stats,
    multivariate_sample_stats,
    raw_sample_stats,
    simulate_variance_bias,
)
from ch6_estimation.src.confidence_intervals import (
    ci_mean_known_var,
    ci_mean_unknown_var,
    ci_proportion,
    ci_variance_chi2,
    simulate_ci_coverage,
)
from ch6_estimation.src.ols import (
    ols_gradient_optimization,
    ols_normal_equation,
    ols_polynomial_fit,
    ols_simple_closed_form,
)
from ch6_estimation.src.mle import (
    mle_binomial,
    mle_categorical,
    mle_exponential,
    mle_multivariate_normal,
    mle_normal_1d,
    mle_poisson,
    simulate_mle_error_rate,
)
from ch6_estimation.src.map_estimation import map_beta_bernoulli, study_prior_influence
from ch6_estimation.src.custom_problems import (
    GaussianGenerativeClassifier,
    ev_battery_ci_and_coverage_experiment,
    linear_regression_mle_map_ridge,
)


# =====================================================================
# 0. Kiểm thử Nền tảng Chương 1, 3, 5 & Phân vị tự cài
# =====================================================================
def test_gauss_jordan_and_sympy_inverse() -> None:
    A = np.array([[4.0, 10.0], [10.0, 30.0]])
    A_inv = gauss_jordan_inverse(A)
    A_sym_inv = np.array(sp.Matrix([[4, 10], [10, 30]]).inv().tolist(), dtype=float)
    assert np.allclose(A_inv, A_sym_inv, atol=1e-14)
    assert np.allclose(A @ A_inv, np.eye(2), atol=1e-14)

    # Kiểm tra chọn trụ cột (hàng đầu có phần tử 0 ở vị trí (0,0) nhưng ma trận khả nghịch!)
    B = np.array([[0.0, 2.0, 1.0], [3.0, -1.0, 2.0], [1.0, 4.0, -2.0]])
    B_inv = gauss_jordan_inverse(B)
    assert np.allclose(B @ B_inv, np.eye(3), atol=1e-13)

    # Ma trận suy biến phải ném ValueError
    with pytest.raises(ValueError):
        gauss_jordan_inverse([[1.0, 2.0], [2.0, 4.0]])


def test_custom_quantiles_against_scipy() -> None:
    for q in [0.005, 0.025, 0.05, 0.1, 0.5, 0.9, 0.95, 0.975, 0.995]:
        assert math.isclose(normal_ppf(q), float(stats.norm.ppf(q)), abs_tol=1e-13)
        for df in [1, 4, 10, 24, 60]:
            assert math.isclose(student_t_ppf(q, df), float(stats.t.ppf(q, df)), rel_tol=1e-10, abs_tol=1e-11)
            assert math.isclose(chi2_ppf(q, df), float(stats.chi2.ppf(q, df)), rel_tol=1e-10, abs_tol=1e-11)


# =====================================================================
# 1. Kiểm thử Đặc trưng mẫu & Độ chệch S^2
# =====================================================================
def test_sample_statistics_raw_table_interval_and_bias() -> None:
    data = [2, 4, 4, 4, 6]
    st = raw_sample_stats(data)
    assert math.isclose(st["mean"], 4.0)
    assert math.isclose(st["s2_biased"], float(np.var(data, ddof=0)))
    assert math.isclose(st["s2_unbiased"], float(np.var(data, ddof=1)))

    ft = frequency_table_stats([2, 4, 6], [1, 3, 1])
    assert math.isclose(ft["mean"], st["mean"])
    assert math.isclose(ft["s2_biased"], st["s2_biased"])
    assert math.isclose(ft["s2_unbiased"], st["s2_unbiased"])

    rng = np.random.default_rng(123)
    cont_data = rng.normal(20.0, 4.0, size=2_000)
    itab = build_interval_table(cont_data, n_bins=20)
    it_stats = interval_table_stats(itab["lower_bounds"], itab["upper_bounds"], itab["counts"])
    assert math.isclose(float(it_stats["mean"]), float(np.mean(cont_data)), abs_tol=0.15)
    assert math.isclose(float(it_stats["s2_unbiased"]), float(np.var(cont_data, ddof=1)), rel_tol=0.05)

    # Vector mẫu đối chiếu np.cov
    X_mv = rng.normal(size=(150, 4))
    mv_st = multivariate_sample_stats(X_mv)
    assert np.allclose(mv_st["mean_vector"], np.mean(X_mv, axis=0), atol=1e-14)
    assert np.allclose(mv_st["cov_biased"], np.cov(X_mv, rowvar=False, bias=True), atol=1e-14)
    assert np.allclose(mv_st["cov_unbiased"], np.cov(X_mv, rowvar=False, bias=False), atol=1e-14)

    # Mô phỏng độ chệch S^2 = (n-1)/n * sigma^2 vs S'^2 = sigma^2
    sim_bias = simulate_variance_bias(sample_size_n=5, true_sigma2=10.0, n_simulations=35_000, seed=42)
    assert math.isclose(sim_bias["empirical_E_S2"], 8.0, abs_tol=0.08)
    assert math.isclose(sim_bias["empirical_E_S2_unbiased"], 10.0, abs_tol=0.10)


# =====================================================================
# 2. Kiểm thử Khoảng tin cậy & Mô phỏng độ phủ >= 10,000 mẫu
# =====================================================================
def test_confidence_intervals_against_scipy_and_coverage() -> None:
    rng = np.random.default_rng(7)
    sample = rng.normal(loc=12.0, scale=3.0, size=30)

    # Đối chiếu trực tiếp scipy.stats.norm.interval và scipy.stats.t.interval
    ci_z = ci_mean_known_var(sample, sigma2=9.0, confidence=0.95, side="two-sided")
    sci_z = stats.norm.interval(0.95, loc=np.mean(sample), scale=3.0 / math.sqrt(30))
    assert np.allclose(ci_z, sci_z, atol=1e-12)

    ci_t = ci_mean_unknown_var(sample, confidence=0.95, side="two-sided")
    sci_t = stats.t.interval(0.95, df=29, loc=np.mean(sample), scale=stats.sem(sample))
    assert np.allclose(ci_t, sci_t, atol=1e-10)

    # Kiểm tra phương sai chi-square đối chiếu công thức từ stats.chi2.ppf
    ci_v = ci_variance_chi2(sample, confidence=0.95, side="two-sided")
    ss = 29.0 * float(np.var(sample, ddof=1))
    assert math.isclose(ci_v[0], ss / float(stats.chi2.ppf(0.975, 29)), rel_tol=1e-10)
    assert math.isclose(ci_v[1], ss / float(stats.chi2.ppf(0.025, 29)), rel_tol=1e-10)

    # Kiểm tra khoảng tin cậy một phía
    left_t = ci_mean_unknown_var(sample, confidence=0.95, side="left")
    right_t = ci_mean_unknown_var(sample, confidence=0.95, side="right")
    assert math.isinf(left_t[1]) and left_t[0] > ci_t[0]
    assert math.isinf(right_t[0]) and right_t[1] < ci_t[1]

    # Tỷ lệ
    ci_p = ci_proportion(70, 200, confidence=0.95, side="two-sided", method="wald")
    assert 0.28 < ci_p[0] < 0.35 < ci_p[1] < 0.42

    # Mô phỏng độ phủ 20,000 mẫu cho MỌI khoảng tin cậy (hai phía & một phía)
    cov = simulate_ci_coverage(confidence=0.95, n_simulations=20_000, seed=42)
    for key, val in cov.items():
        if key not in ("nominal_gamma", "n_simulations"):
            assert abs(val - 0.95) < 0.012, f"Độ phủ của {key} = {val} lệch quá xa 0.95!"


# =====================================================================
# 3. Kiểm thử OLS (Công thức đóng, Phương trình chuẩn Ch.1, Gradient Ch.3-5)
# =====================================================================
def test_ols_closed_form_normal_eq_gradient_and_numpy_oracles() -> None:
    x_hand = [1.0, 2.0, 3.0, 4.0]
    y_hand = [3.0, 5.0, 6.0, 10.0]
    s_res = ols_simple_closed_form(x_hand, y_hand)
    assert math.isclose(s_res["intercept_a"], 0.5, abs_tol=1e-14)
    assert math.isclose(s_res["slope_b"], 2.2, abs_tol=1e-14)

    # Đa thức bậc 3 đối chiếu np.polyfit
    rng = np.random.default_rng(99)
    x_p = np.linspace(-2.0, 2.0, 40)
    y_p = 2.0 - 1.5 * x_p + 0.8 * (x_p**2) - 0.3 * (x_p**3) + rng.normal(0.0, 0.2, size=x_p.size)
    poly_res = ols_polynomial_fit(x_p, y_p, degree=3)
    np_poly = np.polyfit(x_p, y_p, deg=3)
    assert np.allclose(poly_res["coefficients_desc"], np_poly, atol=1e-10)
    assert np.allclose(poly_res["coefficients_asc"], poly_res["coefficients_grad_asc"], atol=1e-6)

    # Hồi quy nhiều biến đối chiếu np.linalg.lstsq + kiểm tra numerical_gradient (Chương 3)
    X_multi = rng.normal(size=(80, 4))
    true_w = np.array([3.0, -1.2, 0.7, 2.5, -0.9])
    y_multi = true_w[0] + X_multi @ true_w[1:] + rng.normal(0.0, 0.3, size=80)

    ne_multi = ols_normal_equation(X_multi, y_multi, fit_intercept=True)
    gd_multi = ols_gradient_optimization(X_multi, y_multi, fit_intercept=True, use_numerical_grad=True)
    X_aug = np.column_stack([np.ones(80), X_multi])
    lstsq_beta, *_ = np.linalg.lstsq(X_aug, y_multi, rcond=None)

    assert np.allclose(ne_multi["coefficients"], lstsq_beta, atol=1e-11)
    assert np.allclose(gd_multi["coefficients"], lstsq_beta, atol=1e-5)
    assert gd_multi["grad_check_max_diff"] < 1e-8


# =====================================================================
# 4. Kiểm thử MLE (Giải tích vs Gradient Ascent & Tốc độ 1/sqrt(n))
# =====================================================================
def test_mle_all_distributions_and_gradient_ascent() -> None:
    rng = np.random.default_rng(321)

    # 1. Chuẩn 1D đối chiếu scipy.stats.norm.fit và Gradient Ascent
    x_norm = rng.normal(loc=-2.5, scale=1.8, size=300)
    m_n1 = mle_normal_1d(x_norm, verify_numeric=True)
    mu_sci, std_sci = stats.norm.fit(x_norm)
    assert math.isclose(float(m_n1["mu_mle"]), float(mu_sci), abs_tol=1e-13)
    assert math.isclose(float(m_n1["sigma2_mle"]), float(std_sci**2), abs_tol=1e-12)
    assert math.isclose(float(m_n1["mu_mle"]), float(m_n1["mu_numeric"]), abs_tol=1e-5)
    assert math.isclose(float(m_n1["sigma2_mle"]), float(m_n1["sigma2_numeric"]), rel_tol=1e-5)

    # 2. Chuẩn nhiều chiều (2D) kèm tối ưu số Cholesky Gradient Ascent
    X_mvn = rng.multivariate_normal([1.0, -2.0], [[2.5, 0.8], [0.8, 1.5]], size=250)
    m_mvn = mle_multivariate_normal(X_mvn, verify_numeric=True)
    assert np.allclose(m_mvn["mu_mle"], m_mvn["mu_numeric"], atol=1e-4)
    assert np.allclose(m_mvn["cov_mle"], m_mvn["cov_numeric"], atol=1e-3)

    # 3. Categorical
    x_cat = rng.choice([0, 1, 2, 3], size=400, p=[0.1, 0.4, 0.3, 0.2])
    m_cat = mle_categorical(x_cat, n_categories=4, verify_numeric=True)
    assert math.isclose(float(np.sum(m_cat["probs_mle"])), 1.0)
    assert np.allclose(m_cat["probs_mle"], m_cat["probs_numeric"], atol=1e-6)

    # 4. Binomial, Poisson, Exponential
    x_bin = rng.binomial(n=12, p=0.65, size=200)
    m_bin = mle_binomial(x_bin, n_trials_m=12, verify_numeric=True)
    assert math.isclose(m_bin["p_mle"], m_bin["p_numeric"], abs_tol=1e-6)

    x_pois = rng.poisson(lam=4.2, size=250)
    m_pois = mle_poisson(x_pois, verify_numeric=True)
    assert math.isclose(m_pois["lam_mle"], m_pois["lam_numeric"], abs_tol=1e-5)

    x_exp = rng.exponential(scale=0.5, size=300)
    m_exp = mle_exponential(x_exp, verify_numeric=True)
    _, scale_sci = stats.expon.fit(x_exp, floc=0.0)
    assert math.isclose(m_exp["lam_mle"], 1.0 / float(scale_sci), abs_tol=1e-12)
    assert math.isclose(m_exp["lam_mle"], m_exp["lam_numeric"], abs_tol=1e-5)

    # Kiểm chứng sai số MLE giảm theo 1/sqrt(n): khi n tăng 16 lần (50 -> 800), RMSE giảm ~ 4 lần
    rate = simulate_mle_error_rate(true_lam=2.0, sample_sizes=(50, 800), n_trials=400, seed=11)
    ratio = rate["rmse"][0] / rate["rmse"][1]
    assert 3.2 < ratio < 5.0


# =====================================================================
# 5. Kiểm thử MAP Beta–Bernoulli
# =====================================================================
def test_map_beta_bernoulli_properties_and_numeric_oracle() -> None:
    # Khi alpha = beta = 1, MAP trùng tuyệt đối với MLE
    eq = map_beta_bernoulli(8, 10, alpha=1.0, beta=1.0)
    assert math.isclose(eq["theta_map"], eq["theta_mle"], abs_tol=1e-15)

    # Đối chiếu cực đại hóa số scipy.optimize.minimize_scalar trên hàm hậu nghiệm Beta(8+3, 2+4)
    res = map_beta_bernoulli(8, 10, alpha=3.0, beta=4.0)
    opt = optimize.minimize_scalar(
        lambda th: -((8 + 3 - 1) * math.log(th) + (2 + 4 - 1) * math.log(1.0 - th)),
        bounds=(1e-6, 1.0 - 1e-6),
        method="bounded",
    )
    assert math.isclose(res["theta_map"], float(opt.x), abs_tol=1e-6)

    # Khi n tăng lớn, khoảng cách |MAP - MLE| tiến về 0
    study = study_prior_influence(true_theta=0.7, sample_sizes=(5, 5_000), priors=((2.0, 8.0),), seed=42)
    rec_small, rec_large = study["records"][0], study["records"][1]
    assert abs(rec_small["map_Beta(2,8)"] - rec_small["mle"]) > 0.20
    assert abs(rec_large["map_Beta(2,8)"] - rec_large["mle"]) < 0.002


# =====================================================================
# 6. Kiểm thử Hai bài tự đặt (EV Battery CI & Gaussian Classifier / Ridge-MAP)
# =====================================================================
def test_custom_problems_ch6() -> None:
    ev = ev_battery_ci_and_coverage_experiment(n_simulations=15_000, seed=2026)
    assert abs(ev["coverage_student_n25"] - 0.95) < 0.012
    assert abs(ev["coverage_small_n_student"] - 0.95) < 0.012
    # Dùng nhầm phân vị chuẩn z ở mẫu nhỏ n=6 làm độ phủ tụt xuống đáng kể (~0.89 < 0.925)
    assert ev["coverage_small_n_naive_z"] < 0.925

    # Đối chiếu GaussianGenerativeClassifier (MLE thuần túy) với sklearn QuadraticDiscriminantAnalysis trên Iris
    iris = load_iris()
    ggc = GaussianGenerativeClassifier(unbiased_cov=False, reg_eps=0.0).fit(iris.data, iris.target)
    qda = QuadraticDiscriminantAnalysis().fit(iris.data, iris.target)
    assert np.allclose(ggc.predict_proba(iris.data), qda.predict_proba(iris.data), atol=1e-11)
    assert np.array_equal(ggc.predict(iris.data), qda.predict(iris.data))

    # Đối chiếu Hồi quy MAP với sklearn.linear_model.Ridge
    rng = np.random.default_rng(55)
    X_r = rng.normal(size=(50, 3))
    y_r = 2.0 + X_r @ np.array([1.5, -2.0, 0.8]) + rng.normal(0.0, 0.5, size=50)
    map_rr = linear_regression_mle_map_ridge(X_r, y_r, noise_sigma2=1.2, prior_tau2=0.4, fit_intercept=True)
    sk_ridge = Ridge(alpha=1.2 / 0.4, fit_intercept=True, solver="cholesky").fit(X_r, y_r)
    sk_coefs = np.concatenate([[sk_ridge.intercept_], sk_ridge.coef_])
    assert np.allclose(map_rr["beta_map"], sk_coefs, atol=1e-11)
