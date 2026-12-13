"""Bộ kiểm thử toàn diện Chương 4 (Unit tests, Property tests & Oracle scipy/sympy/sklearn)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

_PARENT_ROOT = str(Path(__file__).resolve().parents[2])
if _PARENT_ROOT not in sys.path:
    sys.path.insert(0, _PARENT_ROOT)

import numpy as np
import pytest
from scipy import special, stats
import sympy as sp
from sklearn.naive_bayes import CategoricalNB

from ch4_probability.src.combinatorics import (
    arrangement,
    binomial_prob,
    combination,
    hypergeometric_prob,
    log_gamma,
    permutation,
)
from ch4_probability.src.bayes import (
    bayes_convergence_study,
    bayes_posterior,
    simulate_bayes_monte_carlo,
    total_probability,
)
from ch4_probability.src.distributions import (
    binomial_cdf,
    binomial_pmf,
    erf_approx,
    exponential_cdf,
    exponential_pdf,
    normal_cdf,
    normal_pdf,
    poisson_cdf,
    poisson_pmf,
    sample_exponential_inverse,
    sample_uniform_inverse,
    uniform_cdf,
    uniform_pdf,
)
from ch4_probability.src.discrete_rv import compare_equal_mean_risk, discrete_summary
from ch4_probability.src.inequalities_limit import (
    chebyshev_bound_comparison,
    markov_bound_comparison,
    simulate_clt_normal_approx,
    simulate_lln,
)
from ch4_probability.src.bivariate_discrete import (
    analyze_bivariate_discrete,
    conditional_expectation_y_given_x,
    optimize_portfolio_weight,
)
from ch4_probability.src.multivariate_normal import (
    cholesky_decomposition,
    estimate_multivariate_normal,
    sample_multivariate_normal,
)
from ch4_probability.src.custom_problems import (
    CategoricalNaiveBayes,
    get_weather_play_dataset,
    sequential_medical_bayes,
)


# =====================================================================
# 1. Kiểm thử Tổ hợp, Nhị thức & Siêu bội
# =====================================================================
def test_combinatorics_hand_and_sympy_oracles() -> None:
    assert permutation(0) == 1
    assert permutation(5) == 120
    assert arrangement(5, 3) == 60
    assert arrangement(5, 6) == 0
    assert combination(5, 2) == 10
    assert combination(10, 0) == 1
    assert combination(10, 10) == 1
    assert combination(10, 12) == 0

    # Tính chất đối xứng C(n, k) == C(n, n-k) và đối chiếu SymPy cho n lớn
    for n, k in [(20, 7), (50, 18), (120, 45)]:
        assert combination(n, k) == combination(n, n - k)
        assert combination(n, k) == int(sp.binomial(n, k))


def test_log_gamma_and_large_combinations_no_overflow() -> None:
    for z in [0.25, 0.5, 1.0, 2.5, 10.0, 250.0, 10_000.0]:
        assert math.isclose(log_gamma(z), float(special.gammaln(z)), rel_tol=1e-13, abs_tol=1e-14)

    # n = 2000 vượt giới hạn float64 nếu tính trực tiếp, nhưng log-space hoàn toàn an toàn
    log_c = combination(2000, 1000, use_log=True)
    expected = float(special.gammaln(2001) - 2.0 * special.gammaln(1001))
    assert math.isclose(log_c, expected, rel_tol=1e-13)


def test_binomial_and_hypergeometric_probs() -> None:
    # Đối chiếu scipy.stats và tổng xác suất = 1
    n, p = 25, 0.37
    probs_bin = [binomial_prob(k, n, p) for k in range(n + 1)]
    assert math.isclose(sum(probs_bin), 1.0, abs_tol=1e-12)
    for k in range(n + 1):
        assert math.isclose(probs_bin[k], float(stats.binom.pmf(k, n, p)), abs_tol=1e-13)

    # Điều kiện biên p = 0 và p = 1
    assert binomial_prob(0, 10, 0.0) == 1.0 and binomial_prob(1, 10, 0.0) == 0.0
    assert binomial_prob(10, 10, 1.0) == 1.0 and binomial_prob(9, 10, 1.0) == 0.0

    # Siêu bội N=20, K=5, n=4 -> k=2 bằng 70/323
    assert math.isclose(hypergeometric_prob(2, 20, 5, 4), 70.0 / 323.0, abs_tol=1e-14)
    probs_hyp = [hypergeometric_prob(k, 30, 12, 8) for k in range(9)]
    assert math.isclose(sum(probs_hyp), 1.0, abs_tol=1e-12)
    for k in range(9):
        assert math.isclose(probs_hyp[k], float(stats.hypergeom.pmf(k, 30, 12, 8)), abs_tol=1e-13)


def test_combinatorics_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        permutation(-1)
    with pytest.raises(TypeError):
        combination(True, 1)  # bool không được coi là int hợp lệ
    with pytest.raises(ValueError):
        binomial_prob(2, 5, 1.2)
    with pytest.raises(ValueError):
        hypergeometric_prob(1, 10, 15, 3)


# =====================================================================
# 2. Kiểm thử Xác suất đầy đủ, Bayes & Monte Carlo
# =====================================================================
def test_bayes_exact_and_monte_carlo_convergence() -> None:
    priors = [0.5, 0.3, 0.2]
    liks = [0.02, 0.03, 0.05]
    assert math.isclose(total_probability(priors, liks), 0.029, abs_tol=1e-15)
    post = bayes_posterior(priors, liks)
    assert np.allclose(post, [10 / 29, 9 / 29, 10 / 29], atol=1e-14)
    assert math.isclose(float(np.sum(post)), 1.0, abs_tol=1e-15)

    mc = simulate_bayes_monte_carlo(priors, liks, n_samples=250_000, seed=42)
    assert mc["abs_err_p_b"] < 2e-3
    assert mc["max_abs_err_posterior"] < 1.5e-2

    # Kiểm chứng tốc độ hội tụ: khi N tăng 100 lần (500 -> 50,000), sai số trung bình giảm ~ 10 lần
    conv = bayes_convergence_study(priors, liks, sample_sizes=(1_000, 100_000), n_trials=15, seed=7)
    ratio = conv["mean_max_abs_error"][0] / conv["mean_max_abs_error"][1]
    assert 5.0 < ratio < 18.0  # Lý thuyết sqrt(100) = 10

    with pytest.raises(ValueError):
        bayes_posterior([0.5, 0.5], [0.0, 0.0])  # P(B) = 0


# =====================================================================
# 3. Kiểm thử 5 Phân phối & Bộ sinh mẫu biến đổi ngược
# =====================================================================
def test_five_distributions_against_scipy() -> None:
    # erf_approx đối chiếu scipy.special.erf trên toàn miền [-6, 6]
    z_grid = np.linspace(-6.0, 6.0, 201)
    assert np.allclose(erf_approx(z_grid), special.erf(z_grid), atol=1e-14)

    # 1. Binomial
    k_b = np.arange(-1, 13)
    assert np.allclose(binomial_pmf(k_b, 10, 0.4), stats.binom.pmf(k_b, 10, 0.4), atol=1e-13)
    assert np.allclose(binomial_cdf(k_b, 10, 0.4), stats.binom.cdf(k_b, 10, 0.4), atol=1e-13)

    # 2. Poisson
    k_p = np.arange(-1, 20)
    assert np.allclose(poisson_pmf(k_p, 3.7), stats.poisson.pmf(k_p, 3.7), atol=1e-13)
    assert np.allclose(poisson_cdf(k_p, 3.7), stats.poisson.cdf(k_p, 3.7), atol=1e-13)

    # 3. Normal
    x_n = np.linspace(-5.0, 8.0, 100)
    assert np.allclose(normal_pdf(x_n, 1.5, 2.2), stats.norm.pdf(x_n, 1.5, 2.2), atol=1e-14)
    assert np.allclose(normal_cdf(x_n, 1.5, 2.2), stats.norm.cdf(x_n, 1.5, 2.2), atol=1e-14)

    # 4. Uniform
    x_u = np.linspace(-3.0, 5.0, 80)
    assert np.allclose(uniform_pdf(x_u, -1.0, 3.0), stats.uniform.pdf(x_u, loc=-1.0, scale=4.0), atol=1e-14)
    assert np.allclose(uniform_cdf(x_u, -1.0, 3.0), stats.uniform.cdf(x_u, loc=-1.0, scale=4.0), atol=1e-14)

    # 5. Exponential
    x_e = np.linspace(-1.0, 6.0, 80)
    lam = 1.5
    assert np.allclose(exponential_pdf(x_e, lam), stats.expon.pdf(x_e, scale=1.0 / lam), atol=1e-14)
    assert np.allclose(exponential_cdf(x_e, lam), stats.expon.cdf(x_e, scale=1.0 / lam), atol=1e-14)


def test_inverse_transform_samplers_ks_test() -> None:
    u_samp = sample_uniform_inverse(40_000, a=-2.0, b=4.0, seed=101)
    assert np.min(u_samp) >= -2.0 and np.max(u_samp) <= 4.0
    assert math.isclose(float(np.mean(u_samp)), 1.0, abs_tol=0.03)
    assert math.isclose(float(np.var(u_samp)), 36.0 / 12.0, abs_tol=0.05)
    ks_u = stats.kstest(u_samp, "uniform", args=(-2.0, 6.0))
    assert ks_u.pvalue > 0.05

    lam = 2.0
    e_samp = sample_exponential_inverse(40_000, lam=lam, seed=202)
    assert np.all(e_samp >= 0.0)
    assert math.isclose(float(np.mean(e_samp)), 0.5, abs_tol=0.015)
    assert math.isclose(float(np.var(e_samp)), 0.25, abs_tol=0.02)
    ks_e = stats.kstest(e_samp, "expon", args=(0.0, 1.0 / lam))
    assert ks_e.pvalue > 0.05


# =====================================================================
# 4. Kiểm thử Đại lượng ngẫu nhiên rời rạc & So sánh rủi ro
# =====================================================================
def test_discrete_rv_summary_and_risk() -> None:
    res = compare_equal_mean_risk(
        [-10, 10, 30],
        [0.2, 0.6, 0.2],
        [-30, 10, 50],
        [0.25, 0.50, 0.25],
    )
    assert math.isclose(res["summary_A"]["EX"], 10.0)
    assert math.isclose(res["summary_A"]["DX"], 160.0)
    assert math.isclose(res["summary_B"]["DX"], 800.0)
    assert res["safer_option"] == "A"
    assert res["expected_concave_utility_A"] > res["expected_concave_utility_B"]

    # Đa mốt và trung vị rơi đúng mốc 0.5 (xúc xắc cân đối 1..6)
    dice = discrete_summary([1, 2, 3, 4, 5, 6], [1 / 6] * 6)
    assert math.isclose(dice["EX"], 3.5)
    assert math.isclose(dice["MedX"], 3.5)
    assert len(dice["ModX"]) == 6


# =====================================================================
# 5. Kiểm thử Bất đẳng thức Markov, Chebyshev, LLN & CLT
# =====================================================================
def test_inequalities_lln_and_clt() -> None:
    samples = sample_exponential_inverse(60_000, lam=1.0, seed=77)
    mk = markov_bound_comparison(samples, [1.5, 2.5, 4.0])
    assert np.all(mk["bound_holds"])

    cb = chebyshev_bound_comparison(samples, [1.5, 2.5, 4.0])
    assert np.all(cb["bound_holds"])

    with pytest.raises(ValueError):
        markov_bound_comparison([-1.0, 2.0, 3.0], [1.0])

    lln = simulate_lln(n_max=20_000, lam=0.5, n_paths=4, seed=42)
    assert np.all(lln["final_abs_errors"] < 0.08)

    clt = simulate_clt_normal_approx(sample_size_n=60, n_replications=25_000, lam=0.5, seed=42)
    assert math.isclose(clt["empirical_mean"], clt["theoretical_mean"], abs_tol=0.015)
    assert math.isclose(clt["empirical_var"], clt["theoretical_var"], rel_tol=0.04)


# =====================================================================
# 6. Kiểm thử Vector ngẫu nhiên 2 chiều rời rạc & Danh mục tối ưu
# =====================================================================
def test_bivariate_discrete_and_portfolio_optimization() -> None:
    x_vals = [0.0, 1.0]
    y_vals = [0.0, 1.0, 2.0]
    P = [[0.10, 0.20, 0.10], [0.20, 0.30, 0.10]]

    stats_2d = analyze_bivariate_discrete(x_vals, y_vals, P)
    assert np.allclose(stats_2d["marginal_x"], [0.4, 0.6])
    assert np.allclose(stats_2d["marginal_y"], [0.3, 0.5, 0.2])
    assert math.isclose(stats_2d["EX"], 0.6)
    assert math.isclose(stats_2d["EY"], 0.9)
    assert math.isclose(stats_2d["VarX"], 0.24)
    assert math.isclose(stats_2d["VarY"], 0.49)
    assert math.isclose(stats_2d["CovXY"], -0.04, abs_tol=1e-14)
    assert math.isclose(stats_2d["CorrXY"], -0.04 / math.sqrt(0.24 * 0.49), abs_tol=1e-12)
    assert math.isclose(conditional_expectation_y_given_x(0.0, x_vals, y_vals, P), 1.0)
    assert math.isclose(conditional_expectation_y_given_x(1.0, x_vals, y_vals, P), 5.0 / 6.0)

    # Kiểm chứng định lý kỳ vọng lặp E[E[Y|X]] == E[Y]
    tower_ey = sum(
        px_i * stats_2d["E_Y_given_X"][float(xi)]
        for xi, px_i in zip(x_vals, stats_2d["marginal_x"])
    )
    assert math.isclose(tower_ey, stats_2d["EY"], abs_tol=1e-14)

    # Đối chiếu SymPy cho s* cực tiểu hóa Var(sX + (1-s)Y)
    s_sym = sp.Symbol("s", real=True)
    g_sym = s_sym**2 * sp.Rational(24, 100) + (1 - s_sym) ** 2 * sp.Rational(49, 100) + 2 * s_sym * (1 - s_sym) * sp.Rational(-4, 100)
    s_exact = float(sp.solve(sp.diff(g_sym, s_sym), s_sym)[0])
    opt = optimize_portfolio_weight(x_vals, y_vals, P)
    assert math.isclose(opt["optimal_s"], s_exact, abs_tol=1e-14)
    assert math.isclose(opt["optimal_s"], 53.0 / 81.0, abs_tol=1e-14)

    # Tính chất cực tiểu toàn cục: mọi s khác đều cho phương sai >= min_variance
    for s_test in np.linspace(-1.0, 2.0, 50):
        v_test = s_test**2 * opt["VarX"] + (1 - s_test) ** 2 * opt["VarY"] + 2 * s_test * (1 - s_test) * opt["CovXY"]
        assert v_test >= opt["min_variance"] - 1e-14


def test_zero_covariance_does_not_imply_independence() -> None:
    """Kiểm chứng câu hỏi phản biện bằng code: X in {-1, 0, 1} đều, Y = X^2 => Cov(X,Y)=0 nhưng phụ thuộc!"""
    x_vals = [-1.0, 0.0, 1.0]
    y_vals = [0.0, 1.0]
    # (-1, 1): 1/3; (0, 0): 1/3; (1, 1): 1/3
    P = [
        [0.0, 1.0 / 3.0],
        [1.0 / 3.0, 0.0],
        [0.0, 1.0 / 3.0],
    ]
    res = analyze_bivariate_discrete(x_vals, y_vals, P)
    assert math.isclose(res["CovXY"], 0.0, abs_tol=1e-15)
    assert res["is_independent"] is False


# =====================================================================
# 7. Kiểm thử Khai triển Cholesky & Phân phối chuẩn nhiều chiều
# =====================================================================
def test_cholesky_and_multivariate_normal() -> None:
    cov = np.array([[4.0, 2.0, -1.0], [2.0, 5.0, 1.5], [-1.0, 1.5, 3.0]])
    L = cholesky_decomposition(cov)
    L_np = np.linalg.cholesky(cov)
    assert np.allclose(L, L_np, atol=1e-13)
    assert np.allclose(L @ L.T, cov, atol=1e-13)

    # Ma trận suy biến / không xác định dương phải ném ValueError
    singular_cov = np.array([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(ValueError):
        cholesky_decomposition(singular_cov)

    mu = np.array([3.0, -2.0, 1.0])
    samples = sample_multivariate_normal(mu, cov, n_samples=60_000, seed=42)
    est = estimate_multivariate_normal(samples)
    assert np.allclose(est["mean_hat"], mu, atol=0.03)
    assert np.allclose(est["cov_unbiased"], cov, atol=0.06)


# =====================================================================
# 8. Kiểm thử Hai bài tự đặt (Medical Bayes & Categorical Naive Bayes)
# =====================================================================
def test_custom_problems_oracles() -> None:
    # Bài 4A: 1/6 sau lần 1 và 99/124 sau lần 2
    med = sequential_medical_bayes(0.01, 0.99, 0.95, n_positive_tests=2, n_monte_carlo=300_000, seed=42)
    assert math.isclose(med["analytic_disease_prob_by_step"][0], 1.0 / 6.0, abs_tol=1e-14)
    assert math.isclose(med["analytic_disease_prob_by_step"][1], 99.0 / 124.0, abs_tol=1e-14)
    assert np.all(med["abs_errors"] < 0.015)

    # Bài 4B: Đối chiếu CategoricalNaiveBayes tự cài với sklearn.naive_bayes.CategoricalNB
    X_tr, y_tr, X_te, min_cats = get_weather_play_dataset()
    our_nb = CategoricalNaiveBayes(alpha=1.0, min_categories=min_cats).fit(X_tr, y_tr)
    sk_nb = CategoricalNB(alpha=1.0, min_categories=list(min_cats)).fit(X_tr, y_tr)

    our_proba = our_nb.predict_proba(X_te)
    sk_proba = sk_nb.predict_proba(X_te)
    assert np.allclose(our_proba, sk_proba, atol=1e-13)
    assert np.array_equal(our_nb.predict(X_te), sk_nb.predict(X_te))
    assert np.allclose(np.sum(our_proba, axis=1), 1.0, atol=1e-14)
