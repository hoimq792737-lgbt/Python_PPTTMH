"""Script tổng hợp chạy minh họa toàn bộ Chương 4 và xuất biểu đồ kiểm chứng."""

from __future__ import annotations

from pathlib import Path
import sys

_CHAPTER_DIR = str(Path(__file__).resolve().parent)
if _CHAPTER_DIR not in sys.path:
    sys.path.insert(0, _CHAPTER_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.combinatorics import (
    arrangement,
    binomial_prob,
    combination,
    hypergeometric_prob,
    permutation,
)
from src.bayes import (
    bayes_convergence_study,
    bayes_posterior,
    simulate_bayes_monte_carlo,
    total_probability,
)
from src.distributions import (
    binomial_pmf,
    exponential_pdf,
    normal_pdf,
    poisson_pmf,
    sample_exponential_inverse,
    sample_uniform_inverse,
    uniform_pdf,
)
from src.discrete_rv import compare_equal_mean_risk
from src.inequalities_limit import (
    chebyshev_bound_comparison,
    markov_bound_comparison,
    simulate_clt_normal_approx,
    simulate_lln,
)
from src.bivariate_discrete import analyze_bivariate_discrete, optimize_portfolio_weight
from src.multivariate_normal import (
    cholesky_decomposition,
    estimate_multivariate_normal,
    sample_multivariate_normal,
)
from src.custom_problems import (
    CategoricalNaiveBayes,
    get_weather_play_dataset,
    sequential_medical_bayes,
)


def generate_figures(fig_dir: Path) -> None:
    """Sinh 4 bộ biểu đồ kiểm chứng trực quan cho Chương 4."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Histogram + PMF/PDF tự cài đối chiếu scipy.stats
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Chương 4 — Đối chiếu PMF/PDF tự cài, SciPy và Histogram mẫu", fontsize=14, fontweight="bold")

    # (a) Binomial
    ax = axes[0, 0]
    n_b, p_b = 20, 0.35
    samp_b = rng.binomial(n_b, p_b, size=20_000)
    k_b = np.arange(0, n_b + 1)
    emp_b = np.bincount(samp_b, minlength=n_b + 1) / samp_b.size
    ax.bar(k_b, emp_b, alpha=0.45, label="Tần suất mẫu")
    ax.plot(k_b, binomial_pmf(k_b, n_b, p_b), "ro-", ms=4, label="PMF tự cài")
    ax.plot(k_b, stats.binom.pmf(k_b, n_b, p_b), "k--", lw=1.2, label="scipy.stats")
    ax.set_title(f"Nhị thức B(n={n_b}, p={p_b})")
    ax.legend(fontsize=8)

    # (b) Poisson
    ax = axes[0, 1]
    lam_p = 4.5
    samp_p = rng.poisson(lam_p, size=20_000)
    k_p = np.arange(0, 16)
    emp_p = np.bincount(samp_p[samp_p < 16], minlength=16) / samp_p.size
    ax.bar(k_p, emp_p, alpha=0.45, color="teal", label="Tần suất mẫu")
    ax.plot(k_p, poisson_pmf(k_p, lam_p), "ro-", ms=4, label="PMF tự cài")
    ax.plot(k_p, stats.poisson.pmf(k_p, lam_p), "k--", lw=1.2, label="scipy.stats")
    ax.set_title(f"Poisson(λ={lam_p})")
    ax.legend(fontsize=8)

    # (c) Normal
    ax = axes[0, 2]
    mu_n, sig_n = 2.0, 1.5
    samp_n = sample_multivariate_normal([mu_n], [[sig_n**2]], 20_000, seed=7).ravel()
    xg_n = np.linspace(mu_n - 4 * sig_n, mu_n + 4 * sig_n, 250)
    ax.hist(samp_n, bins=50, density=True, alpha=0.45, color="slateblue", label="Histogram mẫu")
    ax.plot(xg_n, normal_pdf(xg_n, mu_n, sig_n), "r-", lw=2, label="PDF tự cài")
    ax.plot(xg_n, stats.norm.pdf(xg_n, mu_n, sig_n), "k--", lw=1.2, label="scipy.stats")
    ax.set_title(f"Chuẩn N(μ={mu_n}, σ={sig_n})")
    ax.legend(fontsize=8)

    # (d) Uniform (inverse transform)
    ax = axes[1, 0]
    a_u, b_u = -2.0, 3.0
    samp_u = sample_uniform_inverse(25_000, a=a_u, b=b_u, seed=11)
    xg_u = np.linspace(a_u - 0.8, b_u + 0.8, 300)
    ax.hist(samp_u, bins=40, density=True, alpha=0.45, color="goldenrod", label="Biến đổi ngược")
    ax.plot(xg_u, uniform_pdf(xg_u, a_u, b_u), "r-", lw=2, label="PDF tự cài")
    ax.plot(xg_u, stats.uniform.pdf(xg_u, loc=a_u, scale=b_u - a_u), "k--", lw=1.2, label="scipy.stats")
    ax.set_title(f"Đều U({a_u}, {b_u}) — Inverse Transform")
    ax.legend(fontsize=8)

    # (e) Exponential (inverse transform)
    ax = axes[1, 1]
    lam_e = 1.2
    samp_e = sample_exponential_inverse(25_000, lam=lam_e, seed=19)
    xg_e = np.linspace(0.0, 6.0, 300)
    ax.hist(samp_e, bins=55, range=(0, 6), density=True, alpha=0.45, color="seagreen", label="Biến đổi ngược")
    ax.plot(xg_e, exponential_pdf(xg_e, lam_e), "r-", lw=2, label="PDF tự cài")
    ax.plot(xg_e, stats.expon.pdf(xg_e, scale=1.0 / lam_e), "k--", lw=1.2, label="scipy.stats")
    ax.set_title(f"Mũ Exp(λ={lam_e}) — Inverse Transform")
    ax.legend(fontsize=8)

    # (f) Hội tụ sai số Monte Carlo Bayes theo 1/sqrt(N)
    ax = axes[1, 2]
    conv = bayes_convergence_study([0.5, 0.3, 0.2], [0.02, 0.03, 0.05])
    ax.loglog(conv["sample_sizes"], conv["mean_max_abs_error"], "bo-", label="Sai số thực nghiệm Bayes MC")
    scale_ref = conv["mean_max_abs_error"][0] / conv["inv_sqrt_n"][0]
    ax.loglog(conv["sample_sizes"], scale_ref * conv["inv_sqrt_n"], "r--", label="Đường tham chiếu O(1/√N)")
    ax.set_title("Hội tụ Monte Carlo Bayes ~ 1/√N")
    ax.set_xlabel("Cỡ mẫu N")
    ax.set_ylabel("Sai số hậu nghiệm tối đa")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_distributions_and_bayes_mc.png", dpi=150)
    plt.close(fig)

    # 2. Luật số lớn (LLN) & Xấp xỉ chuẩn (CLT)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    lln = simulate_lln(n_max=15_000, lam=0.5, n_paths=5, seed=42)
    for idx in range(lln["running_means"].shape[0]):
        axes[0].plot(lln["n_grid"], lln["running_means"][idx], lw=1.0, alpha=0.8)
    axes[0].axhline(lln["true_mean"], color="red", ls="--", lw=2.0, label=f"Kỳ vọng lý thuyết μ = {lln['true_mean']:.1f}")
    axes[0].set_xscale("log")
    axes[0].set_title("Luật số lớn (LLN): Trung bình mẫu tích lũy X̄_n → μ")
    axes[0].set_xlabel("Số quan sát n (thang log)")
    axes[0].set_ylabel("Trung bình mẫu tích lũy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    clt = simulate_clt_normal_approx(sample_size_n=50, n_replications=20_000, lam=0.5, seed=42)
    axes[1].hist(clt["sample_means"], bins=55, density=True, alpha=0.5, color="steelblue", label="Histogram của X̄_50")
    axes[1].plot(
        clt["x_grid"],
        clt["normal_pdf_grid"],
        "r-",
        lw=2.2,
        label=f"Xấp xỉ chuẩn N({clt['theoretical_mean']:.1f}, σ²/n={clt['theoretical_var']:.2f})",
    )
    axes[1].set_title("Xấp xỉ chuẩn (CLT) cho trung bình mẫu Exp(λ=0.5), n=50")
    axes[1].set_xlabel("Giá trị trung bình mẫu X̄_n")
    axes[1].set_ylabel("Mật độ")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_lln_and_clt.png", dpi=150)
    plt.close(fig)

    # 3. Cận Markov, Chebyshev & Tối ưu phương sai danh mục 2 chiều
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    exp_samples = sample_exponential_inverse(50_000, lam=1.0, seed=99)
    mk = markov_bound_comparison(exp_samples, np.linspace(1.2, 6.0, 20), theoretical_mean=1.0)
    axes[0].plot(mk["thresholds"], mk["empirical_prob"], "bo-", ms=4, label="Thực nghiệm P(X ≥ a)")
    axes[0].plot(mk["thresholds"], mk["clipped_markov_bound"], "r--", lw=2, label="Cận Markov E[X]/a")
    axes[0].set_title("Đối chiếu cận Markov trên Exp(1)")
    axes[0].set_xlabel("Ngưỡng a")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    cb = chebyshev_bound_comparison(exp_samples, np.linspace(1.1, 5.0, 20), theoretical_mean=1.0, theoretical_var=1.0)
    axes[1].plot(cb["epsilons"], cb["empirical_prob"], "go-", ms=4, label="Thực nghiệm P(|X - μ| ≥ ε)")
    axes[1].plot(cb["epsilons"], cb["clipped_chebyshev_bound"], "r--", lw=2, label="Cận Chebyshev σ²/ε²")
    axes[1].set_title("Đối chiếu cận Chebyshev trên Exp(1)")
    axes[1].set_xlabel("Ngưỡng ε")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    x_vals = [0.0, 1.0]
    y_vals = [0.0, 1.0, 2.0]
    P_joint = [[0.10, 0.20, 0.10], [0.20, 0.30, 0.10]]
    opt = optimize_portfolio_weight(x_vals, y_vals, P_joint)
    s_grid = np.linspace(-0.2, 1.2, 200)
    var_curve = (
        (s_grid**2) * opt["VarX"]
        + ((1.0 - s_grid) ** 2) * opt["VarY"]
        + 2.0 * s_grid * (1.0 - s_grid) * opt["CovXY"]
    )
    axes[2].plot(s_grid, var_curve, "b-", lw=2, label="Var(sX + (1-s)Y)")
    axes[2].axvline(opt["optimal_s"], color="red", ls="--", label=f"s* = {opt['optimal_s']:.4f}")
    axes[2].scatter([opt["optimal_s"]], [opt["min_variance"]], color="red", zorder=5)
    axes[2].set_title("Tối ưu tỷ trọng danh mục s*")
    axes[2].set_xlabel("Tỷ trọng s")
    axes[2].set_ylabel("Phương sai")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_bounds_and_portfolio.png", dpi=150)
    plt.close(fig)

    # 4. Chuẩn nhiều chiều (Cholesky)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    mu_true = np.array([1.5, -1.0])
    cov_true = np.array([[4.0, 2.2], [2.2, 2.5]])
    mvn_samples = sample_multivariate_normal(mu_true, cov_true, n_samples=3_000, seed=42)
    est = estimate_multivariate_normal(mvn_samples)
    ax.scatter(mvn_samples[:, 0], mvn_samples[:, 1], s=8, alpha=0.3, label="Mẫu sinh qua Cholesky")
    ax.scatter([mu_true[0]], [mu_true[1]], c="red", marker="x", s=120, lw=3, label="μ thật")
    ax.scatter([est["mean_hat"][0]], [est["mean_hat"][1]], c="gold", edgecolors="black", s=90, label="μ̂ ước lượng")
    ax.set_title("Sinh mẫu N(μ, Λ) bằng Cholesky (Chương 2) & Ước lượng lại")
    ax.set_xlabel("X₁")
    ax.set_ylabel("X₂")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_multivariate_normal_cholesky.png", dpi=150)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    fig_dir = base_dir / "figures"

    print("=" * 72)
    print("CHƯƠNG 4: TỔ HỢP VÀ XÁC SUẤT — KẾT QUẢ CHẠY & ĐỐI CHIẾU ORACLE")
    print("=" * 72)

    # 4.1 Tổ hợp
    print("\n[4.1] Tổ hợp an toàn số học, Nhị thức & Siêu bội:")
    print(f"  P_5 = {permutation(5)}, A_5^3 = {arrangement(5, 3)}, C_5^2 = {combination(5, 2)}")
    print(f"  ln C(2000, 1000) = {combination(2000, 1000, use_log=True):.6f} (không tràn float64!)")
    b_p = binomial_prob(3, 10, 0.3)
    h_p = hypergeometric_prob(2, 20, 5, 4)
    print(f"  Binomial(k=3; n=10, p=0.3) = {b_p:.9f} | scipy = {stats.binom.pmf(3, 10, 0.3):.9f}")
    print(f"  Hypergeom(k=2; N=20,K=5,n=4)= {h_p:.9f} | scipy = {stats.hypergeom.pmf(2, 20, 5, 4):.9f}")

    # 4.2 Bayes & Monte Carlo
    print("\n[4.2] Xác suất đầy đủ, Bayes & Mô phỏng Monte Carlo (N = 200,000):")
    priors = [0.5, 0.3, 0.2]
    liks = [0.02, 0.03, 0.05]
    mc_res = simulate_bayes_monte_carlo(priors, liks, n_samples=200_000, seed=42)
    print(f"  P(B) lý thuyết = {total_probability(priors, liks):.6f} | Monte Carlo = {mc_res['mc_p_b']:.6f}")
    print(f"  Hậu nghiệm Bayes lý thuyết: { np.round(bayes_posterior(priors, liks), 5) }")
    print(f"  Hậu nghiệm Monte Carlo   : { np.round(mc_res['mc_posterior'], 5) }")

    # 4.4 Bảng phân phối rời rạc & So sánh rủi ro
    print("\n[4.4] Đặc trưng đại lượng rời rạc & So sánh rủi ro:")
    risk = compare_equal_mean_risk([-10, 10, 30], [0.2, 0.6, 0.2], [-30, 10, 50], [0.25, 0.5, 0.25])
    print(f"  Dự án A: EX={risk['summary_A']['EX']}, DX={risk['summary_A']['DX']}, Med={risk['summary_A']['MedX']}, Mod={risk['summary_A']['ModX']}")
    print(f"  Dự án B: EX={risk['summary_B']['EX']}, DX={risk['summary_B']['DX']}, Med={risk['summary_B']['MedX']}, Mod={risk['summary_B']['ModX']}")
    print(f"  => Phương án ít rủi ro hơn: Dự án {risk['safer_option']}")

    # 4.6 Vector 2D rời rạc
    print("\n[4.6] Vector ngẫu nhiên 2 chiều rời rạc & Tỷ lệ tối ưu s*:")
    x_v, y_v = [0, 1], [0, 1, 2]
    P_xy = [[0.10, 0.20, 0.10], [0.20, 0.30, 0.10]]
    biv = analyze_bivariate_discrete(x_v, y_v, P_xy)
    opt = optimize_portfolio_weight(x_v, y_v, P_xy)
    print(f"  EX={biv['EX']:.4f}, EY={biv['EY']:.4f}, Cov(X,Y)={biv['CovXY']:.4f}, Corr={biv['CorrXY']:.6f}")
    print(f"  E(Y | X) = {biv['E_Y_given_X']}")
    print(f"  Tỷ lệ tối ưu s* = {opt['optimal_s']:.6f} (53/81 = {53/81:.6f}), Var_min = {opt['min_variance']:.6f}")

    # 4.7 Chuẩn nhiều chiều Cholesky
    print("\n[4.7] Khai triển Cholesky & Phân phối chuẩn nhiều chiều (N = 50,000):")
    mu_true = np.array([2.0, -1.0, 0.5])
    cov_true = np.array([[4.0, 1.2, -0.8], [1.2, 3.0, 0.5], [-0.8, 0.5, 2.0]])
    L = cholesky_decomposition(cov_true)
    samples_mvn = sample_multivariate_normal(mu_true, cov_true, n_samples=50_000, seed=42)
    est_mvn = estimate_multivariate_normal(samples_mvn)
    print(f"  Sai số tái tạo ||L @ L.T - Lambda||_F = {np.linalg.norm(L @ L.T - cov_true):.2e}")
    print(f"  Sai số ||mu_hat - mu||_inf             = {np.max(np.abs(est_mvn['mean_hat'] - mu_true)):.4f}")
    print(f"  Sai số ||Lambda_hat - Lambda||_F       = {np.linalg.norm(est_mvn['cov_unbiased'] - cov_true):.4f}")

    # 4.8 Bài tự đặt
    print("\n[4.8A] Bài tự đặt 1 — Chẩn đoán y khoa nhiều bước Bayes vs Monte Carlo:")
    med = sequential_medical_bayes(0.01, 0.99, 0.95, n_positive_tests=2, n_monte_carlo=300_000, seed=42)
    print(f"  Lý thuyết P(D|+1), P(D|+1,+2) = {np.round(med['analytic_disease_prob_by_step'], 5)}")
    print(f"  Monte Carlo                   = {np.round(med['mc_disease_prob_by_step'], 5)}")

    print("\n[4.8B] Bài tự đặt 2 — Categorical Naive Bayes (Laplace alpha=1.0):")
    X_tr, y_tr, X_te, min_cats = get_weather_play_dataset()
    clf = CategoricalNaiveBayes(alpha=1.0, min_categories=min_cats).fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    preds = clf.predict(X_te)
    for i, (row, pr, pd) in enumerate(zip(X_te, probs, preds)):
        print(f"  Mẫu test {i+1} {row.tolist()} -> P(No)={pr[0]:.4f}, P(Yes)={pr[1]:.4f} => Dự đoán: {'Yes' if pd == 1 else 'No'}")

    generate_figures(fig_dir)
    print(f"\nĐã xuất thành công 4 biểu đồ kiểm chứng vào: {fig_dir}")


if __name__ == "__main__":
    main()
