"""Script tổng hợp chạy minh họa toàn bộ Chương 6 và xuất 4 bộ biểu đồ kiểm chứng."""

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
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

from src.sample_stats import (
    build_interval_table,
    frequency_table_stats,
    interval_table_stats,
    multivariate_sample_stats,
    raw_sample_stats,
    simulate_variance_bias,
)
from src.confidence_intervals import (
    ci_mean_known_var,
    ci_mean_unknown_var,
    ci_proportion,
    ci_variance_chi2,
    simulate_ci_coverage,
)
from src.ols import ols_polynomial_fit, ols_simple_closed_form
from src.mle import (
    mle_binomial,
    mle_categorical,
    mle_exponential,
    mle_multivariate_normal,
    mle_normal_1d,
    mle_poisson,
    simulate_mle_error_rate,
)
from src.map_estimation import beta_pdf, map_beta_bernoulli, study_prior_influence
from src.custom_problems import (
    GaussianGenerativeClassifier,
    ev_battery_ci_and_coverage_experiment,
    linear_regression_mle_map_ridge,
)


def generate_figures(fig_dir: Path) -> None:
    """Sinh 4 bộ biểu đồ kiểm chứng trực quan cho Chương 6."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Tính chệch của S^2 vs S'^2 & Độ phủ Khoảng tin cậy (20,000 mẫu)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    n_grid = np.arange(2, 26)
    emp_s2, emp_s2_unb = [], []
    true_sig2 = 10.0
    for n_val in n_grid:
        b_res = simulate_variance_bias(sample_size_n=int(n_val), true_sigma2=true_sig2, n_simulations=8_000, seed=int(n_val))
        emp_s2.append(b_res["empirical_E_S2"])
        emp_s2_unb.append(b_res["empirical_E_S2_unbiased"])

    axes[0].plot(n_grid, emp_s2, "ro-", ms=4, label="Thực nghiệm E[S²] (chệch)")
    axes[0].plot(n_grid, ((n_grid - 1.0) / n_grid) * true_sig2, "k--", lw=1.4, label="Lý thuyết (n-1)/n · σ²")
    axes[0].plot(n_grid, emp_s2_unb, "bs-", ms=4, label="Thực nghiệm E[S'²] (không chệch)")
    axes[0].axhline(true_sig2, color="green", ls=":", lw=2, label=f"σ² thật = {true_sig2}")
    axes[0].set_title("Độ chệch của S² so với S'² theo cỡ mẫu n")
    axes[0].set_xlabel("Cỡ mẫu n")
    axes[0].set_ylabel("Kỳ vọng phương sai mẫu")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    cov = simulate_ci_coverage(confidence=0.95, n_simulations=20_000, seed=42)
    labels = ["μ (σ² biết, 2s)", "μ (Student, 2s)", "μ (Student, 1s)", "σ² (χ², 2s)", "p (Wald, 2s)", "p (Wilson, 2s)"]
    vals = [
        cov["mean_known_two_sided"],
        cov["mean_unknown_student_two_sided"],
        cov["mean_unknown_student_left"],
        cov["variance_chi2_two_sided"],
        cov["proportion_wald_two_sided"],
        cov["proportion_wilson_two_sided"],
    ]
    bars = axes[1].bar(labels, vals, color="steelblue", alpha=0.8)
    axes[1].axhline(0.95, color="red", ls="--", lw=2, label="Mức tin cậy γ = 0.95")
    axes[1].set_ylim(0.90, 0.98)
    axes[1].set_title("Độ phủ thực nghiệm trên 20,000 mẫu lặp")
    axes[1].tick_params(axis="x", rotation=20)
    for bar, v in zip(bars, vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_variance_bias_and_ci_coverage.png", dpi=150)
    plt.close(fig)

    # 2. Hồi quy OLS đa thức & So sánh MLE vs MAP (Ridge)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    x_obs = np.linspace(-2.5, 2.5, 18)
    y_true_fn = lambda t: 1.5 - 0.8 * t + 0.9 * (t**2) - 0.25 * (t**3)
    y_obs = y_true_fn(x_obs) + rng.normal(0.0, 0.65, size=x_obs.size)
    poly3 = ols_polynomial_fit(x_obs, y_obs, degree=3)
    xg = np.linspace(-2.6, 2.6, 250)
    yg_ols = sum(c * (xg**k) for k, c in enumerate(poly3["coefficients_asc"]))

    axes[0].scatter(x_obs, y_obs, c="black", zorder=4, label="Dữ liệu mẫu nhiễu")
    axes[0].plot(xg, y_true_fn(xg), "g--", lw=1.8, label="Hàm bậc 3 thật")
    axes[0].plot(xg, yg_ols, "r-", lw=2, label="OLS (Phương trình chuẩn Ch.1 & Grad Ch.3-5)")
    axes[0].set_title("Hồi quy đa thức OLS tự cài đặt")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Bậc cao (degree=9) trên mẫu nhỏ để thấy MAP/Ridge điều chuẩn so với MLE/OLS
    X_deg9 = np.column_stack([x_obs**k for k in range(1, 10)])
    rr = linear_regression_mle_map_ridge(X_deg9, y_obs, noise_sigma2=0.5, prior_tau2=0.25, fit_intercept=True)
    Xg_deg9 = np.column_stack([xg**k for k in range(1, 10)])
    Xg_aug = np.column_stack([np.ones_like(xg), Xg_deg9])
    axes[1].scatter(x_obs, y_obs, c="black", zorder=4, label="Dữ liệu mẫu (n=18)")
    axes[1].plot(xg, y_true_fn(xg), "g--", lw=1.8, label="Hàm gốc")
    axes[1].plot(xg, Xg_aug @ rr["beta_mle"], "r:", lw=1.8, label="MLE / OLS bậc 9 (dao động mạnh)")
    axes[1].plot(xg, Xg_aug @ rr["beta_map"], "b-", lw=2.2, label=f"MAP / Ridge (λ={rr['lambda_ridge']:.1f})")
    axes[1].set_ylim(-6.0, 12.0)
    axes[1].set_title("Liên hệ Hồi quy Tuyến tính MLE vs MAP (Ridge)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_ols_and_ridge_map.png", dpi=150)
    plt.close(fig)

    # 3. Sai số MLE ~ 1/sqrt(n) & Ảnh hưởng tiên nghiệm Beta–Bernoulli MAP
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    mle_conv = simulate_mle_error_rate(true_lam=2.0)
    axes[0].loglog(mle_conv["sample_sizes"], mle_conv["rmse"], "bo-", label="RMSE thực nghiệm của λ̂_MLE")
    axes[0].loglog(mle_conv["sample_sizes"], mle_conv["theoretical_se"], "r--", label="Cận lý thuyết λ / √n")
    axes[0].set_title("Tốc độ giảm sai số MLE theo quy luật 1/√n")
    axes[0].set_xlabel("Cỡ mẫu n")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    th_grid = np.linspace(0.001, 0.999, 400)
    alpha_0, beta_0 = 4.0, 4.0  # Tiên nghiệm tin đồng xu cân đối quanh 0.5
    axes[1].plot(th_grid, beta_pdf(th_grid, alpha_0, beta_0), "k--", lw=1.6, label="Tiên nghiệm Beta(4, 4)")
    for n_ex, m_ex, col in [(5, 4, "darkorange"), (20, 15, "seagreen"), (100, 75, "royalblue")]:
        est_b = map_beta_bernoulli(m_ex, n_ex, alpha=alpha_0, beta=beta_0)
        axes[1].plot(
            th_grid,
            beta_pdf(th_grid, est_b["alpha_post"], est_b["beta_post"]),
            color=col,
            lw=2,
            label=f"n={n_ex}, m={m_ex}: MAP={est_b['theta_map']:.3f}, MLE={est_b['theta_mle']:.3f}",
        )
    axes[1].axvline(0.75, color="red", ls=":", label="Tỷ lệ mẫu m/n = 0.75")
    axes[1].set_title("MAP vs MLE trong mô hình Beta–Bernoulli khi n tăng")
    axes[1].set_xlabel("Tham số θ")
    axes[1].set_ylabel("Mật độ hậu nghiệm")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_mle_rate_and_map_posterior.png", dpi=150)
    plt.close(fig)

    # 4. Bộ phân loại sinh Gaussian (QDA bằng MLE + Quy tắc Bayes) trên 2 đặc trưng Iris
    iris = load_iris()
    X_iris = iris.data[:, :2]
    y_iris = iris.target
    clf = GaussianGenerativeClassifier(unbiased_cov=False).fit(X_iris, y_iris)

    x_min, x_max = X_iris[:, 0].min() - 0.5, X_iris[:, 0].max() + 0.5
    y_min, y_max = X_iris[:, 1].min() - 0.5, X_iris[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 220), np.linspace(y_min, y_max, 220))
    grid_preds = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.contourf(xx, yy, grid_preds, alpha=0.28, cmap="viridis")
    scatter = ax.scatter(X_iris[:, 0], X_iris[:, 1], c=y_iris, cmap="viridis", edgecolors="k", s=35)
    for k, mu_k in enumerate(clf.means_ or []):
        ax.scatter([mu_k[0]], [mu_k[1]], c="red", marker="X", s=130, edgecolors="white")
    ax.set_title("Bài tự đặt ML: Phân loại sinh Gaussian (MLE μ̂_k, Λ̂_k + Quy tắc Bayes)")
    ax.set_xlabel("Sepal length (cm)")
    ax.set_ylabel("Sepal width (cm)")
    ax.legend(*scatter.legend_elements(), title="Lớp Iris")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_gaussian_generative_classifier.png", dpi=150)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    fig_dir = base_dir / "figures"

    print("=" * 74)
    print("CHƯƠNG 6: ĐẶC TRƯNG MẪU & PHƯƠNG PHÁP ƯỚC LƯỢNG — KẾT QUẢ & ORACLE")
    print("=" * 74)

    # 6.1 Đặc trưng mẫu & Độ chệch S^2
    print("\n[6.1] Đặc trưng mẫu (dữ liệu thô, bảng tần số, bảng khoảng) & Độ chệch S²:")
    raw = [2, 4, 4, 4, 6]
    st_raw = raw_sample_stats(raw)
    st_freq = frequency_table_stats([2, 4, 6], [1, 3, 1])
    print(f"  Mẫu thô [2,4,4,4,6]: X̄={st_raw['mean']}, S²={st_raw['s2_biased']}, S'²={st_raw['s2_unbiased']}")
    print(f"  Bảng tần số        : X̄={st_freq['mean']}, S²={st_freq['s2_biased']}, S'²={st_freq['s2_unbiased']}")

    rng = np.random.default_rng(42)
    large_data = rng.normal(50.0, 8.0, size=500)
    itab = build_interval_table(large_data, n_bins=10)
    st_grp = interval_table_stats(itab["lower_bounds"], itab["upper_bounds"], itab["counts"])
    print(f"  Dữ liệu n=500 -> Thô X̄={np.mean(large_data):.3f}, S'²={np.var(large_data, ddof=1):.3f} | Bảng khoảng X̄={st_grp['mean']:.3f}, S'²={st_grp['s2_unbiased']:.3f}")

    bias_sim = simulate_variance_bias(sample_size_n=5, true_sigma2=10.0, n_simulations=30_000, seed=42)
    print(f"  Mô phỏng n=5, σ²=10: E[S²]={bias_sim['empirical_E_S2']:.4f} (lý thuyết {bias_sim['theoretical_E_S2']:.1f}), E[S'²]={bias_sim['empirical_E_S2_unbiased']:.4f} (lý thuyết 10.0)")

    # 6.2 Khoảng tin cậy & Độ phủ 20,000 mẫu
    print("\n[6.2] Khoảng tin cậy & Mô phỏng độ phủ 20,000 mẫu (mức γ = 0.95):")
    cov = simulate_ci_coverage(confidence=0.95, n_simulations=20_000, seed=42)
    print(f"  Độ phủ μ (σ² biết, 2 phía / trái / phải) : {cov['mean_known_two_sided']:.4f} | {cov['mean_known_left']:.4f} | {cov['mean_known_right']:.4f}")
    print(f"  Độ phủ μ (Student, 2 phía / trái / phải) : {cov['mean_unknown_student_two_sided']:.4f} | {cov['mean_unknown_student_left']:.4f} | {cov['mean_unknown_student_right']:.4f}")
    print(f"  Độ phủ σ² (χ², 2 phía / trái / phải)     : {cov['variance_chi2_two_sided']:.4f} | {cov['variance_chi2_left']:.4f} | {cov['variance_chi2_right']:.4f}")
    print(f"  Độ phủ tỷ lệ p (Wald / Wilson, 2 phía)   : {cov['proportion_wald_two_sided']:.4f} | {cov['proportion_wilson_two_sided']:.4f}")

    # 6.3 OLS
    print("\n[6.3] Hồi quy OLS (Công thức đóng, Phương trình chuẩn Chương 1 & Gradient Chương 3-5):")
    x_s, y_s = [1, 2, 3, 4], [3, 5, 6, 10]
    ols_s = ols_simple_closed_form(x_s, y_s)
    ols_p = ols_polynomial_fit(x_s, y_s, degree=1)
    print(f"  Công thức đóng : a = {ols_s['intercept_a']:.6f}, b = {ols_s['slope_b']:.6f}, R² = {ols_s['r2']:.4f}")
    print(f"  PT chuẩn (Ch.1): {np.round(ols_p['coefficients_asc'], 6)} | Gradient (Ch.3-5): {np.round(ols_p['coefficients_grad_asc'], 6)}")

    # 6.4 MLE
    print("\n[6.4] MLE giải tích đối chiếu Gradient Ascent (Chương 5):")
    norm_d = rng.normal(3.5, 2.0, size=400)
    m_n = mle_normal_1d(norm_d, verify_numeric=True)
    print(f"  Chuẩn 1D : đóng (μ̂={m_n['mu_mle']:.5f}, σ̂²={m_n['sigma2_mle']:.5f}) | số (μ̂={m_n['mu_numeric']:.5f}, σ̂²={m_n['sigma2_numeric']:.5f})")
    cat_d = rng.choice([0, 1, 2], size=500, p=[0.2, 0.5, 0.3])
    m_c = mle_categorical(cat_d, n_categories=3, verify_numeric=True)
    print(f"  Categoric: đóng {np.round(m_c['probs_mle'], 5)} | số {np.round(m_c['probs_numeric'], 5)}")
    exp_d = rng.exponential(scale=0.4, size=400)  # true lam = 2.5
    m_e = mle_exponential(exp_d, verify_numeric=True)
    print(f"  Mũ Exp   : đóng λ̂={m_e['lam_mle']:.5f} | số λ̂={m_e['lam_numeric']:.5f}")

    # 6.5 MAP Beta-Bernoulli
    print("\n[6.5] MAP Beta–Bernoulli & Ảnh hưởng của tiên nghiệm khi n tăng:")
    prior_study = study_prior_influence(true_theta=0.7, sample_sizes=(5, 20, 100, 2000), seed=42)
    for rec in prior_study["records"]:
        print(
            f"  n={int(rec['n']):4d}, m={int(rec['m']):4d} -> MLE={rec['mle']:.4f} | "
            f"MAP Beta(1,1)={rec['map_Beta(1,1)']:.4f} | MAP Beta(3,3)={rec['map_Beta(3,3)']:.4f} | MAP Beta(2,8)={rec['map_Beta(2,8)']:.4f}"
        )

    # 6.6 Bài tự đặt
    print("\n[6.6A] Bài tự đặt 1 — Kiểm định dung lượng pin EV & Sai lầm dùng z thay cho Student-t:")
    ev = ev_battery_ci_and_coverage_experiment()
    print(f"  Mẫu n=25: CI 95% cho μ = [{ev['ci_mean_95'][0]:.2f}, {ev['ci_mean_95'][1]:.2f}], cho σ² = [{ev['ci_var_95'][0]:.2f}, {ev['ci_var_95'][1]:.2f}]")
    print(f"  Độ phủ ở mẫu nhỏ n=6: Dùng đúng Student-t = {ev['coverage_small_n_student']:.4f} | Dùng nhầm chuẩn z = {ev['coverage_small_n_naive_z']:.4f}")

    print("\n[6.6B] Bài tự đặt 2 — Bộ phân loại sinh Gaussian (MLE + Bayes) trên tập Iris (4 chiều):")
    iris = load_iris()
    ggc_mle = GaussianGenerativeClassifier(unbiased_cov=False, reg_eps=0.0).fit(iris.data, iris.target)
    qda = QuadraticDiscriminantAnalysis().fit(iris.data, iris.target)
    acc_mle = float(np.mean(ggc_mle.predict(iris.data) == iris.target))
    max_proba_diff = float(np.max(np.abs(ggc_mle.predict_proba(iris.data) - qda.predict_proba(iris.data))))
    print(f"  Độ chính xác phân loại (MLE + Bayes) trên Iris = {acc_mle*100:.2f}%")
    print(f"  Sai số xác suất hậu nghiệm tối đa so với sklearn QDA = {max_proba_diff:.2e}")

    generate_figures(fig_dir)
    print(f"\nĐã xuất thành công 4 biểu đồ kiểm chứng vào: {fig_dir}")


if __name__ == "__main__":
    main()
