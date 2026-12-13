"""
Phần C1 — Mini-Pipeline Học Máy Tích Hợp (Chương 1 → Chương 6).

Luồng đầu-cuối (chống rò rỉ dữ liệu):
  1. Dữ liệu thực `breast_cancer` (569 mẫu, 30 đặc trưng) -> chia stratified train/test (80/20).
  2. Chuẩn hóa Z-score CHỈ fit trên tập train (Ch.6), rồi biến đổi tập test.
  3. Giảm chiều 30D -> 5D bằng `pca_from_scratch` tự cài (Ch.2 Jacobi) chỉ fit trên tập train;
     kiểm tra hiệp phương sai chiếu xác định dương bằng Sylvester & Cholesky (Ch.2).
  4. Kiểm chứng gradient & Hessian giải tích của hồi quy Logistic + L2 bằng sai phân trung tâm (Ch.3).
  5. Tối ưu hóa bằng Gradient Descent (Armijo, Ch.5) và Newton giải hệ tuyến tính bằng Gauss–Jordan (Ch.1);
     đối chiếu `scipy.optimize.minimize`.
  6. Đánh giá trên tập test: MLE & MAP Beta–Bernoulli cho độ chính xác (Ch.6), khoảng tin cậy 95%
     Wilson/Wald (Ch.6), và so sánh với bộ phân loại sinh Gaussian (MLE + Bayes, Ch.4 + Ch.6).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA as SklearnPCA

from solvers import (
    ch1_linear_algebra as ch1,
    ch2_vector_spaces as ch2,
    ch3_matrix_calculus as ch3,
    ch5_optimization as ch5,
    ch6_estimation as ch6,
)


def _stratified_split(
    X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_ratio)))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _newton_logistic_ch1(
    X_aug: np.ndarray,
    y: np.ndarray,
    lam: float,
    tol: float = 1e-8,
    max_iter: int = 30,
) -> dict:
    """Giải tối ưu Logistic + L2 bằng phương pháp Newton, mỗi bước giải H d = -g bằng Gauss–Jordan (Ch.1)."""
    n, p = X_aug.shape
    w = np.zeros(p, dtype=float)
    reg_mask = np.ones(p, dtype=float)
    reg_mask[0] = 0.0  # Không điều chuẩn hệ số chặn (bias)

    def loss_fn(v: np.ndarray) -> float:
        z = X_aug @ v
        return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * np.sum(reg_mask * (v**2)))

    def grad_fn(v: np.ndarray) -> np.ndarray:
        probs = _sigmoid(X_aug @ v)
        return (X_aug.T @ (probs - y)) / n + lam * reg_mask * v

    def hess_fn(v: np.ndarray) -> np.ndarray:
        probs = _sigmoid(X_aug @ v)
        s = probs * (1.0 - probs)
        return (X_aug.T * s) @ X_aug / n + np.diag(lam * reg_mask + 1e-10)

    history = [loss_fn(w)]
    converged = False
    for it in range(1, max_iter + 1):
        g = grad_fn(w)
        if float(np.linalg.norm(g)) < tol:
            converged = True
            break
        H = hess_fn(w)
        # Giải H @ step = -g bằng thuật toán Gauss–Jordan chọn pivot tự cài ở Chương 1!
        step = ch1.solve_gj(H, -g, pivoting="partial")
        # Backtracking nhẹ đảm bảo giảm hàm mục tiêu
        alpha = 1.0
        f_cur = history[-1]
        while alpha > 1e-6 and loss_fn(w + alpha * step) > f_cur + 1e-4 * alpha * float(g @ step):
            alpha *= 0.5
        w = w + alpha * step
        history.append(loss_fn(w))
        if float(np.linalg.norm(grad_fn(w))) < tol:
            converged = True
            break

    return {
        "w": w,
        "loss": history[-1],
        "grad_norm": float(np.linalg.norm(grad_fn(w))),
        "iters": len(history) - 1,
        "converged": converged,
        "history": history,
    }


def run_integrated_pipeline(
    k_pca: int = 5,
    lam: float = 0.05,
    seed: int = 42,
    save_plot: str | Path | None = None,
) -> dict:
    """Chạy trọn vẹn Mini-pipeline ML tích hợp từ Chương 1 → Chương 6."""
    data = load_breast_cancer()
    X_raw = data.data.astype(float)
    y = data.target.astype(float)
    X_train, X_test, y_train, y_test = _stratified_split(X_raw, y, test_ratio=0.2, seed=seed)

    # 1. Chuẩn hóa chỉ fit trên train (chống data leakage) dùng thống kê Ch.6
    stats_cols = [ch6.raw_sample_stats(X_train[:, j]) for j in range(X_train.shape[1])]
    mu_train = np.array([s["mean"] for s in stats_cols], dtype=float)
    sd_train = np.array([s["std_biased"] for s in stats_cols], dtype=float)
    X_train_std = (X_train - mu_train) / sd_train
    X_test_std = (X_test - mu_train) / sd_train

    # 2. PCA từ đầu (Ch.2) trên tập train + đối chiếu sklearn.PCA
    pca_res = ch2.pca_from_scratch(X_train_std, k=k_pca)
    Z_train = pca_res["X_projected"]
    W_k = pca_res["components"]
    Z_test = (X_test_std - pca_res["mean"]) @ W_k

    sk_pca = SklearnPCA(n_components=k_pca).fit(X_train_std)
    pca_var_diff = float(np.max(np.abs(pca_res["explained_variance_ratio"] - sk_pca.explained_variance_ratio_)))

    # Kiểm tra hiệp phương sai không gian chiếu xác định dương (Ch.2 Sylvester + Cholesky)
    cov_z = (Z_train.T @ Z_train) / (Z_train.shape[0] - 1)
    cov_z_is_pd, _ = ch2.check_sylvester(cov_z)
    L_cov = ch2.cholesky_decomposition(cov_z)
    chol_err = float(np.linalg.norm(L_cov @ L_cov.T - cov_z, "fro"))

    # 3. Định nghĩa Logistic Regression + L2 & kiểm chứng đạo hàm (Ch.3)
    X_tr_aug = np.hstack([np.ones((Z_train.shape[0], 1)), Z_train])
    X_te_aug = np.hstack([np.ones((Z_test.shape[0], 1)), Z_test])
    p = X_tr_aug.shape[1]
    reg_mask = np.ones(p, dtype=float)
    reg_mask[0] = 0.0

    def loss_fn(v: np.ndarray) -> float:
        z = X_tr_aug @ v
        return float(np.mean(np.logaddexp(0.0, z) - y_train * z) + 0.5 * lam * np.sum(reg_mask * (v**2)))

    def grad_fn(v: np.ndarray) -> np.ndarray:
        probs = _sigmoid(X_tr_aug @ v)
        return (X_tr_aug.T @ (probs - y_train)) / X_tr_aug.shape[0] + lam * reg_mask * v

    def hess_fn(v: np.ndarray) -> np.ndarray:
        probs = _sigmoid(X_tr_aug @ v)
        s = probs * (1.0 - probs)
        return (X_tr_aug.T * s) @ X_tr_aug / X_tr_aug.shape[0] + np.diag(lam * reg_mask)

    w_probe = np.linspace(-0.2, 0.2, p)
    g_analytic = grad_fn(w_probe)
    g_numeric = ch3.numerical_gradient_nd(loss_fn, w_probe, delta=1e-5)
    grad_rel_err = float(np.linalg.norm(g_analytic - g_numeric) / max(1.0, np.linalg.norm(g_analytic)))
    H_probe = hess_fn(w_probe)
    hess_is_pd, _ = ch2.check_sylvester(H_probe)

    # 4. Tối ưu hóa (Ch.5 GD Armijo vs Newton dùng Ch.1 Gauss–Jordan) + Oracle scipy
    gd_res = ch5.gradient_descent(
        loss_fn,
        grad_fn,
        x0=np.zeros(p),
        learning_rate=1.0,
        max_iter=500,
        tol=1e-7,
        backtracking=True,
    )
    gd_losses = [float(v) for v in gd_res["history"]]
    newton_res = _newton_logistic_ch1(X_tr_aug, y_train, lam=lam, tol=1e-8, max_iter=30)

    scipy_res = minimize(loss_fn, np.zeros(p), jac=grad_fn, method="BFGS", options={"gtol": 1e-9})
    w_diff_gd = float(np.linalg.norm(gd_res["x"] - scipy_res.x))
    w_diff_newton = float(np.linalg.norm(newton_res["w"] - scipy_res.x))

    # 5. Đánh giá thống kê trên tập test (Ch.6 MLE, MAP Beta–Bernoulli, CI 95%) & GGC (Ch.4 + Ch.6)
    y_pred_log = (_sigmoid(X_te_aug @ newton_res["w"]) >= 0.5).astype(float)
    n_test = int(y_test.size)
    n_correct = int(np.sum(y_pred_log == y_test))
    acc_mle = n_correct / n_test

    map_res = ch6.map_beta_bernoulli(n_correct, n_test, alpha=2.0, beta=2.0)
    ci_wilson_lo, ci_wilson_hi = ch6.ci_proportion(n_correct, n_test, confidence=0.95, method="wilson")
    ci_wald_lo, ci_wald_hi = ch6.ci_proportion(n_correct, n_test, confidence=0.95, method="wald")

    ggc = ch6.GaussianGenerativeClassifier(unbiased_cov=False).fit(Z_train, y_train.astype(int))
    y_pred_ggc = ggc.predict(Z_test)
    acc_ggc = float(np.mean(y_pred_ggc == y_test.astype(int)))

    result = {
        "n_train": int(X_train.shape[0]),
        "n_test": n_test,
        "k_pca": k_pca,
        "pca_explained_var_sum": float(np.sum(pca_res["explained_variance_ratio"])),
        "pca_var_diff_vs_sklearn": pca_var_diff,
        "cov_z_is_pd": cov_z_is_pd,
        "cov_z_chol_err": chol_err,
        "grad_check_rel_err": grad_rel_err,
        "hess_is_pd": hess_is_pd,
        "gd_iters": int(gd_res["iterations"]),
        "gd_grad_norm": float(gd_res["grad_norm"]),
        "gd_converged": bool(gd_res["converged"]),
        "gd_w_diff_vs_scipy": w_diff_gd,
        "newton_iters": int(newton_res["iters"]),
        "newton_grad_norm": float(newton_res["grad_norm"]),
        "newton_converged": bool(newton_res["converged"]),
        "newton_w_diff_vs_scipy": w_diff_newton,
        "logistic_test_correct": n_correct,
        "logistic_test_accuracy_mle": acc_mle,
        "logistic_test_accuracy_map": float(map_res["theta_map"]),
        "logistic_ci95_wilson": (float(ci_wilson_lo), float(ci_wilson_hi)),
        "logistic_ci95_wald": (float(ci_wald_lo), float(ci_wald_hi)),
        "ggc_test_accuracy": acc_ggc,
    }

    if save_plot is not None:
        _save_summary_figure(
            Path(save_plot),
            Z_test,
            y_test,
            newton_res["w"],
            gd_losses,
            newton_res["history"],
            scipy_res.fun,
            n_correct,
            n_test,
            map_res,
            {"lower": ci_wilson_lo, "upper": ci_wilson_hi},
        )

    return result


def _save_summary_figure(
    out_path: Path,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    w_opt: np.ndarray,
    gd_losses: list[float],
    newton_losses: list[float],
    f_star: float,
    n_correct: int,
    n_test: int,
    map_res: dict,
    ci_wilson: dict,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # Panel 1: 2D PCA projection of test set
    ax = axes[0]
    m0 = y_test == 0
    m1 = y_test == 1
    ax.scatter(Z_test[m0, 0], Z_test[m0, 1], c="#ef4444", alpha=0.8, label="Ác tính (0)", edgecolors="white", s=42)
    ax.scatter(Z_test[m1, 0], Z_test[m1, 1], c="#2563eb", alpha=0.8, label="Lành tính (1)", edgecolors="white", s=42)
    x_grid = np.linspace(Z_test[:, 0].min() - 0.5, Z_test[:, 0].max() + 0.5, 200)
    if abs(w_opt[2]) > 1e-8:
        y_line = -(w_opt[0] + w_opt[1] * x_grid) / w_opt[2]
        y_min, y_max = Z_test[:, 1].min() - 1.0, Z_test[:, 1].max() + 1.0
        mask = (y_line >= y_min) & (y_line <= y_max)
        ax.plot(x_grid[mask], y_line[mask], "k--", lw=1.8, label="Biên quyết định (PC1–PC2)")
    ax.set_title("1. Chiếu PCA từ đầu (Ch.2) trên tập Test", fontsize=11, fontweight="bold")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel 2: GD vs Newton convergence
    ax = axes[1]
    gd_gap = [max(v - f_star, 1e-14) for v in gd_losses]
    nw_gap = [max(v - f_star, 1e-14) for v in newton_losses]
    ax.semilogy(range(len(gd_gap)), gd_gap, color="#2563eb", lw=2.0, label=f"GD Armijo ({len(gd_gap)-1} vòng)")
    ax.semilogy(range(len(nw_gap)), nw_gap, "o-", color="#16a34a", lw=2.2, ms=5, label=f"Newton + GJ Ch.1 ({len(nw_gap)-1} vòng)")
    ax.set_title("2. Hội tụ tối ưu Logistic L2 (Ch.1 + Ch.3 + Ch.5)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Số vòng lặp")
    ax.set_ylabel("L(w_k) - L(w*) (log)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel 3: Posterior Beta(alpha + m, beta + n - m) & 95% Wilson CI
    ax = axes[2]
    a_post = 2.0 + n_correct
    b_post = 2.0 + (n_test - n_correct)
    thetas = np.linspace(0.80, 1.0, 400)
    log_pdf = (a_post - 1) * np.log(np.clip(thetas, 1e-12, 1.0)) + (b_post - 1) * np.log(np.clip(1.0 - thetas, 1e-12, 1.0))
    pdf = np.exp(log_pdf - np.max(log_pdf))
    pdf /= np.trapezoid(pdf, thetas)
    ax.plot(thetas, pdf, color="#7e22ce", lw=2.2, label=f"Hậu nghiệm Beta({int(a_post)}, {int(b_post)})")
    ax.axvspan(ci_wilson["lower"], ci_wilson["upper"], color="#ddd6fe", alpha=0.55, label=f"CI 95% Wilson [{ci_wilson['lower']:.3f}, {ci_wilson['upper']:.3f}]")
    ax.axvline(n_correct / n_test, color="#dc2626", ls="--", lw=1.8, label=f"MLE = {n_correct/n_test:.4f}")
    ax.axvline(map_res["theta_map"], color="#16a34a", ls=":", lw=2.0, label=f"MAP = {map_res['theta_map']:.4f}")
    ax.set_title("3. Ước lượng MLE / MAP & CI 95% (Ch.4 + Ch.6)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Độ chính xác p trên tập Test")
    ax.set_ylabel("Mật độ hậu nghiệm")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out_img = Path(__file__).resolve().parent / "pipeline_summary.png"
    res = run_integrated_pipeline(save_plot=out_img)
    print("=== KẾT QUẢ MINI-PIPELINE TÍCH HỢP (CH.1 -> CH.6) ===")
    for k, v in res.items():
        print(f"  {k:28s}: {v}")
