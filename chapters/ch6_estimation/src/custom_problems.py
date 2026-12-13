"""Bài 6.6: Hai bài toán tự đặt Chương 6 (1 bài cơ bản Khoảng tin cậy + 1 bài ML Sinh Gaussian & Ridge-MAP).

1. Bài tự đặt 6A (Cơ bản): Kiểm định quãng đường pin xe điện trên dữ liệu tự sinh, lập khoảng tin cậy
   95% cho trung bình & phương sai, lặp 20,000 mẫu chứng minh độ phủ đúng bằng gamma và phân tích sai lầm
   nếu thay Student-t bằng phân vị chuẩn z khi cỡ mẫu nhỏ.
2. Bài tự đặt 6B (Ứng dụng ML):
   - Bộ phân loại sinh Gaussian (GaussianGenerativeClassifier): ước lượng pi_k, mu_k, Lambda_k bằng MLE
     theo từng lớp rồi phân loại bằng quy tắc Bayes (kết nối trực tiếp Chương 4 và Chương 6).
   - Hồi quy tuyến tính theo MLE và MAP (chứng minh nghiệm MAP với tiên nghiệm chuẩn chính là Hồi quy Ridge).
"""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike

from .confidence_intervals import ci_mean_unknown_var, ci_variance_chi2
from .foundations_ch1_3_5 import cholesky_spd, gauss_jordan_inverse
from .mle import mle_multivariate_normal
from .quantiles import normal_ppf, student_t_ppf


# =====================================================================
# Bài tự đặt 6A: Khoảng tin cậy & Khảo sát độ phủ dung lượng pin xe điện
# =====================================================================
def ev_battery_ci_and_coverage_experiment(
    true_mu: float = 480.0,
    true_sigma: float = 15.0,
    sample_n: int = 25,
    small_n: int = 6,
    confidence: float = 0.95,
    n_simulations: int = 20_000,
    seed: int = 2026,
) -> dict[str, object]:
    """Thực nghiệm khoảng tin cậy trên mẫu cụ thể và khảo sát độ phủ 20,000 mẫu lặp."""
    if n_simulations < 10_000:
        raise ValueError("n_simulations phải >= 10,000.")

    rng = np.random.default_rng(seed)
    single_sample = rng.normal(loc=true_mu, scale=true_sigma, size=sample_n)
    ci_mu = ci_mean_unknown_var(single_sample, confidence=confidence, side="two-sided")
    ci_var = ci_variance_chi2(single_sample, confidence=confidence, side="two-sided")

    alpha = 1.0 - confidence
    # Mô phỏng độ phủ đúng với Student-t và Chi2 tại sample_n
    sim_mat = rng.normal(loc=true_mu, scale=true_sigma, size=(n_simulations, sample_n))
    xb = np.mean(sim_mat, axis=1)
    ss = np.sum((sim_mat - xb[:, None]) ** 2, axis=1)
    sp = np.sqrt(ss / (sample_n - 1.0))
    t_crit = student_t_ppf(1.0 - 0.5 * alpha, sample_n - 1.0)
    cov_student = float(np.mean(np.abs(xb - true_mu) <= t_crit * sp / math.sqrt(sample_n)))

    # So sánh ở mẫu nhỏ small_n (n=6): dùng đúng Student-t vs dùng nhầm phân vị chuẩn z
    small_mat = rng.normal(loc=true_mu, scale=true_sigma, size=(n_simulations, small_n))
    xb_s = np.mean(small_mat, axis=1)
    sp_s = np.sqrt(np.sum((small_mat - xb_s[:, None]) ** 2, axis=1) / (small_n - 1.0))
    t_small = student_t_ppf(1.0 - 0.5 * alpha, small_n - 1.0)
    z_naive = normal_ppf(1.0 - 0.5 * alpha)

    cov_small_student = float(np.mean(np.abs(xb_s - true_mu) <= t_small * sp_s / math.sqrt(small_n)))
    cov_small_naive_z = float(np.mean(np.abs(xb_s - true_mu) <= z_naive * sp_s / math.sqrt(small_n)))

    return {
        "single_sample": single_sample,
        "sample_mean": float(np.mean(single_sample)),
        "sample_var_unbiased": float(np.var(single_sample, ddof=1)),
        "ci_mean_95": ci_mu,
        "ci_var_95": ci_var,
        "coverage_student_n25": cov_student,
        "coverage_small_n_student": cov_small_student,
        "coverage_small_n_naive_z": cov_small_naive_z,
    }


# =====================================================================
# Bài tự đặt 6B (Phần 1): Bộ phân loại sinh Gaussian (MLE + Quy tắc Bayes)
# =====================================================================
class GaussianGenerativeClassifier:
    """Bộ phân loại sinh dùng phân phối chuẩn nhiều chiều (nối Chương 4 và Chương 6).

    - Giai đoạn huấn luyện (Chương 6 — MLE):
      Với mỗi lớp k in {1..C}, ước lượng xác suất tiên nghiệm pi_hat_k = N_k / N,
      vector kỳ vọng mu_hat_k và ma trận hiệp phương sai Lambda_hat_k bằng MLE
      (hoặc hiệu chỉnh không chệch N_k - 1 khi unbiased_cov=True để đối chiếu QDA).
    - Giai đoạn suy diễn (Chương 4 — Quy tắc Bayes):
      ln P(Y = k | x) = ln pi_hat_k - 0.5*ln|Lambda_hat_k| - 0.5*(x - mu_hat_k)^T Lambda_hat_k^{-1} (x - mu_hat_k) + const.
    """

    def __init__(self, reg_eps: float = 1e-8, unbiased_cov: bool = False) -> None:
        self.reg_eps = float(reg_eps)
        self.unbiased_cov = bool(unbiased_cov)
        self.classes_: np.ndarray | None = None
        self.log_priors_: np.ndarray | None = None
        self.means_: list[np.ndarray] | None = None
        self.covs_: list[np.ndarray] | None = None
        self.cov_invs_: list[np.ndarray] | None = None
        self.log_dets_: list[float] | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "GaussianGenerativeClassifier":
        X_mat = np.asarray(X, dtype=float)
        y_vec = np.asarray(y)
        if X_mat.ndim != 2 or y_vec.ndim != 1 or X_mat.shape[0] != y_vec.size:
            raise ValueError("Kích thước X và y không hợp lệ.")

        n_samples, d = X_mat.shape
        self.classes_, y_idx = np.unique(y_vec, return_inverse=True)

        self.log_priors_ = np.empty(self.classes_.size, dtype=float)
        self.means_ = []
        self.covs_ = []
        self.cov_invs_ = []
        self.log_dets_ = []

        eye_reg = self.reg_eps * np.eye(d, dtype=float)
        for k in range(self.classes_.size):
            X_k = X_mat[y_idx == k]
            n_k = X_k.shape[0]
            if n_k <= d:
                raise ValueError(f"Lớp {self.classes_[k]} có quá ít mẫu ({n_k} <= {d}) để ước lượng hiệp phương sai.")

            self.log_priors_[k] = math.log(float(n_k) / float(n_samples))
            mle_k = mle_multivariate_normal(X_k, verify_numeric=False)
            mu_k = np.asarray(mle_k["mu_mle"], dtype=float)
            cov_k = np.asarray(mle_k["cov_mle"], dtype=float)
            if self.unbiased_cov:
                cov_k = cov_k * (float(n_k) / float(n_k - 1))
            cov_k = cov_k + eye_reg

            L_k = cholesky_spd(cov_k)
            log_det_k = 2.0 * float(np.sum(np.log(np.diag(L_k))))
            cov_inv_k = gauss_jordan_inverse(cov_k)

            self.means_.append(mu_k)
            self.covs_.append(cov_k)
            self.cov_invs_.append(cov_inv_k)
            self.log_dets_.append(log_det_k)

        return self

    def predict_log_joint(self, X: ArrayLike) -> np.ndarray:
        if (
            self.classes_ is None
            or self.log_priors_ is None
            or self.means_ is None
            or self.cov_invs_ is None
            or self.log_dets_ is None
        ):
            raise RuntimeError("Hãy gọi fit(X, y) trước khi dự đoán.")

        X_mat = np.asarray(X, dtype=float)
        if X_mat.ndim != 2:
            raise ValueError("X phải là ma trận 2 chiều.")

        n_samples, d = X_mat.shape
        n_classes = self.classes_.size
        scores = np.empty((n_samples, n_classes), dtype=float)
        const_term = -0.5 * d * math.log(2.0 * math.pi)

        for k in range(n_classes):
            diff = X_mat - self.means_[k][None, :]
            mahal_sq = np.sum((diff @ self.cov_invs_[k]) * diff, axis=1)
            scores[:, k] = self.log_priors_[k] + const_term - 0.5 * self.log_dets_[k] - 0.5 * mahal_sq

        return scores

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Tính xác suất hậu nghiệm Bayes P(Y = k | x) qua chuẩn hóa log-sum-exp."""
        scores = self.predict_log_joint(X)
        max_s = np.max(scores, axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        return exp_s / np.sum(exp_s, axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> np.ndarray:
        assert self.classes_ is not None
        scores = self.predict_log_joint(X)
        return self.classes_[np.argmax(scores, axis=1)]


# =====================================================================
# Bài tự đặt 6B (Phần 2): Hồi quy tuyến tính theo MLE & MAP (Liên hệ Ridge)
# =====================================================================
def linear_regression_mle_map_ridge(
    X: ArrayLike,
    y: ArrayLike,
    noise_sigma2: float = 1.0,
    prior_tau2: float = 0.5,
    fit_intercept: bool = True,
) -> dict[str, np.ndarray | float]:
    """Ước lượng hồi quy tuyến tính theo MLE và MAP với tiên nghiệm chuẩn beta ~ N(0, tau^2 I).

    Chứng minh giải tích:
        ln p(beta | X, y) = -1/(2*sigma^2) ||y - X*beta||_2^2 - 1/(2*tau^2) ||beta||_2^2 + const
        <=> cực tiểu hóa ||y - X*beta||_2^2 + lambda * ||beta||_2^2 với lambda = sigma^2 / tau^2.
        Nếu không phạt hệ số chặn beta_0 (chuẩn Ridge thống kê), ma trận phạt P có P_{00} = 0.
    """
    if noise_sigma2 <= 0.0 or prior_tau2 <= 0.0:
        raise ValueError("noise_sigma2 và prior_tau2 phải > 0.")

    X_mat = np.asarray(X, dtype=float)
    y_vec = np.asarray(y, dtype=float)
    if X_mat.ndim == 1:
        X_mat = X_mat[:, None]

    n = X_mat.shape[0]
    X_des = np.column_stack([np.ones(n, dtype=float), X_mat]) if fit_intercept else X_mat
    p = X_des.shape[1]

    lam_ridge = float(noise_sigma2) / float(prior_tau2)
    penalty = np.eye(p, dtype=float)
    if fit_intercept:
        penalty[0, 0] = 0.0  # Không điều chuẩn hệ số chặn a

    xtx = X_des.T @ X_des
    xty = X_des.T @ y_vec

    beta_mle = gauss_jordan_inverse(xtx) @ xty
    beta_map = gauss_jordan_inverse(xtx + lam_ridge * penalty) @ xty

    return {
        "lambda_ridge": lam_ridge,
        "beta_mle": beta_mle,
        "beta_map": beta_map,
    }
