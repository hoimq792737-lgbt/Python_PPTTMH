"""Bài 4.8: Hai bài toán tự đặt Chương 4 (1 bài cơ bản Bayes + 1 bài ứng dụng ML Naive Bayes).

1. Bài tự đặt 4A (Cơ bản): Chẩn đoán y khoa nhiều bước cho bệnh hiếm bằng công thức Bayes
   và đối chiếu trực tiếp với mô phỏng Monte Carlo (minh họa trực tiếp nghịch lý dương tính giả
   P(Benh | +) != P(+ | Benh)).
2. Bài tự đặt 4B (Ứng dụng ML): Bộ phân loại Categorical Naive Bayes tự cài từ đầu với làm trơn
   Laplace (alpha > 0) trong không gian log-probability, đối chiếu với sklearn CategoricalNB.
"""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np
from numpy.typing import ArrayLike

from .bayes import bayes_posterior


# =====================================================================
# Bài tự đặt 4A: Chẩn đoán y khoa Bayes nhiều bước & Monte Carlo
# =====================================================================
def sequential_medical_bayes(
    prevalence: float = 0.01,
    sensitivity: float = 0.99,
    specificity: float = 0.95,
    n_positive_tests: int = 2,
    n_monte_carlo: int = 200_000,
    seed: int = 42,
) -> dict[str, object]:
    """Tính xác suất mắc bệnh thực sự sau k lần xét nghiệm dương tính độc lập có điều kiện.

    Giả thiết mặc định:
        P(D) = 0.01, P(+ | D) = 0.99, P(- | ~D) = 0.95 => P(+ | ~D) = 0.05.
        - Sau lần 1 (+): P(D | +_1) = 0.0099 / 0.0594 = 1/6 ~ 16.67%
        - Sau lần 2 (+, +): P(D | +_1, +_2) = 99 / 124 ~ 79.84%
    """
    if not (0.0 < prevalence < 1.0):
        raise ValueError("prevalence phải thuộc khoảng (0, 1).")
    if not (0.0 < sensitivity <= 1.0) or not (0.0 < specificity <= 1.0):
        raise ValueError("sensitivity và specificity phải thuộc (0, 1].")
    if n_positive_tests < 1:
        raise ValueError("n_positive_tests phải >= 1.")

    false_pos_rate = 1.0 - specificity
    likelihood_pos = np.array([sensitivity, false_pos_rate], dtype=float)  # [D, ~D]

    # Cập nhật Bayes tuần tự
    prior = np.array([prevalence, 1.0 - prevalence], dtype=float)
    analytic_posteriors: list[float] = []
    for _ in range(n_positive_tests):
        posterior = bayes_posterior(prior, likelihood_pos)
        analytic_posteriors.append(float(posterior[0]))
        prior = posterior

    # Đối chiếu bằng mô phỏng Monte Carlo trên N cá thể
    rng = np.random.default_rng(seed)
    has_disease = rng.random(n_monte_carlo) < prevalence  # True nếu mắc bệnh D

    # Ma trận kết quả xét nghiệm (n_monte_carlo, n_positive_tests)
    u_tests = rng.random((n_monte_carlo, n_positive_tests))
    pos_probs = np.where(has_disease[:, None], sensitivity, false_pos_rate)
    test_positive = u_tests < pos_probs

    mc_posteriors: list[float] = []
    positive_counts: list[int] = []
    all_pos_so_far = np.ones(n_monte_carlo, dtype=bool)
    for step in range(n_positive_tests):
        all_pos_so_far &= test_positive[:, step]
        cnt = int(np.sum(all_pos_so_far))
        positive_counts.append(cnt)
        if cnt == 0:
            mc_posteriors.append(float("nan"))
        else:
            mc_posteriors.append(float(np.mean(has_disease[all_pos_so_far])))

    return {
        "analytic_disease_prob_by_step": np.asarray(analytic_posteriors, dtype=float),
        "mc_disease_prob_by_step": np.asarray(mc_posteriors, dtype=float),
        "abs_errors": np.abs(np.asarray(analytic_posteriors) - np.asarray(mc_posteriors)),
        "positive_cohort_sizes": positive_counts,
    }


# =====================================================================
# Bài tự đặt 4B: Bộ phân loại Categorical Naive Bayes có làm trơn Laplace
# =====================================================================
class CategoricalNaiveBayes:
    """Bộ phân loại Naive Bayes cho đặc trưng rời rạc (categorical) tự cài đặt bằng NumPy.

    Công thức ước lượng có làm trơn Laplace (alpha > 0):
        P_hat(Y = c) = N_c / N
        P_hat(X_j = v | Y = c) = (N_{c, j, v} + alpha) / (N_c + alpha * K_j)
    Dự đoán được thực hiện hoàn toàn trong không gian log để chống tràn dưới số học (underflow),
    và dùng thủ thuật log-sum-exp khi khôi phục xác suất hậu nghiệm P(Y = c | x).
    """

    def __init__(self, alpha: float = 1.0, min_categories: Sequence[int] | None = None) -> None:
        if alpha < 0.0:
            raise ValueError(f"Tham số làm trơn alpha phải >= 0, nhận được {alpha}.")
        self.alpha = float(alpha)
        self.min_categories = min_categories
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: list[np.ndarray] | None = None
        self.n_categories_: np.ndarray | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "CategoricalNaiveBayes":
        """Huấn luyện mô hình từ ma trận đặc trưng nguyên không âm X (n, d) và nhãn y (n,)."""
        X_arr = np.asarray(X, dtype=int)
        y_arr = np.asarray(y)

        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X phải là ma trận 2 chiều khác rỗng.")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("y phải là mảng 1 chiều cùng số mẫu với X.")
        if np.any(X_arr < 0):
            raise ValueError("Các giá trị đặc trưng categorical phải là số nguyên >= 0.")

        n_samples, n_features = X_arr.shape
        self.classes_, y_indices = np.unique(y_arr, return_inverse=True)
        n_classes = self.classes_.size

        class_counts = np.bincount(y_indices, minlength=n_classes).astype(float)
        self.class_log_prior_ = np.log(class_counts) - np.log(float(n_samples))

        # Xác định số lượng phạm trù K_j cho từng đặc trưng j
        inferred_cats = np.max(X_arr, axis=0) + 1
        if self.min_categories is not None:
            min_cats_arr = np.asarray(self.min_categories, dtype=int)
            if min_cats_arr.shape != (n_features,):
                raise ValueError("min_categories phải có độ dài bằng số đặc trưng d.")
            self.n_categories_ = np.maximum(inferred_cats, min_cats_arr)
        else:
            self.n_categories_ = inferred_cats

        self.feature_log_prob_ = []
        for j in range(n_features):
            k_j = int(self.n_categories_[j])
            counts_cj = np.zeros((n_classes, k_j), dtype=float)
            for c_idx in range(n_classes):
                vals_c = X_arr[y_indices == c_idx, j]
                counts_cj[c_idx] = np.bincount(vals_c, minlength=k_j)

            smoothed_num = counts_cj + self.alpha
            smoothed_den = class_counts[:, None] + self.alpha * float(k_j)
            self.feature_log_prob_.append(np.log(smoothed_num) - np.log(smoothed_den))

        return self

    def predict_log_joint(self, X: ArrayLike) -> np.ndarray:
        """Tính ma trận log xác suất đồng thời ln P(Y=c) + sum_j ln P(X_j=x_j | Y=c)."""
        if self.classes_ is None or self.feature_log_prob_ is None or self.class_log_prior_ is None or self.n_categories_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện; hãy gọi fit(X, y) trước.")

        X_arr = np.asarray(X, dtype=int)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_log_prob_):
            raise ValueError("Kích thước đặc trưng của X không khớp với dữ liệu huấn luyện.")
        if np.any(X_arr < 0):
            raise ValueError("X không được chứa chỉ số âm.")

        n_samples = X_arr.shape[0]
        n_classes = self.classes_.size
        jll = np.tile(self.class_log_prior_, (n_samples, 1))

        for j, log_prob_j in enumerate(self.feature_log_prob_):
            col = X_arr[:, j]
            if np.any(col >= int(self.n_categories_[j])):
                raise ValueError(
                    f"Đặc trưng cột {j} xuất hiện giá trị vượt quá số phạm trù K_{j}={self.n_categories_[j]}."
                )
            # log_prob_j có shape (n_classes, K_j) -> lấy cột tương ứng và chuyển vị về (n_samples, n_classes)
            jll += log_prob_j[:, col].T

        return jll

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Tính xác suất hậu nghiệm P(Y = c | x) bằng thủ thuật ổn định số log-sum-exp."""
        jll = self.predict_log_joint(X)
        max_log = np.max(jll, axis=1, keepdims=True)
        shifted_exp = np.exp(jll - max_log)
        log_norm = max_log + np.log(np.sum(shifted_exp, axis=1, keepdims=True))
        return np.exp(jll - log_norm)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Dự đoán nhãn lớp có xác suất hậu nghiệm cực đại (quy tắc MAP/Bayes)."""
        assert self.classes_ is not None
        jll = self.predict_log_joint(X)
        best_indices = np.argmax(jll, axis=1)
        return self.classes_[best_indices]


def get_weather_play_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    """Tập dữ liệu cụ thể 14 mẫu kinh điển (Dự đoán chơi thể thao theo Thời tiết) + mẫu kiểm thử.

    Mã hóa các đặc trưng rời rạc:
    - Outlook: 0=Sunny, 1=Overcast, 2=Rainy (K_0 = 3)
    - Temp:    0=Hot, 1=Mild, 2=Cool        (K_1 = 3)
    - Humidity:0=High, 1=Normal             (K_2 = 2)
    - Windy:   0=False, 1=True              (K_3 = 2)
    - Thêm một phạm trù dự phòng ở Outlook (3=Stormy, chưa xuất hiện trong tập train -> K_0 = 4)
      để kiểm chứng tác dụng chống xác suất 0 của làm trơn Laplace!
    Nhãn y: 0=No, 1=Yes.
    """
    X_train = np.array(
        [
            [0, 0, 0, 0],  # Sunny, Hot, High, False -> No
            [0, 0, 0, 1],  # Sunny, Hot, High, True  -> No
            [1, 0, 0, 0],  # Overcast, Hot, High, False -> Yes
            [2, 1, 0, 0],  # Rainy, Mild, High, False -> Yes
            [2, 2, 1, 0],  # Rainy, Cool, Normal, False -> Yes
            [2, 2, 1, 1],  # Rainy, Cool, Normal, True -> No
            [1, 2, 1, 1],  # Overcast, Cool, Normal, True -> Yes
            [0, 1, 0, 0],  # Sunny, Mild, High, False -> No
            [0, 2, 1, 0],  # Sunny, Cool, Normal, False -> Yes
            [2, 1, 1, 0],  # Rainy, Mild, Normal, False -> Yes
            [0, 1, 1, 1],  # Sunny, Mild, Normal, True -> Yes
            [1, 1, 0, 1],  # Overcast, Mild, High, True -> Yes
            [1, 0, 1, 0],  # Overcast, Hot, Normal, False -> Yes
            [2, 1, 0, 1],  # Rainy, Mild, High, True -> No
        ],
        dtype=int,
    )
    y_train = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0], dtype=int)

    X_test = np.array(
        [
            [0, 2, 0, 1],  # Sunny, Cool, High, True (mẫu bài tập kinh điển -> P(No) > P(Yes))
            [1, 1, 1, 0],  # Overcast, Mild, Normal, False (-> P(Yes) cao)
            [3, 1, 0, 1],  # Stormy (chưa từng gặp khi train!), Mild, High, True -> kiểm tra Laplace
        ],
        dtype=int,
    )
    min_categories = (4, 3, 2, 2)
    return X_train, y_train, X_test, min_categories
