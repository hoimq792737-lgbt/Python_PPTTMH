"""Mini-pipeline tích hợp các thuật toán tự cài từ Chương 1, 2, 3, 5 và 6.

Các module được nạp bằng importlib từ đường dẫn dự án thay vì import theo tên
package chung. Cách này tránh xung đột giữa hai package cùng tên ``mlmath`` ở
Chương 1 và Chương 5, đồng thời xử lý an toàn đường dẫn ``chap2-vector spaces``.

API chính
---------
pipe = EndToEndMLPipeline(n_components=2, l2=0.01)
pipe.fit(X_train, y_train, task="classification")
pred = pipe.predict(X_test)
report = pipe.evaluate(X_test, y_test)

Với task="regression", predict(..., method="ols" | "gd") cho phép đối chiếu
nghiệm đóng OLS và nghiệm Gradient Descent.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import numpy as np

Task = Literal["regression", "classification"]


def _load_module(module_name: str, file_path: Path) -> ModuleType:
    """Nạp một file Python bằng tên module riêng, không phụ thuộc sys.path."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy module cần tích hợp: {file_path}")
    existing = sys.modules.get(module_name)
    if existing is not None and Path(getattr(existing, "__file__", "")).resolve() == file_path.resolve():
        return existing
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Không tạo được import spec cho {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _load_package(package_name: str, package_dir: Path) -> ModuleType:
    """Nạp package ``src`` Chương 6 dưới namespace riêng để relative import chạy."""
    init_file = package_dir / "__init__.py"
    if not init_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy __init__.py của Chương 6: {init_file}")
    existing = sys.modules.get(package_name)
    if existing is not None and Path(getattr(existing, "__file__", "")).resolve() == init_file.resolve():
        return existing
    spec = importlib.util.spec_from_file_location(
        package_name,
        init_file,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Không tạo được package spec cho {package_dir}")
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    try:
        spec.loader.exec_module(package)
    except Exception:
        sys.modules.pop(package_name, None)
        raise
    return package


class EndToEndMLPipeline:
    """Pipeline học máy tích hợp 5 nhóm thuật toán của đồ án.

    Parameters
    ----------
    n_components:
        Số thành phần PCA. Đồ án yêu cầu k=2 nên mặc định là 2.
    l2:
        Hệ số chính quy hóa L2 cho Logistic Regression. Trong cách diễn giải
        Bayes, đây là MAP với tiên nghiệm Gaussian độc lập trên các hệ số,
        không phạt hệ số chặn.
    random_state:
        Được giữ làm metadata để tái lập cấu hình; việc chia tập được thực
        hiện ở demo_integration.py.
    """

    def __init__(self, n_components: int = 2, l2: float = 0.01, random_state: int = 42):
        if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
            raise ValueError("n_components phải là số nguyên dương.")
        if not np.isfinite(l2) or l2 < 0:
            raise ValueError("l2 phải là số hữu hạn không âm.")
        self.n_components = n_components
        self.l2 = float(l2)
        self.random_state = int(random_state)
        self.root = Path(__file__).resolve().parents[1]
        self._modules: dict[str, ModuleType] | None = None
        self.is_fitted_ = False

    # ------------------------------------------------------------------
    # Nạp đúng các module thực tế trong repo
    # ------------------------------------------------------------------
    def _load_sources(self) -> dict[str, ModuleType]:
        if self._modules is not None:
            return self._modules

        root = self.root
        ch1 = _load_module(
            "_pptmh_ch1_linear_algebra",
            root / "chapters" / "ch1_linear_algebra" / "src" / "mlmath" / "ch1.py",
        )
        # Tên thư mục có dấu cách và dấu gạch ngang: nạp trực tiếp bằng file path.
        ch2 = _load_module(
            "_pptmh_ch2_vector_spaces_Cthucp",
            root / "chapters" / "ch2_vector_spaces" / "src" / "Cthucp.py",
        )
        _load_module(
            "_pptmh_ch2_vector_spaces_Cthuc",
            root / "chapters" / "ch2_vector_spaces" / "src" / "Cthuc.py",
        )
        ch3 = _load_module(
            "_pptmh_ch3_matrix_calculus",
            root / "chapters" / "ch3_matrix_calculus" / "src" / "cthuc.py",
        )
        ch5_gd = _load_module(
            "_pptmh_ch5_optimization_code1",
            root / "chapters" / "ch5_optimization" / "src" / "mlmath" / "code1.py",
        )
        ch5_models = _load_module(
            "_pptmh_ch5_optimization_code2",
            root / "chapters" / "ch5_optimization" / "src" / "mlmath" / "code2.py",
        )

        ch6_dir = root / "chapters" / "ch6_estimation" / "src"
        _load_package("_pptmh_ch6", ch6_dir)
        ch6_stats = importlib.import_module("_pptmh_ch6.sample_stats")
        ch6_ols = importlib.import_module("_pptmh_ch6.ols")
        ch6_mle = importlib.import_module("_pptmh_ch6.mle")
        ch6_map = importlib.import_module("_pptmh_ch6.map_estimation")
        ch6_ci = importlib.import_module("_pptmh_ch6.confidence_intervals")

        self._modules = {
            "ch1": ch1,
            "ch2": ch2,
            "ch3": ch3,
            "ch5_gd": ch5_gd,
            "ch5_models": ch5_models,
            "ch6_stats": ch6_stats,
            "ch6_ols": ch6_ols,
            "ch6_mle": ch6_mle,
            "ch6_map": ch6_map,
            "ch6_ci": ch6_ci,
        }
        return self._modules

    @staticmethod
    def _validate_X(X: Any, *, min_rows: int = 3) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < min_rows or arr.shape[1] < 2:
            raise ValueError(
                f"X phải có shape (n, d), n >= {min_rows}, d >= 2; nhận được {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("X chứa NaN hoặc Inf.")
        return arr

    # ------------------------------------------------------------------
    # Bước 1 + 2: đặc trưng mẫu, chuẩn hóa và PCA tự cài
    # ------------------------------------------------------------------
    def _fit_preprocessing(self, X: np.ndarray) -> np.ndarray:
        mods = self._load_sources()
        stats_module = mods["ch6_stats"]
        ch1 = mods["ch1"]
        ch2 = mods["ch2"]

        n, d = X.shape
        if self.n_components > d:
            raise ValueError(f"n_components={self.n_components} không thể lớn hơn số đặc trưng d={d}.")

        means = np.empty(d, dtype=float)
        scales = np.empty(d, dtype=float)
        feature_stats: list[dict[str, Any]] = []
        for j in range(d):
            # raw_sample_stats nhận vector 1D; độ lệch chuẩn mẫu dùng ddof=1.
            one = stats_module.raw_sample_stats(X[:, j])
            means[j] = float(one["mean"])
            scale = float(one["std_unbiased"])
            # Hằng số/biến gần như hằng: giữ nguyên cột sau khi trừ trung bình.
            scales[j] = scale if np.isfinite(scale) and scale > 1e-12 else 1.0
            feature_stats.append(one)

        X_scaled = (X - means) / scales

        # Ch6 cung cấp mean vector và covariance mẫu; xác nhận lại covariance
        # bằng phép nhân ma trận thuần của Ch1 trước khi phân rã trị riêng.
        mv_stats = stats_module.multivariate_sample_stats(X_scaled)
        pca_mean = np.asarray(mv_stats["mean_vector"], dtype=float)
        X_centered = X_scaled - pca_mean[None, :]
        cov_ch6 = np.asarray(mv_stats["cov_unbiased"], dtype=float)
        cov_ch1 = np.asarray(ch1.multiply(ch1.transpose(X_centered), X_centered), dtype=float) / (n - 1)
        covariance_check = float(np.max(np.abs(cov_ch1 - cov_ch6)))
        if not np.allclose(cov_ch1, cov_ch6, rtol=1e-9, atol=1e-10):
            raise ArithmeticError(
                "Covariance từ Ch1 và Ch6 không khớp; sai lệch lớn nhất "
                f"{covariance_check:.3e}."
            )

        # Ch2: chéo hóa trực giao Jacobi, trị riêng trả về theo thứ tự giảm dần.
        eigenvalues, eigenvectors = ch2.orthogonal_diagonalization_jacobi(
            cov_ch1, tol=1e-10, max_iter=10_000
        )
        components = np.asarray(eigenvectors[:, : self.n_components], dtype=float)
        projected = np.asarray(ch1.multiply(X_centered, components), dtype=float)
        total_var = float(np.sum(eigenvalues))
        explained = (
            np.asarray(eigenvalues[: self.n_components], dtype=float) / total_var
            if total_var > 0
            else np.zeros(self.n_components, dtype=float)
        )

        self.n_features_in_ = d
        self.feature_mean_ = means
        self.feature_scale_ = scales
        self.feature_stats_ = feature_stats
        self.pca_mean_ = pca_mean
        self.covariance_ = cov_ch1
        self.covariance_ch6_ = cov_ch6
        self.covariance_check_max_abs_ = covariance_check
        self.eigenvalues_ = np.asarray(eigenvalues, dtype=float)
        self.components_ = components
        self.explained_variance_ratio_ = explained
        self.X_train_projected_ = projected
        self.shapes_ = {
            "X_train": tuple(X.shape),
            "X_standardized": tuple(X_scaled.shape),
            "covariance": tuple(cov_ch1.shape),
            "components": tuple(components.shape),
            "X_projected": tuple(projected.shape),
        }
        return projected

    def transform(self, X: Any) -> np.ndarray:
        """Chuẩn hóa và chiếu dữ liệu mới bằng scaler/PCA đã fit trên train."""
        if not self.is_fitted_ and not hasattr(self, "feature_mean_"):
            raise RuntimeError("Pipeline chưa fit. Hãy gọi fit(X_train, y_train, task=...).")
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X cần có shape (n, {self.n_features_in_}), nhận được {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("X chứa NaN hoặc Inf.")
        centered = (arr - self.feature_mean_) / self.feature_scale_ - self.pca_mean_[None, :]
        return np.asarray(self._load_sources()["ch1"].multiply(centered, self.components_), dtype=float)

    # ------------------------------------------------------------------
    # Bước 3: nhánh hồi quy và phân loại
    # ------------------------------------------------------------------
    def _fit_regression(self, Z: np.ndarray, y: np.ndarray) -> None:
        mods = self._load_sources()
        ch1, ch3 = mods["ch1"], mods["ch3"]
        ch5 = mods["ch5_gd"]
        ch6_ols = mods["ch6_ols"]

        y_vec = np.asarray(y, dtype=float).reshape(-1)
        if y_vec.shape[0] != Z.shape[0] or not np.all(np.isfinite(y_vec)):
            raise ValueError("y hồi quy phải hữu hạn và có cùng số hàng với X.")
        n = Z.shape[0]
        design = np.column_stack([np.ones(n, dtype=float), Z])
        y_col = y_vec.reshape(-1, 1)

        # OLS với phép nhân và nghịch đảo Gauss–Jordan tự cài tại Ch1.
        design_T = ch1.transpose(design)
        xtx = ch1.multiply(design_T, design)
        xtx_inverse = ch1.inverse_gj(xtx)
        xty = ch1.multiply(design_T, y_col)
        beta_ch1 = np.asarray(ch1.multiply(xtx_inverse, xty), dtype=float).reshape(-1)

        # Đối chiếu thêm OLS Ch6 (ols.py cũng gọi Gauss–Jordan trong foundations).
        ols_ch6 = ch6_ols.ols_normal_equation(Z, y_vec, fit_intercept=True)
        beta_ch6 = np.asarray(ols_ch6["coefficients"], dtype=float).reshape(-1)

        # Ch3: gradient giải tích của ||A w - b||^2; xác nhận bằng sai phân trung tâm.
        gradient_catalog = ch3.get_common_gradients(design, b_val=y_vec)
        grad_squared_error = gradient_catalog["||Ax - b||_2^2"]

        def loss_fn(weights: np.ndarray) -> float:
            residual = design @ weights - y_vec
            return 0.5 * float(residual @ residual) / n

        def analytic_gradient(weights: np.ndarray) -> np.ndarray:
            return np.asarray(grad_squared_error(weights), dtype=float) / (2.0 * n)

        initial = np.zeros(design.shape[1], dtype=float)
        numerical_grad = np.asarray(ch3.numerical_gradient_nd(loss_fn, initial), dtype=float)
        analytic_grad = analytic_gradient(initial)
        grad_check = float(np.max(np.abs(numerical_grad - analytic_grad)))

        # Ch5: Gradient Descent với backtracking Armijo trên cùng hàm mất mát.
        gd_result = ch5.gradient_descent(
            loss_fn,
            analytic_gradient,
            initial,
            learning_rate=0.5,
            max_iter=5_000,
            tol=1e-7,
            backtracking=True,
        )
        beta_gd = np.asarray(gd_result["x"], dtype=float)

        self.regression_ = {
            "coefficients_ch1": beta_ch1,
            "coefficients_ch6": beta_ch6,
            "coefficients_gd": beta_gd,
            "ols_ch6": ols_ch6,
            "gd_result": gd_result,
            "grad_check_max_abs": grad_check,
            "ols_ch1_vs_ch6_max_abs": float(np.max(np.abs(beta_ch1 - beta_ch6))),
            "ols_ch1_vs_gd_max_abs": float(np.max(np.abs(beta_ch1 - beta_gd))),
            "train_mse_ols": float(np.mean((design @ beta_ch1 - y_vec) ** 2)),
            "train_mse_gd": float(np.mean((design @ beta_gd - y_vec) ** 2)),
        }

    def _fit_classification(self, Z: np.ndarray, y: np.ndarray) -> None:
        mods = self._load_sources()
        ch5 = mods["ch5_models"]
        ch6_map = mods["ch6_map"]

        y_vec = np.asarray(y).reshape(-1)
        if y_vec.shape[0] != Z.shape[0]:
            raise ValueError("y phân loại phải có cùng số phần tử với số hàng X.")
        unique = np.unique(y_vec)
        if not np.array_equal(unique, np.array([0, 1])):
            raise ValueError("Logistic Regression yêu cầu nhãn nhị phân mã hóa đúng 0 và 1, có đủ hai lớp.")

        # Ch5: Logistic Regression + L2 tự cài bằng Gradient Descent.
        # L2 là negative log-prior của tiên nghiệm Gaussian trên hệ số (trừ intercept).
        logistic_result = ch5.logistic_regression_gd(
            Z,
            y_vec.astype(float),
            learning_rate=0.25,
            lam=self.l2,
            max_iter=30_000,
            tol=1e-7,
        )

        # Ch6: MAP Beta-Bernoulli cho tỷ lệ lớp dương (prior prevalence).
        # Đây là ước lượng tỷ lệ nền, không phải MAP của vector hệ số logistic.
        positives = int(np.sum(y_vec == 1))
        prevalence_map = ch6_map.map_beta_bernoulli(
            positives, int(y_vec.size), alpha=2.0, beta=2.0
        )
        self.classification_ = {
            "logistic_result": logistic_result,
            "weights": np.asarray(logistic_result["weights"], dtype=float),
            "prevalence_map": prevalence_map,
            "n_positive_train": positives,
            "n_train": int(y_vec.size),
            "l2": self.l2,
        }

    def fit(self, X: Any, y: Any, task: Task = "classification") -> "EndToEndMLPipeline":
        """Fit preprocessing/PCA và mô hình hồi quy hoặc Logistic Regression."""
        self.is_fitted_ = False
        X_arr = self._validate_X(X)
        y_arr = np.asarray(y).reshape(-1)
        if y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("X và y phải có cùng số quan sát.")
        if task not in ("regression", "classification"):
            raise ValueError("task phải là 'regression' hoặc 'classification'.")

        # Fit scaler và PCA chỉ trên tập train, tránh data leakage.
        Z = self._fit_preprocessing(X_arr)
        self.task_ = task
        if task == "regression":
            self._fit_regression(Z, y_arr)
        else:
            self._fit_classification(Z, y_arr)
        self.is_fitted_ = True
        return self

    def predict(self, X: Any, method: str = "ols") -> np.ndarray:
        """Dự đoán; regression hỗ trợ method='ols' hoặc 'gd', classification trả nhãn 0/1."""
        if not self.is_fitted_:
            raise RuntimeError("Pipeline chưa fit.")
        Z = self.transform(X)
        if self.task_ == "regression":
            if method not in ("ols", "gd"):
                raise ValueError("method hồi quy phải là 'ols' hoặc 'gd'.")
            key = "coefficients_ch1" if method == "ols" else "coefficients_gd"
            beta = self.regression_[key]
            design = np.column_stack([np.ones(Z.shape[0], dtype=float), Z])
            return design @ beta

        weights = self.classification_["weights"]
        design = np.column_stack([np.ones(Z.shape[0], dtype=float), Z])
        probability = 1.0 / (1.0 + np.exp(-np.clip(design @ weights, -30.0, 30.0)))
        return (probability >= 0.5).astype(int)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Xác suất lớp dương của Logistic Regression; chỉ dùng cho classification."""
        if not self.is_fitted_ or self.task_ != "classification":
            raise RuntimeError("predict_proba chỉ khả dụng sau fit(task='classification').")
        Z = self.transform(X)
        design = np.column_stack([np.ones(Z.shape[0], dtype=float), Z])
        weights = self.classification_["weights"]
        return 1.0 / (1.0 + np.exp(-np.clip(design @ weights, -30.0, 30.0)))

    # ------------------------------------------------------------------
    # Bước 4: MLE và khoảng tin cậy
    # ------------------------------------------------------------------
    def evaluate(self, X: Any, y: Any, method: str = "ols") -> dict[str, Any]:
        """Đánh giá test set, ước lượng sai số và khoảng tin cậy 95% bằng Ch6."""
        if not self.is_fitted_:
            raise RuntimeError("Pipeline chưa fit.")
        y_true = np.asarray(y).reshape(-1)

        if self.task_ == "regression":
            y_pred = self.predict(X, method=method)
            if y_true.size != y_pred.size or y_true.size < 2:
                raise ValueError("y test hồi quy phải cùng kích thước dự đoán và có ít nhất 2 mẫu.")
            residuals = np.asarray(y_true, dtype=float) - y_pred
            abs_errors = np.abs(residuals)
            mods = self._load_sources()
            mle = mods["ch6_mle"].mle_normal_1d(residuals, verify_numeric=False)
            ci = mods["ch6_ci"]
            return {
                "task": "regression",
                "mse": float(np.mean(residuals**2)),
                "rmse": float(np.sqrt(np.mean(residuals**2))),
                "mae": float(np.mean(abs_errors)),
                "mean_error": float(np.mean(residuals)),
                "residuals": residuals,
                "residual_mle_normal": mle,
                "mean_absolute_error_ci95": ci.ci_mean_unknown_var(abs_errors, confidence=0.95),
                "mean_residual_ci95": ci.ci_mean_unknown_var(residuals, confidence=0.95),
                "residual_variance_ci95": ci.ci_variance_chi2(residuals, confidence=0.95),
            }

        y_pred = self.predict(X)
        if y_true.size != y_pred.size or y_true.size == 0:
            raise ValueError("y test phân loại phải cùng kích thước dự đoán và không rỗng.")
        y_binary = y_true.astype(int)
        correct = int(np.sum(y_pred == y_binary))
        n = int(y_binary.size)
        ci_accuracy = self._load_sources()["ch6_ci"].ci_proportion(
            correct, n, confidence=0.95, method="wilson"
        )
        return {
            "task": "classification",
            "accuracy": correct / n,
            "correct": correct,
            "n": n,
            "accuracy_ci95_wilson": ci_accuracy,
            "error_rate": 1.0 - correct / n,
        }

    def matrix_shape_report(self) -> dict[str, tuple[int, ...]]:
        """Trả về sơ đồ shape các ma trận chính sau khi fit."""
        if not hasattr(self, "shapes_"):
            raise RuntimeError("Pipeline chưa có dữ liệu tiền xử lý.")
        report = dict(self.shapes_)
        if self.task_ == "regression":
            report["design_matrix"] = (self.X_train_projected_.shape[0], self.n_components + 1)
            report["beta_OLS"] = tuple(self.regression_["coefficients_ch1"].shape)
        else:
            report["design_matrix"] = (self.X_train_projected_.shape[0], self.n_components + 1)
            report["beta_logistic"] = tuple(self.classification_["weights"].shape)
        return report
