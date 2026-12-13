"""Demo End-to-End ML Pipeline và đối chiếu Oracle NumPy / scikit-learn.

Chạy từ thư mục gốc repo:
    python integration/demo_integration.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Hỗ trợ cả chạy `python integration/demo_integration.py` từ project root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from integration.end_to_end_pipeline import EndToEndMLPipeline  # noqa: E402


def make_demo_data(n_samples: int = 720, random_state: int = 42):
    """Sinh dữ liệu nhị phân nhiều đặc trưng và một target hồi quy có nhiễu."""
    X, y_class = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=5,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        class_sep=1.15,
        flip_y=0.06,
        random_state=random_state,
    )
    rng = np.random.default_rng(random_state + 100)
    coefficients = np.array([1.4, -1.1, 0.8, 0.0, 0.55, 0.0, -0.35, 0.0])
    y_regression = X @ coefficients + 0.65 * rng.normal(size=n_samples)
    return X.astype(float), y_class.astype(int), y_regression.astype(float)


def print_table(title: str, rows: list[dict[str, object]]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    frame = pd.DataFrame(rows)
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(frame.to_string(index=False, float_format=lambda value: f"{value:.6f}"))


def main() -> None:
    print("=" * 78)
    print("PHẦN C1 – END-TO-END ML PIPELINE | CUSTOM IMPLEMENTATION vs ORACLE")
    print("=" * 78)

    X, y_class, y_reg = make_demo_data()
    indices = np.arange(X.shape[0])
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.25,
        random_state=42,
        stratify=y_class,
    )
    X_train, X_test = X[train_idx], X[test_idx]
    y_class_train, y_class_test = y_class[train_idx], y_class[test_idx]
    y_reg_train, y_reg_test = y_reg[train_idx], y_reg[test_idx]

    print(f"\nDữ liệu: X={X.shape}, train={X_train.shape}, test={X_test.shape}, d={X.shape[1]}, k=2")

    # ------------------------------------------------------------------
    # Fit hai nhánh độc lập với cùng tập train, cùng quy trình scaler/PCA.
    # ------------------------------------------------------------------
    reg_pipe = EndToEndMLPipeline(n_components=2, l2=0.01, random_state=42)
    reg_pipe.fit(X_train, y_reg_train, task="regression")
    reg_report = reg_pipe.evaluate(X_test, y_reg_test, method="ols")
    reg_report_gd = reg_pipe.evaluate(X_test, y_reg_test, method="gd")

    clf_pipe = EndToEndMLPipeline(n_components=2, l2=0.01, random_state=42)
    clf_pipe.fit(X_train, y_class_train, task="classification")
    clf_report = clf_pipe.evaluate(X_test, y_class_test)

    # ------------------------------------------------------------------
    # Oracle: StandardScaler + PCA + LinearRegression + LogisticRegression.
    # ------------------------------------------------------------------
    oracle_scaler = StandardScaler()
    X_train_scaled_oracle = oracle_scaler.fit_transform(X_train)
    X_test_scaled_oracle = oracle_scaler.transform(X_test)
    oracle_pca = PCA(n_components=2, svd_solver="full")
    Z_train_oracle = oracle_pca.fit_transform(X_train_scaled_oracle)
    Z_test_oracle = oracle_pca.transform(X_test_scaled_oracle)

    oracle_reg = LinearRegression(fit_intercept=True)
    oracle_reg.fit(Z_train_oracle, y_reg_train)
    oracle_reg_pred = oracle_reg.predict(Z_test_oracle)
    oracle_reg_resid = y_reg_test - oracle_reg_pred
    oracle_reg_rmse = float(np.sqrt(np.mean(oracle_reg_resid**2)))

    n_train = len(y_class_train)
    l2 = 0.01
    oracle_clf = LogisticRegression(
        C=1.0 / (n_train * l2),
        fit_intercept=True,
        solver="lbfgs",
        max_iter=5000,
        tol=1e-10,
        random_state=42,
    )
    oracle_clf.fit(Z_train_oracle, y_class_train)
    oracle_clf_pred = oracle_clf.predict(Z_test_oracle)
    oracle_clf_accuracy = float(np.mean(oracle_clf_pred == y_class_test))

    # Oracle NumPy: covariance/eigen and normal equation, all on own standardized train.
    own_cov = reg_pipe.covariance_
    np_eigenvalues, np_eigenvectors = np.linalg.eigh(own_cov)
    order = np.argsort(np_eigenvalues)[::-1]
    np_eigenvalues = np_eigenvalues[order]
    np_eigenvectors = np_eigenvectors[:, order]
    jacobi_eigen_error = float(np.max(np.abs(reg_pipe.eigenvalues_ - np_eigenvalues)))
    # Eigenvector signs are arbitrary; compare absolute cosine of corresponding columns.
    component_cosines = np.abs(np.sum(reg_pipe.components_ * np_eigenvectors[:, :2], axis=0))
    pca_min_cosine = float(np.min(component_cosines))

    Z_train_own = reg_pipe.X_train_projected_
    design_own = np.column_stack([np.ones(len(Z_train_own)), Z_train_own])
    beta_numpy = np.linalg.solve(design_own.T @ design_own, design_own.T @ y_reg_train)
    beta_numpy_inverse = np.linalg.inv(design_own.T @ design_own) @ design_own.T @ y_reg_train
    beta_numpy_error = float(np.max(np.abs(reg_pipe.regression_["coefficients_ch1"] - beta_numpy)))
    beta_solve_vs_inv = float(np.max(np.abs(beta_numpy - beta_numpy_inverse)))

    # StandardScaler uses ddof=0; group scaler uses sample standard deviation ddof=1.
    sample_to_population_factor = float(np.sqrt(len(X_train) / (len(X_train) - 1)))
    scale_ratio = float(np.median(reg_pipe.feature_scale_ / oracle_scaler.scale_))

    own_reg_gd_pred = reg_pipe.predict(X_test, method="gd")
    own_gd_test_rmse = float(np.sqrt(np.mean((y_reg_test - own_reg_gd_pred) ** 2)))
    own_clf_pred = clf_pipe.predict(X_test)
    own_clf_acc = float(np.mean(own_clf_pred == y_class_test))

    # ------------------------------------------------------------------
    # Bảng Oracle / kiểm chứng
    # ------------------------------------------------------------------
    print_table(
        "1) ORACLE – ĐẠI SỐ TUYẾN TÍNH, PCA VÀ CHUẨN HÓA",
        [
            {"Kiểm tra": "Max |cov(Ch1) - cov(Ch6)|", "Kết quả": reg_pipe.covariance_check_max_abs_, "Đơn vị": "max abs"},
            {"Kiểm tra": "Max |eigenvalue Jacobi - NumPy|", "Kết quả": jacobi_eigen_error, "Đơn vị": "max abs"},
            {"Kiểm tra": "Min cosine PCA component (sign-invariant)", "Kết quả": pca_min_cosine, "Đơn vị": "cosine"},
            {"Kiểm tra": "Median std mẫu / std StandardScaler", "Kết quả": scale_ratio, "Đơn vị": f"lý thuyết {sample_to_population_factor:.6f}"},
            {"Kiểm tra": "Max |beta Ch1 - np.linalg.solve|", "Kết quả": beta_numpy_error, "Đơn vị": "max abs"},
            {"Kiểm tra": "Max |np.linalg.solve - np.linalg.inv|", "Kết quả": beta_solve_vs_inv, "Đơn vị": "max abs"},
        ],
    )

    print_table(
        "2) ORACLE – HỒI QUY",
        [
            {"Mô hình": "Ch1 OLS + PCA tự cài", "Test RMSE": reg_report["rmse"], "Test MAE": reg_report["mae"]},
            {"Mô hình": "Ch5 Gradient Descent + PCA tự cài", "Test RMSE": own_gd_test_rmse, "Test MAE": reg_report_gd["mae"]},
            {"Mô hình": "sklearn LinearRegression + StandardScaler/PCA", "Test RMSE": oracle_reg_rmse, "Test MAE": float(np.mean(np.abs(oracle_reg_resid)))},
        ],
    )

    print_table(
        "3) ORACLE – PHÂN LOẠI NHỊ PHÂN",
        [
            {"Mô hình": "Ch5 Logistic GD + L2 + PCA tự cài", "Test accuracy": own_clf_acc, "Loss cuối": float(clf_pipe.classification_["logistic_result"]["history"][-1])},
            {"Mô hình": "sklearn LogisticRegression + StandardScaler/PCA", "Test accuracy": oracle_clf_accuracy, "Loss cuối": np.nan},
        ],
    )

    print_table(
        "4) KIỂM CHỨNG GRADIENT, OLS VÀ THỐNG KÊ CH6",
        [
            {"Chỉ số": "Max |gradient Ch3 giải tích - số|", "Giá trị": reg_pipe.regression_["grad_check_max_abs"]},
            {"Chỉ số": "Max |beta OLS Ch1 - OLS Ch6|", "Giá trị": reg_pipe.regression_["ols_ch1_vs_ch6_max_abs"]},
            {"Chỉ số": "Max |beta OLS Ch1 - GD Ch5|", "Giá trị": reg_pipe.regression_["ols_ch1_vs_gd_max_abs"]},
            {"Chỉ số": "MLE mean residual (Normal)", "Giá trị": reg_report["residual_mle_normal"]["mu_mle"]},
            {"Chỉ số": "MLE variance residual (Normal)", "Giá trị": reg_report["residual_mle_normal"]["sigma2_mle"]},
        ],
    )

    print("\nKhoảng tin cậy 95% – hồi quy (Ch6):")
    print(f"  MAE mean CI:       [{reg_report['mean_absolute_error_ci95'][0]:.6f}, {reg_report['mean_absolute_error_ci95'][1]:.6f}]")
    print(f"  Mean residual CI:  [{reg_report['mean_residual_ci95'][0]:.6f}, {reg_report['mean_residual_ci95'][1]:.6f}]")
    print(f"  Residual var CI:   [{reg_report['residual_variance_ci95'][0]:.6f}, {reg_report['residual_variance_ci95'][1]:.6f}]")
    print("\nKhoảng tin cậy 95% – phân loại (Wilson, Ch6):")
    print(f"  Accuracy = {clf_report['accuracy']:.4f}, CI = [{clf_report['accuracy_ci95_wilson'][0]:.4f}, {clf_report['accuracy_ci95_wilson'][1]:.4f}]")
    print(f"  MAP class prevalence Beta(2,2) = {clf_pipe.classification_['prevalence_map']['theta_map']:.4f}")

    print("\nShape các ma trận qua pipeline hồi quy:")
    for name, shape in reg_pipe.matrix_shape_report().items():
        print(f"  {name:22s}: {shape}")

    # ------------------------------------------------------------------
    # Biểu đồ: loss hội tụ và PCA 2D
    # ------------------------------------------------------------------
    reg_loss = np.asarray(reg_pipe.regression_["gd_result"]["history"], dtype=float)
    clf_loss = np.asarray(clf_pipe.classification_["logistic_result"]["history"], dtype=float)
    Z_all = clf_pipe.transform(X)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].plot(np.arange(len(reg_loss)), np.maximum(reg_loss, 1e-15), label="OLS – Gradient Descent (Ch5)")
    axes[0].plot(np.arange(len(clf_loss)), np.maximum(clf_loss, 1e-15), label="Logistic Regression L2 (Ch5)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Loss (log scale)")
    axes[0].set_title("Đường hội tụ hàm mất mát")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    train_mask = np.zeros(len(X), dtype=bool)
    train_mask[train_idx] = True
    for label, marker, name in [(0, "o", "Lớp 0"), (1, "^", "Lớp 1")]:
        mask = (y_class == label) & train_mask
        axes[1].scatter(Z_all[mask, 0], Z_all[mask, 1], s=23, alpha=0.65, marker=marker, label=f"Train – {name}")
        mask_test = (y_class == label) & (~train_mask)
        axes[1].scatter(Z_all[mask_test, 0], Z_all[mask_test, 1], s=34, alpha=0.85, marker="x", label=f"Test – {name}")
    axes[1].set_xlabel("Principal Component 1")
    axes[1].set_ylabel("Principal Component 2")
    axes[1].set_title("Không gian chiếu PCA 2D (PCA tự cài)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle("Mini-pipeline tích hợp Ch1 + Ch2 + Ch3 + Ch5 + Ch6", fontsize=13)
    fig.tight_layout()
    output_path = Path(__file__).resolve().parent / "integration_results.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"\nĐã lưu biểu đồ: {output_path}")
    print("Hoàn tất demo End-to-End ML Pipeline.")


if __name__ == "__main__":
    main()
