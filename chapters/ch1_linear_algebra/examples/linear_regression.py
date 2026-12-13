"""Bài ứng dụng ML: hồi quy tuyến tính bằng phương trình chuẩn (XᵀX)w = Xᵀy, giải bằng Gauss–Jordan tự cài.

Mô hình: giá nhà ŷ = w₀ + w₁·diện_tích(m²) + w₂·khoảng_cách_trung_tâm(km)   (đơn vị: tỷ đồng)
Dữ liệu: 12 căn nhà, sinh bằng numpy.random.default_rng(2026) rồi làm tròn (cố định, tái lập được).
Chạy: python examples/linear_regression.py
"""
import numpy as np

from _common import fmt, header
from mlmath import (SingularMatrixError, inverse_gj, multiply, solve_gj, transpose)


def make_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2026)
    n = 12
    area = np.round(rng.uniform(30, 120, n), 1)
    dist = np.round(rng.uniform(1, 15, n), 1)
    noise = rng.normal(0, 0.15, n)
    price = np.round(0.5 + 0.05 * area - 0.12 * dist + noise, 2)  # hệ số "thật": (0.5, 0.05, −0.12)
    X = np.column_stack([np.ones(n), area, dist])
    return X, price


def r_squared(y: np.ndarray, y_hat: np.ndarray) -> float:
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot


def fit_normal_equations(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """w = (XᵀX)⁻¹Xᵀy, giải hệ (XᵀX)w = Xᵀy bằng solve_gj (không dùng np.linalg.solve/inv)."""
    Xt = transpose(X)
    XtX = multiply(Xt, X)
    Xty = multiply(Xt, y.reshape(-1, 1)).ravel()
    return solve_gj(XtX, Xty)


def predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return multiply(X, w.reshape(-1, 1)).ravel()


def main_experiment() -> dict:
    header("Hồi quy tuyến tính: phương trình chuẩn + Gauss–Jordan tự cài")
    X, y = make_data()
    print("Dữ liệu (cột: 1, diện tích m², khoảng cách km | giá tỷ đồng):")
    for row, price in zip(X, y):
        print(f"   1  {row[1]:6.1f}  {row[2]:5.1f} | {price:5.2f}")
    w = fit_normal_equations(X, y)
    w_ref = np.linalg.lstsq(X, y, rcond=None)[0]   # chỉ để đối chiếu
    abs_err = np.abs(w - w_ref)
    rel_err = float(np.max(abs_err / np.abs(w_ref)))
    print(f"\nw (Gauss–Jordan)     = {w}")
    print(f"w (np.linalg.lstsq)  = {w_ref}")
    print(f"sai số tuyệt đối max = {abs_err.max():.2e}; sai số tương đối max = {rel_err:.2e}")

    y_hat = predict(X, w)
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    r2 = r_squared(y, y_hat)
    print(f"RMSE (train) = {rmse:.4f} tỷ; R² = {r2:.4f}")
    # Điều kiện cực tiểu: Xᵀ(y − Xw) = 0 (gradient của ‖Xw − y‖² bằng 0)
    grad = multiply(transpose(X), (y - y_hat).reshape(-1, 1)).ravel()
    print(f"Điều kiện chuẩn Xᵀ(y − Xw) ≈ 0: max|.| = {np.max(np.abs(grad)):.2e}")

    X_new = np.array([[1.0, 75.0, 5.0], [1.0, 50.0, 12.0]])
    y_new = predict(X_new, w)
    y_new_ref = X_new @ w_ref
    for r, p, q in zip(X_new, y_new, y_new_ref):
        print(f"Dự đoán nhà {r[1]:.0f} m², cách {r[2]:.0f} km: {p:.4f} tỷ (lstsq: {q:.4f}; chênh {abs(p - q):.1e})")

    cond_X = float(np.linalg.cond(X))
    cond_XtX = float(np.linalg.cond(np.asarray(multiply(transpose(X), X))))
    print(f"\ncond(X) = {cond_X:.3g}; cond(XᵀX) = {cond_XtX:.3g} (≈ cond(X)² = {cond_X ** 2:.3g})")
    w_inv = multiply(inverse_gj(multiply(transpose(X), X)), multiply(transpose(X), y.reshape(-1, 1))).ravel()
    print(f"Cách 2: w = (XᵀX)⁻¹Xᵀy với inverse_gj: chênh so với solve_gj = {np.max(np.abs(w_inv - w)):.2e}")
    return {"X": X, "y": y, "w": w, "w_ref": w_ref, "abs_err": abs_err, "rel_err": rel_err,
            "rmse": rmse, "r2": r2, "grad": grad, "cond_X": cond_X, "cond_XtX": cond_XtX,
            "y_new": y_new, "y_new_ref": y_new_ref, "w_inv": w_inv}


def conditioning_experiment() -> list[dict]:
    """Hồi quy đa thức bậc d trên x ∈ [0, 10] không chuẩn hóa: sai số tăng theo cond(XᵀX) = cond(X)²."""
    header("Thí nghiệm sai số theo số điều kiện (hồi quy đa thức, x chưa chuẩn hóa)")
    x = np.linspace(0, 10, 25)
    y = np.sin(x) + 0.1 * x
    rows = []
    print(" bậc d | cond(X)   | cond(XᵀX)  | sai số tương đối của w so với lstsq")
    for d in range(1, 9):
        X = np.vander(x, d + 1, increasing=True)
        cX = float(np.linalg.cond(X))
        cXtX = float(np.linalg.cond(np.asarray(multiply(transpose(X), X))))
        try:
            w = fit_normal_equations(X, y)
        except SingularMatrixError:
            # XᵀX gần suy biến theo nghĩa số học: thư viện từ chối thay vì trả nghiệm vô nghĩa.
            rows.append({"degree": d, "cond_X": cX, "cond_XtX": cXtX, "rel_err": None})
            print(f" {d:>5} | {cX:9.3e} | {cXtX:10.3e} | SingularMatrixError (XᵀX gần suy biến; lstsq vẫn giải được)")
            continue
        w_ref = np.linalg.lstsq(X, y, rcond=None)[0]
        rel = float(np.linalg.norm(w - w_ref) / np.linalg.norm(w_ref))
        rows.append({"degree": d, "cond_X": cX, "cond_XtX": cXtX, "rel_err": rel})
        print(f" {d:>5} | {cX:9.3e} | {cXtX:10.3e} | {rel:.3e}")
    return rows


def main() -> None:
    main_experiment()
    conditioning_experiment()


if __name__ == "__main__":
    main()
