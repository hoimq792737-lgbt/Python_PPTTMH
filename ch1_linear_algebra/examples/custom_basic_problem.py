"""Bài cơ bản tự đặt: ma trận 4×4 có tham số m và hệ phương trình A(m)·x = b.

        ⎡1 1 0 1⎤
A(m) =  ⎢1 2 1 0⎥      Tính tay: khai triển theo hàng 4 cho det A(m) = 2m − 8.
        ⎢0 1 3 1⎥      (phần bù đại số của m là det[[1,1,0],[1,2,1],[0,1,3]] = 2)
        ⎣1 0 1 m⎦

Câu hỏi: (a) tìm m để A(m) suy biến; (b) với m đó, phân loại và tìm nghiệm của hệ A(m)x = b
(duy nhất / vô nghiệm / vô số nghiệm) cho hai vế phải khác nhau.
Chạy: python examples/custom_basic_problem.py
"""
import numpy as np

from _common import fmt, header
from mlmath import (add, adjugate, classify_linear_system, det_gauss, det_laplace, multiply,
                    rank, solve_gj)


def A_of(m: float) -> np.ndarray:
    return np.array([[1, 1, 0, 1], [1, 2, 1, 0], [0, 1, 3, 1], [1, 0, 1, m]], dtype=float)


def solve_problem() -> dict:
    header("Bài cơ bản tự đặt: ma trận 4×4 có tham số m")
    # (a) det(A(m)) = α·m + β (bậc 1 theo m vì m chỉ xuất hiện 1 lần) → nội suy từ hai giá trị
    d0, d1 = det_laplace(A_of(0)), det_laplace(A_of(1))
    alpha, beta = d1 - d0, d0
    m0 = -beta / alpha
    print(f"det A(0) = {d0}, det A(1) = {d1} ⇒ det A(m) = {alpha:g}·m + ({beta:g}) ⇒ suy biến khi m = {m0:g}")
    print(f"Đối chiếu NumPy: det A({m0:g}) = {np.linalg.det(A_of(m0)):.2e},  det A(0) = {np.linalg.det(A_of(0)):.4f}")
    print(f"rank A({m0:g}) = {rank(A_of(m0))} (NumPy: {np.linalg.matrix_rank(A_of(m0))}) < 4;  rank A(3) = {rank(A_of(3))}")

    x_true = np.array([1.0, 2.0, -1.0, 1.0])

    # (b1) m = 3 ≠ 4: nghiệm duy nhất
    A3 = A_of(3)
    b3 = multiply(A3, x_true.reshape(-1, 1)).ravel()
    info3 = classify_linear_system(A3, b3)
    x3 = solve_gj(A3, b3)
    print(f"\nm = 3: b = {b3}; phân loại: {info3}")
    print(f"  Nghiệm Gauss–Jordan = {x3};  NumPy = {np.linalg.solve(A3, b3)}")

    # (b2) m = m0: A suy biến
    A0 = A_of(m0)
    b_consistent = multiply(A0, x_true.reshape(-1, 1)).ravel()
    info_inf = classify_linear_system(A0, b_consistent)
    print(f"\nm = {m0:g}: b = {b_consistent}; phân loại: {info_inf}")
    # Khi rank A = n−1: mỗi cột của adj(A) là vector của nhân (A·adj A = 0), mỗi hàng là vector riêng trái (adj A·A = 0)
    adj = adjugate(A0)
    col = adj[:, np.argmax(np.sum(np.abs(adj), axis=0))]          # vector nhân (nghiệm của A v = 0)
    row = adj[np.argmax(np.sum(np.abs(adj), axis=1)), :]          # yᵀA = 0
    print(f"  Vector nhân v (cột của adj A) = {col};  |A·v|max = {np.max(np.abs(multiply(A0, col.reshape(-1, 1)))):.1e}")
    sample = []
    for t in (-1.0, 0.0, 0.5, 2.0):
        x = x_true + t * col
        err = float(np.max(np.abs(multiply(A0, x.reshape(-1, 1)).ravel() - b_consistent)))
        sample.append(err)
        print(f"  t = {t:>4}: x = x₀ + t·v = {np.round(x, 4)}, max|Ax − b| = {err:.1e}")
    b_bad = b_consistent + row  # yᵀb' = yᵀb + |y|² = |y|² ≠ 0 (vì yᵀb = 0) ⇒ b' ∉ không gian cột của A
    info_none = classify_linear_system(A0, b_bad)
    print(f"\nm = {m0:g}, b' = b + y (y là hàng của adj A): phân loại: {info_none}")
    return {"m0": m0, "alpha": alpha, "beta": beta, "info_unique": info3, "x3": x3, "b3": b3,
            "info_infinite": info_inf, "info_none": info_none, "null_vector": col,
            "residuals": sample, "x_true": x_true, "b_consistent": b_consistent, "b_bad": b_bad}


def main() -> None:
    solve_problem()


if __name__ == "__main__":
    main()
