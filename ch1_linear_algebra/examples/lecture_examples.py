"""Các bài mẫu từ bài giảng (Bài 1–5). Chạy: python examples/lecture_examples.py"""
import numpy as np

from _common import fmt, header
from mlmath import (SingularMatrixError, adjugate, add, cofactor_matrix, det_gauss,
                    det_laplace, inverse_adj, inverse_gj, inverse_residual, matrix_power,
                    multiply, rank, row_echelon_form, solve_gj, transpose)


def problem1() -> dict:
    """Bài 1: khảo sát khả nghịch và tìm A⁻¹ của A = [[1,2,-1],[1,2,1],[2,3,0]]."""
    header("Bài 1: Khả nghịch và ma trận nghịch đảo")
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
    d_lap, d_gauss, d_np = det_laplace(A), det_gauss(A), np.linalg.det(A)
    print("A =\n", fmt(A))
    print(f"det(A): Laplace = {d_lap:.6f} | Gauss = {d_gauss:.6f} | NumPy = {d_np:.6f}")
    print("Tính tay (khai triển hàng 1): 1·(0−3) − 2·(0−2) + (−1)·(3−4) = −3 + 4 + 1 = 2 ≠ 0 ⇒ A khả nghịch.")
    print("Ma trận phần bù đại số C =\n", fmt(cofactor_matrix(A)))
    print("Ma trận phụ hợp adj(A) = Cᵀ =\n", fmt(adjugate(A)))
    inv_gj, inv_adj = inverse_gj(A), inverse_adj(A)
    inv_np = np.linalg.inv(A)
    print("A⁻¹ (Gauss–Jordan) =\n", fmt(inv_gj))
    print("A⁻¹ (adj/det)      =\n", fmt(inv_adj))
    print("A⁻¹ (NumPy, đối chiếu) =\n", fmt(inv_np))
    res = inverse_residual(A, inv_gj)
    print(f"max|A·A⁻¹ − I| = {res:.2e};  |GJ − NumPy|max = {np.max(np.abs(inv_gj - inv_np)):.2e}")
    return {"det": d_gauss, "det_laplace": d_lap, "inv_gj": inv_gj, "inv_adj": inv_adj,
            "inv_np": inv_np, "residual": res}


def problem2() -> dict:
    """Bài 2: hạng của ma trận 3×5 bằng biến đổi sơ cấp (có đổi hàng)."""
    header("Bài 2: Hạng của ma trận 3×5")
    A = np.array([[0, 2, 1, -1, 3],
                  [1, 2, 0, 0, 1],
                  [1, 4, 1, -1, 4]], dtype=float)  # hàng 3 = hàng 1 + hàng 2 ⇒ hạng ≤ 2
    print("A =\n", fmt(A))
    steps: list[str] = []
    U, pivots, swaps = row_echelon_form(A, steps=steps)
    for k, s in enumerate(steps, 1):
        print(f"  Bước {k}: {s}")
    print("Dạng bậc thang A* =\n", fmt(U))
    r = rank(A)
    print(f"Cột pivot (từ 1): {[c + 1 for c in pivots]} | số lần đổi hàng: {swaps}")
    print(f"rank(A) = số hàng khác 0 của A* = {r};  NumPy matrix_rank = {np.linalg.matrix_rank(A)}")
    return {"rank": r, "rank_np": int(np.linalg.matrix_rank(A)), "steps": steps, "U": U}


def det_family(m: float) -> float:
    """det của A(m) = [[1,1,m],[1,m,1],[m,1,1]] (dùng Laplace tự cài)."""
    return det_laplace([[1, 1, m], [1, m, 1], [m, 1, 1]])


def problem3() -> dict:
    """Bài 3: tìm m để A(m) = [[1,1,m],[1,m,1],[m,1,1]] khả nghịch."""
    header("Bài 3: Điều kiện của tham số m để A(m) khả nghịch")
    print("Tính tay: det A(m) = −m³ + 3m − 2 = −(m−1)²(m+2)  ⇒ khả nghịch ⇔ m ≠ 1 và m ≠ −2.")
    # det A(m) là đa thức bậc ≤ 3 theo m: nội suy qua 4 điểm m = 0,1,2,3 bằng hệ Vandermonde, giải bằng solve_gj.
    nodes = [0.0, 1.0, 2.0, 3.0]
    V = [[x ** j for j in range(4)] for x in nodes]
    values = [det_family(x) for x in nodes]
    coeffs = np.round(solve_gj(V, values), 9)  # c0 + c1 m + c2 m² + c3 m³
    print(f"Nội suy det(A(m)) qua m = {nodes}: hệ số (c0..c3) = {coeffs}")
    roots = np.sort(np.roots(coeffs[::-1]).real)  # NumPy chỉ để đối chiếu nghiệm
    print(f"Nghiệm của đa thức (NumPy np.roots) ≈ {np.round(roots, 4)}")
    results = {}
    for m in (-2.0, 1.0, 0.0, 2.0, -1.0, 5.0):
        d = det_family(m)
        try:
            inverse_gj([[1, 1, m], [1, m, 1], [m, 1, 1]])
            status = "khả nghịch"
        except SingularMatrixError:
            status = "KHÔNG khả nghịch"
        results[m] = (d, status)
        print(f"  m = {m:>5}: det = {d:>8.3f} → {status}")
    return {"coeffs": coeffs, "roots": roots, "table": results}


def problem4() -> dict:
    """Bài 4: giải (X − A)Aᵀ = B ⇒ X = B(Aᵀ)⁻¹ + A."""
    header("Bài 4: Phương trình ma trận (X − A)Aᵀ = B")
    A = np.array([[2, 1, 0], [0, 3, 1], [1, 0, 2]], dtype=float)
    B = np.array([[1, 2, 3], [0, 1, 4], [5, 6, 0]], dtype=float)
    d = det_gauss(A)
    print("A =\n", fmt(A), "\nB =\n", fmt(B))
    print(f"det(A) = {d:.4f} ≠ 0 ⇒ Aᵀ khả nghịch (det Aᵀ = det A).")
    print("Suy ra: (X − A)Aᵀ = B ⇔ X − A = B(Aᵀ)⁻¹ ⇔ X = B(Aᵀ)⁻¹ + A  (nhân bên PHẢI với (Aᵀ)⁻¹).")
    X = add(multiply(B, inverse_gj(transpose(A))), A)
    print("X =\n", fmt(X))
    lhs = multiply(add(X, -A), transpose(A))
    err = float(np.max(np.abs(lhs - B)))
    X_np = B @ np.linalg.inv(A.T) + A
    print(f"Kiểm tra: max|(X−A)Aᵀ − B| = {err:.2e};  |X − X_NumPy|max = {np.max(np.abs(X - X_np)):.2e}")
    return {"X": X, "X_np": X_np, "error": err, "A": A, "B": B}


def problem5() -> dict:
    """Bài 5: Aᵏ của ma trận đường chéo = diag(dᵢᵏ)."""
    header("Bài 5: Lũy thừa ma trận đường chéo")
    d = np.array([2.0, -1.0, 0.5])
    D = np.diag(d)
    errors = {}
    for k in (0, 1, 2, 5, 10):
        P = matrix_power(D, k)
        formula = np.diag(d ** k)
        errors[k] = (float(np.max(np.abs(P - formula))),
                     float(np.max(np.abs(P - np.linalg.matrix_power(D, k)))))
        print(f"k = {k:>2}: diag(A^k) = {np.diag(P)}  | sai lệch so với công thức: {errors[k][0]:.1e}, so với NumPy: {errors[k][1]:.1e}")
    print("Công thức: Dᵏ = diag(d₁ᵏ, …, dₙᵏ); D⁰ = I.")
    return {"errors": errors}


def main() -> None:
    problem1(); problem2(); problem3(); problem4(); problem5()


if __name__ == "__main__":
    main()
