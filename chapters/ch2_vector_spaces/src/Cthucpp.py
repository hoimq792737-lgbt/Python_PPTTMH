import matplotlib.pyplot as plt
import numpy as np


# ==============================================================================
# BỔ SUNG KHO CÔNG THỨC CHƯƠNG 2 (F14 -> F17)
# ==============================================================================
FORMULA_CATALOG_EXT = {
    "CH2_F14_INDEP_BASIS_DIM": {
        "name": "Kiểm tra ĐLTT, hạng hệ vector, trích cơ sở & số chiều",
        "math": "Đưa ma trận cột V về RREF -> rank(V) = số cột pivot; ĐLTT <=> rank(V) = số vector; cơ sở = các cột pivot của V",
    },
    "CH2_F15_UNIT_BALL_R2": {
        "name": "Hình cầu đơn vị trong R^2 theo chuẩn Lp",
        "math": "B_p(0, 1) = { (x, y) in R^2 : (|x|^p + |y|^p)^(1/p) <= 1 }",
    },
    "CH2_F16_CHAR_POLY_EIGENSPACE": {
        "name": "Đa thức đặc trưng det(A - lambda*I) (Faddeev-LeVerrier) & Không gian riêng N_lambda",
        "math": "p(lambda) = det(A - lambda*I);  N_lambda = Ker(A - lambda*I) = {x : (A - lambda*I)x = 0}",
    },
    "CH2_F17_CHOLESKY_HERMITIAN": {
        "name": "Khai triển Cholesky cho ma trận thực đối xứng / phức Hermitian xác định dương",
        "math": "A = L * L^H (L tam giác dưới, phần tử đường chéo thực dương)",
    },
}


def _rref(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, list[int]]:
    M = np.array(A, dtype=float, copy=True)
    m, n = M.shape
    pivot_cols = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        pivot = row + int(np.argmax(np.abs(M[row:, col])))
        if abs(M[pivot, col]) < tol:
            continue
        if pivot != row:
            M[[row, pivot]] = M[[pivot, row]]
        M[row] /= M[row, col]
        for r in range(m):
            if r != row:
                M[r] -= M[r, col] * M[row]
        pivot_cols.append(col)
        row += 1
    return M, pivot_cols


def analyze_vector_system(V_cols: np.ndarray, tol: float = 1e-10) -> dict:
    """
    [FORMULA: CH2_F14_INDEP_BASIS_DIM]
    Phân tích hệ vector bất kỳ (mỗi cột của V_cols là 1 vector trong R^m):
    - Kiểm tra độc lập tuyến tính
    - Tính hạng & số chiều không gian sinh Span(V)
    - Trích một cơ sở từ hệ sinh V
    """
    V = np.asarray(V_cols, dtype=float)
    _, num_vecs = V.shape
    _, pivot_cols = _rref(V, tol)

    # [FORMULA: CH2_F14_INDEP_BASIS_DIM] Hạng = số chiều = số cột pivot
    rank = len(pivot_cols)
    is_independent = (rank == num_vecs)
    basis_cols = V[:, pivot_cols]

    return {
        "is_linearly_independent": is_independent,
        "rank": rank,
        "dimension": rank,
        "pivot_indices": pivot_cols,
        "extracted_basis": basis_cols,
    }


def verify_same_span(V_cols: np.ndarray, Q_cols: np.ndarray, tol: float = 1e-10) -> bool:
    """
    [FORMULA: CH2_F05_GRAM_SCHMIDT] & [FORMULA: CH2_F14_INDEP_BASIS_DIM]
    Kiểm tra Span(V) == Span(Q) <=> rank(V) == rank(Q) == rank([V | Q]).
    """
    r_v = analyze_vector_system(V_cols, tol)["rank"]
    r_q = analyze_vector_system(Q_cols, tol)["rank"]
    r_vq = analyze_vector_system(np.hstack([V_cols, Q_cols]), tol)["rank"]
    return r_v == r_q == r_vq


def plot_unit_balls_r2(p_values: list[float] = [1, 2, 4, np.inf], save_path: str | None = None) -> None:
    """
    [FORMULA: CH2_F15_UNIT_BALL_R2]
    Vẽ đường biên hình cầu đơn vị ||x||_p = 1 trong R^2 cho nhiều chuẩn Lp.
    """
    from matplotlib.lines import Line2D

    grid = np.linspace(-1.25, 1.25, 400)
    X, Y = np.meshgrid(grid, grid)

    plt.figure(figsize=(6, 6))
    colors = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad"]
    handles = []

    for idx, p in enumerate(p_values):
        color = colors[idx % len(colors)]
        if p == np.inf:
            # [FORMULA: CH2_F15_UNIT_BALL_R2] ||(x, y)||_inf = max(|x|, |y|)
            Z = np.maximum(np.abs(X), np.abs(Y))
            label = r"$\ell_\infty$"
        else:
            # [FORMULA: CH2_F15_UNIT_BALL_R2] ||(x, y)||_p = (|x|^p + |y|^p)^(1/p)
            Z = (np.abs(X) ** p + np.abs(Y) ** p) ** (1.0 / p)
            label = rf"$\ell_{{{p}}}$"
        plt.contour(X, Y, Z, levels=[1.0], colors=[color], linewidths=2)
        handles.append(Line2D([0], [0], color=color, lw=2, label=label))

    plt.axhline(0, color="gray", lw=0.7, ls="--")
    plt.axvline(0, color="gray", lw=0.7, ls="--")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.title("Hình cầu đơn vị trong $\\mathbb{R}^2$ theo các chuẩn $\\ell_p$")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.legend(handles=handles, loc="upper right")
    plt.grid(alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def characteristic_polynomial(A: np.ndarray) -> np.ndarray:
    """
    [FORMULA: CH2_F16_CHAR_POLY_EIGENSPACE]
    Lập hệ số đa thức đặc trưng p(lambda) = det(A - lambda*I) theo bậc giảm dần của lambda
    bằng thuật toán Faddeev-LeVerrier (chỉ dùng nhân ma trận và trace).
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Chỉ lập đa thức đặc trưng cho ma trận vuông.")
    n = A.shape[0]

    coeffs_monic = np.zeros(n + 1, dtype=float)
    coeffs_monic[0] = 1.0
    M = np.eye(n, dtype=float)
    for k in range(1, n + 1):
        if k > 1:
            M = A @ M + coeffs_monic[k - 1] * np.eye(n, dtype=float)
        # [FORMULA: CH2_F16_CHAR_POLY_EIGENSPACE] c_k = -(1/k) * trace(A @ M_k)
        AM = A @ M
        coeffs_monic[k] = -float(np.trace(AM)) / k

    return ((-1) ** n) * coeffs_monic


def eigenspace_basis(A: np.ndarray, lam: float, tol: float = 1e-8) -> np.ndarray:
    """
    [FORMULA: CH2_F16_CHAR_POLY_EIGENSPACE]
    Tìm cơ sở không gian riêng N_lambda = Ker(A - lambda*I) (các vector xếp theo cột).
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    # [FORMULA: CH2_F16_CHAR_POLY_EIGENSPACE] Giải hệ thuần nhất (A - lam*I)x = 0 qua RREF
    M = A - lam * np.eye(n, dtype=float)
    R, pivot_cols = _rref(M, tol)
    free_cols = [c for c in range(n) if c not in pivot_cols]

    basis_vecs = []
    for free_c in free_cols:
        v = np.zeros(n, dtype=float)
        v[free_c] = 1.0
        for r, piv_c in enumerate(pivot_cols):
            v[piv_c] = -R[r, free_c]
        basis_vecs.append(v)

    return np.column_stack(basis_vecs) if basis_vecs else np.zeros((n, 0))


def cholesky_hermitian(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """
    [FORMULA: CH2_F17_CHOLESKY_HERMITIAN]
    Khai triển Cholesky A = L @ L^H cho ma trận thực đối xứng hoặc phức Hermitian xác định dương.
    """
    A = np.asarray(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not np.allclose(A, A.conj().T, atol=tol):
        raise ValueError("Ma trận phải là ma trận đối xứng thực hoặc Hermitian (A = A^H).")
    n = A.shape[0]
    dtype = complex if np.iscomplexobj(A) else float
    L = np.zeros((n, n), dtype=dtype)

    for i in range(n):
        for j in range(i + 1):
            # [FORMULA: CH2_F17_CHOLESKY_HERMITIAN] s = sum_{k<j} L_ik * conj(L_jk)
            s = np.sum(L[i, :j] * np.conj(L[j, :j]))
            if i == j:
                val = np.real(A[i, i] - s)
                if val <= tol:
                    raise ValueError("Ma trận không xác định dương.")
                L[i, i] = np.sqrt(val)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]
    return L


def solve_custom_basic_p2x() -> dict:
    """
    Bài tự đặt cơ bản: Trong không gian đa thức bậc <= 2 (P_2[x]) với cơ sở chính tắc {1, x, x^2},
    xét phép biến đổi tuyến tính đạo hàm + dịch chuyển: T(p(x)) = p'(x) + 2*p(x).
    """
    A = np.array([
        [2.0, 1.0, 0.0],
        [0.0, 2.0, 2.0],
        [0.0, 0.0, 2.0],
    ])
    char_poly = characteristic_polynomial(A)
    eigenspace_2 = eigenspace_basis(A, lam=2.0)

    S_cols = np.array([
        [1.0, 0.0, 1.0, 0.0],
        [1.0, 1.0, 2.0, 0.0],
        [0.0, 1.0, 1.0, 1.0],
    ])
    sys_info = analyze_vector_system(S_cols)

    return {
        "matrix_T": A,
        "char_poly_desc": char_poly,
        "eigenspace_lam2": eigenspace_2,
        "system_S_analysis": sys_info,
    }