"""Chương 2 – Không gian Vector, Ánh xạ Tuyến tính, Chéo hóa & PCA (tổng hợp).

Gom từ:
- chap2-vector spaces/src/Cthuc.py   (Chuẩn, Đổi cơ sở, Gram–Schmidt, Sylvester, Cholesky, Trace)
- chap2-vector spaces/src/Cthucp.py  (Ma trận ánh xạ tuyến tính, Im/Ker, A'=P^-1AP, Jacobi, PCA)
- chap2-vector spaces/src/Cthucpp.py (ĐLTT/hạng/cơ sở, Hình cầu Lp, Đa thức đặc trưng, N_lambda, Cholesky Hermitian)
- chap2-vector spaces/test/Slove.py  (Giao diện bài toán Chương 2)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
from numpy.typing import ArrayLike

from .ch1_linear_algebra import det_gauss, inverse_gj

__all__ = [
    "FORMULA_CATALOG_CH2",
    "rref",
    "vector_norm",
    "frobenius_norm",
    "matrix_trace",
    "analyze_vector_system",
    "verify_same_span",
    "change_of_basis_matrix",
    "transform_coordinates",
    "gram_schmidt",
    "check_sylvester",
    "cholesky_decomposition",
    "cholesky_hermitian",
    "standard_matrix_of_linear_map",
    "im_and_ker_basis",
    "linear_map_change_basis",
    "characteristic_polynomial",
    "eigenspace_basis",
    "orthogonal_diagonalization_jacobi",
    "matrix_power_diag",
    "pca_from_scratch",
    "plot_unit_balls_r2",
    "solve_custom_basic_p2x",
    "Chapter2Solver",
]

FORMULA_CATALOG_CH2: Dict[str, Dict[str, str]] = {
    "CH2_F01_NORM_LP": {
        "name": "Chuẩn vector (Euclid L2 / Lp / Max L_inf)",
        "math": r"\|x\|_p = \left(\sum |x_i|^p\right)^{1/p},\quad \|x\|_\infty = \max_i |x_i|",
    },
    "CH2_F02_NORM_FROB": {
        "name": "Chuẩn Frobenius của ma trận",
        "math": r"\|A\|_F = \sqrt{\sum_i \sum_j a_{ij}^2}",
    },
    "CH2_F03_CHANGE_BASIS": {
        "name": "Tìm ma trận chuyển cơ sở P(B → S)",
        "math": r"(B^* \mid S^*) \xrightarrow{\text{BĐSC hàng}} (I \mid P_{B \to S})",
    },
    "CH2_F04_COORD_TRANS": {
        "name": "Đổi tọa độ vector giữa hai cơ sở",
        "math": r"[u]_B = P_{B \to S} \cdot [u]_S",
    },
    "CH2_F05_GRAM_SCHMIDT": {
        "name": "Quá trình trực chuẩn hóa Gram–Schmidt",
        "math": r"u'_k = v_k - \sum_{j<k} \langle v_k, u_j \rangle u_j,\quad u_k = \frac{u'_k}{\|u'_k\|_2}",
    },
    "CH2_F06_SYLVESTER": {
        "name": "Tiêu chuẩn Sylvester kiểm tra xác định dương",
        "math": r"A \succ 0 \iff A = A^T \text{ và } \det(A_k) > 0\ (\forall k=1..n)",
    },
    "CH2_F07_CHOLESKY": {
        "name": "Khai triển Cholesky (A = L L^T)",
        "math": r"L_{ii} = \sqrt{A_{ii} - \sum_{k<i} L_{ik}^2},\quad L_{ij} = \frac{A_{ij} - \sum_{k<j} L_{ik} L_{jk}}{L_{jj}}",
    },
    "CH2_F08_TRACE": {
        "name": "Vết của ma trận vuông",
        "math": r"\operatorname{trace}(A) = \sum_{i=1}^n a_{ii}",
    },
    "CH2_F09_LINEAR_MAP_MATRIX": {
        "name": "Lập ma trận chính tắc ánh xạ tuyến tính f: R^n → R^m",
        "math": r"A = [\,f(e_1) \mid f(e_2) \mid \dots \mid f(e_n)\,]",
    },
    "CH2_F10_IM_KER_RANK_NULL": {
        "name": "Cơ sở Im(f), Ker(f) & Định lý hạng – số khuyết",
        "math": r"\dim(\operatorname{Im} f) + \dim(\operatorname{Ker} f) = n",
    },
    "CH2_F11_SIMILAR_MATRIX": {
        "name": "Đổi cơ sở cho phép biến đổi tuyến tính",
        "math": r"A' = P^{-1} A P",
    },
    "CH2_F12_ORTHO_DIAG": {
        "name": "Chéo hóa trực giao (Jacobi) & tính A^k",
        "math": r"P^T A P = D = \operatorname{diag}(\lambda_1,\dots,\lambda_n),\quad A^k = P D^k P^T",
    },
    "CH2_F13_PCA_FROM_SCRATCH": {
        "name": "PCA từ đầu bằng chéo hóa trực giao ma trận hiệp phương sai",
        "math": r"X_c = X - \bar{X},\quad \Sigma = \frac{X_c^T X_c}{n-1},\quad Z = X_c W_k",
    },
    "CH2_F14_INDEP_BASIS_DIM": {
        "name": "Kiểm tra ĐLTT, hạng hệ vector, trích cơ sở & số chiều",
        "math": r"\text{ĐLTT} \iff \operatorname{rank}(V) = k;\quad \text{cơ sở} = \text{các cột pivot của } V",
    },
    "CH2_F15_UNIT_BALL_R2": {
        "name": "Hình cầu đơn vị trong R² theo chuẩn Lp",
        "math": r"B_p(0, 1) = \{(x_1, x_2) \in \mathbb{R}^2 : (|x_1|^p + |x_2|^p)^{1/p} \le 1\}",
    },
    "CH2_F16_CHAR_POLY_EIGENSPACE": {
        "name": "Đa thức đặc trưng (Faddeev–LeVerrier) & Không gian riêng N_λ",
        "math": r"p(\lambda) = \det(A - \lambda I),\quad N_\lambda = \operatorname{Ker}(A - \lambda I)",
    },
    "CH2_F17_CHOLESKY_HERMITIAN": {
        "name": "Khai triển Cholesky cho ma trận đối xứng thực / phức Hermitian",
        "math": r"A = L L^H\ (A = A^H \succ 0)",
    },
}


# ---------------------------------------------------------------------------
# Hàm phụ trợ
# ---------------------------------------------------------------------------
def _is_symmetric(A: np.ndarray, tol: float = 1e-10) -> bool:
    return A.ndim == 2 and A.shape[0] == A.shape[1] and bool(np.allclose(A, A.T, atol=tol))


def rref(A: ArrayLike, tol: float = 1e-10) -> Tuple[np.ndarray, List[int]]:
    """Đưa ma trận A (m × n) về dạng bậc thang rút gọn (RREF) và trả về các cột pivot."""
    M = np.array(A, dtype=float, copy=True)
    if M.ndim != 2 or M.size == 0:
        raise ValueError("A phải là ma trận 2 chiều khác rỗng.")
    m, n = M.shape
    pivot_cols: List[int] = []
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


# ---------------------------------------------------------------------------
# Phần 1: Chuẩn, Đổi cơ sở, Gram–Schmidt, Sylvester, Cholesky, Trace
# ---------------------------------------------------------------------------
def vector_norm(x: ArrayLike, p: float = 2.0) -> float:
    """[CH2_F01_NORM_LP] Tính chuẩn Lp (hoặc L_inf) của vector."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("Vector không được rỗng.")
    if p == np.inf:
        return float(np.max(np.abs(arr)))
    if p <= 0:
        raise ValueError("p phải > 0 hoặc np.inf.")
    return float(np.sum(np.abs(arr) ** p) ** (1.0 / p))


def frobenius_norm(A: ArrayLike) -> float:
    """[CH2_F02_NORM_FROB] Chuẩn Frobenius của ma trận."""
    arr = np.asarray(A, dtype=float)
    return float(np.sqrt(np.sum(arr ** 2)))


def matrix_trace(A: ArrayLike) -> float:
    """[CH2_F08_TRACE] Vết của ma trận vuông."""
    arr = np.asarray(A, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Chỉ tính trace cho ma trận vuông.")
    return float(sum(arr[i, i] for i in range(arr.shape[0])))


def analyze_vector_system(V_cols: ArrayLike, tol: float = 1e-10) -> Dict[str, Any]:
    """[CH2_F14_INDEP_BASIS_DIM] Kiểm tra ĐLTT, hạng, số chiều và trích cơ sở từ hệ vector cột."""
    V = np.asarray(V_cols, dtype=float)
    if V.ndim != 2 or V.size == 0:
        raise ValueError("V_cols phải là ma trận 2D khác rỗng (mỗi cột là 1 vector).")
    _, num_vecs = V.shape
    R, pivot_cols = rref(V, tol)
    rk = len(pivot_cols)
    return {
        "is_linearly_independent": rk == num_vecs,
        "rank": rk,
        "dimension": rk,
        "pivot_indices": pivot_cols,
        "extracted_basis": V[:, pivot_cols],
        "rref": R,
    }


def verify_same_span(V_cols: ArrayLike, Q_cols: ArrayLike, tol: float = 1e-10) -> bool:
    """Kiểm tra Span(V) == Span(Q) <=> rank(V) == rank(Q) == rank([V | Q])."""
    V = np.asarray(V_cols, dtype=float)
    Q = np.asarray(Q_cols, dtype=float)
    r_v = analyze_vector_system(V, tol)["rank"]
    r_q = analyze_vector_system(Q, tol)["rank"]
    r_vq = analyze_vector_system(np.hstack([V, Q]), tol)["rank"]
    return r_v == r_q == r_vq


def change_of_basis_matrix(B_cols: ArrayLike, S_cols: ArrayLike, tol: float = 1e-10) -> np.ndarray:
    """[CH2_F03_CHANGE_BASIS] Tìm P(B -> S) bằng biến đổi sơ cấp: (B* | S*) -> (I | P)."""
    B = np.asarray(B_cols, dtype=float)
    S = np.asarray(S_cols, dtype=float)
    if B.ndim != 2 or S.ndim != 2 or B.shape[0] != B.shape[1] or B.shape != S.shape:
        raise ValueError("B_cols và S_cols phải là ma trận vuông cùng cỡ (các vector xếp theo cột).")
    n = B.shape[0]
    aug = np.hstack([B.copy(), S.copy()])
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(aug[col:, col])))
        if abs(aug[pivot, col]) < tol:
            raise ValueError("Hệ B không độc lập tuyến tính, không thể làm cơ sở.")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        aug[col] /= aug[col, col]
        for row in range(n):
            if row != col:
                aug[row] -= aug[row, col] * aug[col]
    return aug[:, n:]


def transform_coordinates(P_B_to_S: ArrayLike, u_S: ArrayLike) -> np.ndarray:
    """[CH2_F04_COORD_TRANS] Tính [u]_B = P(B -> S) * [u]_S."""
    P = np.asarray(P_B_to_S, dtype=float)
    u = np.asarray(u_S, dtype=float).ravel()
    if P.shape[1] != u.size:
        raise ValueError(f"Kích thước P {P.shape} không khớp vector [u]_S ({u.size},).")
    return np.array([float(np.sum(P[i, :] * u)) for i in range(P.shape[0])], dtype=float)


def gram_schmidt(V_cols: ArrayLike, tol: float = 1e-10) -> np.ndarray:
    """[CH2_F05_GRAM_SCHMIDT] Trực chuẩn hóa các cột của V thành Q (Q^T Q = I)."""
    V = np.asarray(V_cols, dtype=float)
    if V.ndim != 2 or V.size == 0:
        raise ValueError("V_cols phải là ma trận 2D khác rỗng.")
    m, k = V.shape
    Q = np.zeros((m, k), dtype=float)
    for j in range(k):
        u = V[:, j].copy()
        for i in range(j):
            proj_coeff = float(np.sum(V[:, j] * Q[:, i]))
            u = u - proj_coeff * Q[:, i]
        norm_u = vector_norm(u, p=2.0)
        if norm_u < tol:
            raise ValueError(f"Vector cột {j + 1} phụ thuộc tuyến tính với các vector trước đó.")
        Q[:, j] = u / norm_u
    return Q


def check_sylvester(A: ArrayLike, tol: float = 1e-10) -> Tuple[bool, List[float]]:
    """[CH2_F06_SYLVESTER] Kiểm tra xác định dương qua định thức các ma trận con chính góc trái."""
    arr = np.asarray(A, dtype=float)
    if not _is_symmetric(arr, tol):
        return False, []
    n = arr.shape[0]
    minors = [float(det_gauss(arr[:k, :k])) for k in range(1, n + 1)]
    return all(d > tol for d in minors), minors


def cholesky_decomposition(A: ArrayLike, tol: float = 1e-10) -> np.ndarray:
    """[CH2_F07_CHOLESKY] Khai triển Cholesky A = L @ L^T cho ma trận thực đối xứng xác định dương."""
    arr = np.asarray(A, dtype=float)
    if not _is_symmetric(arr, tol):
        raise ValueError("Ma trận không đối xứng thực.")
    n = arr.shape[0]
    L = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1):
            s = float(np.sum(L[i, :j] * L[j, :j]))
            if i == j:
                val = arr[i, i] - s
                if val <= tol:
                    raise ValueError("Ma trận không xác định dương, không thể khai triển Cholesky.")
                L[i, i] = float(np.sqrt(val))
            else:
                L[i, j] = (arr[i, j] - s) / L[j, j]
    return L


def cholesky_hermitian(A: ArrayLike, tol: float = 1e-10) -> np.ndarray:
    """[CH2_F17_CHOLESKY_HERMITIAN] Khai triển Cholesky A = L @ L^H cho ma trận thực đối xứng / phức Hermitian."""
    arr = np.asarray(A)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or not np.allclose(arr, arr.conj().T, atol=tol):
        raise ValueError("Ma trận phải là ma trận đối xứng thực hoặc phức Hermitian (A = A^H).")
    n = arr.shape[0]
    dtype = complex if np.iscomplexobj(arr) else float
    L = np.zeros((n, n), dtype=dtype)
    for i in range(n):
        for j in range(i + 1):
            s = np.sum(L[i, :j] * np.conj(L[j, :j]))
            if i == j:
                val = float(np.real(arr[i, i] - s))
                if val <= tol:
                    raise ValueError("Ma trận không xác định dương.")
                L[i, i] = np.sqrt(val)
            else:
                L[i, j] = (arr[i, j] - s) / L[j, j]
    return L


# ---------------------------------------------------------------------------
# Phần 2: Ánh xạ tuyến tính, Đa thức đặc trưng, Chéo hóa trực giao & PCA
# ---------------------------------------------------------------------------
def standard_matrix_of_linear_map(f: Callable[[np.ndarray], Sequence[float]], n: int) -> np.ndarray:
    """[CH2_F09_LINEAR_MAP_MATRIX] Lập ma trận chính tắc A = [f(e_1) | ... | f(e_n)]."""
    cols = []
    for j in range(n):
        e_j = np.zeros(n, dtype=float)
        e_j[j] = 1.0
        cols.append(np.asarray(f(e_j), dtype=float).ravel())
    return np.column_stack(cols)


def im_and_ker_basis(A: ArrayLike, tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    """[CH2_F10_IM_KER_RANK_NULL] Tìm cơ sở Im(f) và Ker(f) theo cột từ ma trận A (m × n)."""
    arr = np.asarray(A, dtype=float)
    _, n = arr.shape
    R, pivot_cols = rref(arr, tol)
    im_basis = arr[:, pivot_cols] if pivot_cols else np.zeros((arr.shape[0], 0))
    free_cols = [c for c in range(n) if c not in pivot_cols]
    ker_vectors = []
    for free_c in free_cols:
        vec = np.zeros(n, dtype=float)
        vec[free_c] = 1.0
        for r, piv_c in enumerate(pivot_cols):
            vec[piv_c] = -R[r, free_c]
        ker_vectors.append(vec)
    ker_basis = np.column_stack(ker_vectors) if ker_vectors else np.zeros((n, 0))
    return im_basis, ker_basis


def linear_map_change_basis(A: ArrayLike, P: ArrayLike) -> np.ndarray:
    """[CH2_F11_SIMILAR_MATRIX] Ma trận phép biến đổi trong cơ sở mới A' = P^-1 A P."""
    A_arr = np.asarray(A, dtype=float)
    P_arr = np.asarray(P, dtype=float)
    P_inv = np.asarray(inverse_gj(P_arr), dtype=float)
    return P_inv @ A_arr @ P_arr


def characteristic_polynomial(A: ArrayLike) -> np.ndarray:
    """[CH2_F16_CHAR_POLY_EIGENSPACE] Hệ số đa thức đặc trưng det(A - λI) bậc giảm dần (Faddeev–LeVerrier)."""
    arr = np.asarray(A, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Chỉ lập đa thức đặc trưng cho ma trận vuông.")
    n = arr.shape[0]
    coeffs_monic = np.zeros(n + 1, dtype=float)
    coeffs_monic[0] = 1.0
    M = np.eye(n, dtype=float)
    for k in range(1, n + 1):
        if k > 1:
            M = arr @ M + coeffs_monic[k - 1] * np.eye(n, dtype=float)
        AM = arr @ M
        coeffs_monic[k] = -float(np.trace(AM)) / k
    return ((-1) ** n) * coeffs_monic


def eigenspace_basis(A: ArrayLike, lam: float, tol: float = 1e-8) -> np.ndarray:
    """[CH2_F16_CHAR_POLY_EIGENSPACE] Tìm cơ sở không gian riêng N_λ = Ker(A - λI) theo cột."""
    arr = np.asarray(A, dtype=float)
    n = arr.shape[0]
    M = arr - float(lam) * np.eye(n, dtype=float)
    _, ker = im_and_ker_basis(M, tol=tol)
    return ker


def orthogonal_diagonalization_jacobi(
    A: ArrayLike, tol: float = 1e-10, max_iter: int = 1000
) -> Tuple[np.ndarray, np.ndarray]:
    """[CH2_F12_ORTHO_DIAG] Chéo hóa trực giao ma trận đối xứng thực bằng thuật toán xoay Jacobi."""
    arr = np.asarray(A, dtype=float)
    if not _is_symmetric(arr, tol):
        raise ValueError("Chỉ chéo hóa trực giao được cho ma trận đối xứng thực.")
    D = arr.copy()
    n = D.shape[0]
    P = np.eye(n, dtype=float)
    for _ in range(max_iter):
        off_diag = np.abs(np.triu(D, k=1))
        idx = int(np.argmax(off_diag))
        p, q = divmod(idx, n)
        if off_diag[p, q] < tol:
            break
        tau = (D[q, q] - D[p, p]) / (2.0 * D[p, q])
        t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + np.sqrt(1.0 + tau * tau))
        c = 1.0 / np.sqrt(1.0 + t * t)
        s = t * c
        G = np.eye(n, dtype=float)
        G[p, p], G[q, q] = c, c
        G[p, q], G[q, p] = s, -s
        D = G.T @ D @ G
        P = P @ G
    eigvals = np.diag(D)
    order = np.argsort(eigvals)[::-1]
    return eigvals[order], P[:, order]


def matrix_power_diag(A: ArrayLike, k: int) -> np.ndarray:
    """[CH2_F12_ORTHO_DIAG] Lũy thừa ma trận đối xứng A^k = P D^k P^T."""
    eigvals, P = orthogonal_diagonalization_jacobi(A)
    return P @ np.diag(eigvals ** k) @ P.T


def pca_from_scratch(X: ArrayLike, k: int) -> Dict[str, Any]:
    """[CH2_F13_PCA_FROM_SCRATCH] PCA từ đầu bằng chéo hóa trực giao ma trận hiệp phương sai."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("X phải là ma trận 2D có ít nhất 2 mẫu.")
    n, d = arr.shape
    if not (1 <= k <= d):
        raise ValueError(f"Số thành phần chính k phải nằm trong [1, {d}].")
    mean_vec = np.mean(arr, axis=0)
    X_c = arr - mean_vec
    cov_matrix = (X_c.T @ X_c) / float(n - 1)
    eigvals, W = orthogonal_diagonalization_jacobi(cov_matrix)
    W_k = W[:, :k]
    Z = X_c @ W_k
    total_var = float(np.sum(eigvals))
    explained_ratio = eigvals[:k] / total_var if total_var > 0 else np.zeros(k)
    return {
        "X_projected": Z,
        "components": W_k,
        "eigenvalues": eigvals,
        "explained_variance_ratio": explained_ratio,
        "cov_matrix": cov_matrix,
        "mean": mean_vec,
    }


def plot_unit_balls_r2(
    p_values: Sequence[float] = (1, 2, 4, np.inf),
    save_path: Optional[str] = None,
) -> matplotlib.figure.Figure:
    """[CH2_F15_UNIT_BALL_R2] Vẽ đường biên hình cầu đơn vị ||x||_p = 1 trong R² và trả về Figure."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    grid = np.linspace(-1.25, 1.25, 350)
    X, Y = np.meshgrid(grid, grid)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    palette = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad", "#f39c12", "#16a085"]
    handles = []

    for idx, p in enumerate(p_values):
        color = palette[idx % len(palette)]
        if p == np.inf:
            Z = np.maximum(np.abs(X), np.abs(Y))
            label = r"$\ell_\infty$"
        else:
            Z = (np.abs(X) ** p + np.abs(Y) ** p) ** (1.0 / p)
            label = rf"$\ell_{{{p:g}}}$"
        ax.contour(X, Y, Z, levels=[1.0], colors=[color], linewidths=2)
        handles.append(Line2D([0], [0], color=color, lw=2, label=label))

    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.axvline(0, color="gray", lw=0.7, ls="--")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(r"Hình cầu đơn vị trong $\mathbb{R}^2$ theo chuẩn $\ell_p$")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(handles=handles, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def solve_custom_basic_p2x() -> Dict[str, Any]:
    """Bài tự đặt cơ bản Chương 2: T(p(x)) = p'(x) + 2p(x) trên P_2[x] & hệ vector S."""
    A = np.array([[2.0, 1.0, 0.0], [0.0, 2.0, 2.0], [0.0, 0.0, 2.0]])
    char_poly = characteristic_polynomial(A)
    eigenspace_2 = eigenspace_basis(A, lam=2.0)
    S_cols = np.array(
        [[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 2.0, 0.0], [0.0, 1.0, 1.0, 1.0]]
    )
    sys_info = analyze_vector_system(S_cols)
    return {
        "matrix_T": A,
        "char_poly_desc": char_poly,
        "eigenspace_lam2": eigenspace_2,
        "system_S_analysis": sys_info,
    }


class Chapter2Solver:
    """Hệ thống thống nhất phân tích -> đề xuất công thức -> giải cho toàn bộ Chương 2."""

    def analyze(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        task = problem["task"]
        plan: Dict[str, Any] = {"task": task, "valid": True, "observations": [], "formulas": []}

        if task == "change_of_basis":
            B, S = np.asarray(problem["B"], float), np.asarray(problem["S"], float)
            det_B, det_S = float(det_gauss(B)), float(det_gauss(S))
            plan["observations"].append(f"Không gian R^{B.shape[0]}; det(B*)={det_B:.4f}, det(S*)={det_S:.4f}.")
            if abs(det_B) < 1e-10 or abs(det_S) < 1e-10:
                plan["valid"] = False
                plan["observations"].append("LỖI: Một trong hai hệ không phải cơ sở (det = 0).")
            else:
                plan["formulas"].append("CH2_F03_CHANGE_BASIS")
                if "u_S" in problem:
                    plan["formulas"].append("CH2_F04_COORD_TRANS")
        elif task == "gram_schmidt":
            V = np.asarray(problem["V"], float)
            plan["observations"].append(f"Đầu vào gồm {V.shape[1]} vector trong R^{V.shape[0]}.")
            plan["formulas"].extend(["CH2_F01_NORM_LP", "CH2_F05_GRAM_SCHMIDT"])
        elif task == "positive_definite_cholesky":
            A = np.asarray(problem["A"], float)
            sym = _is_symmetric(A)
            plan["observations"].append(f"Ma trận {A.shape}, đối xứng: {sym}.")
            if not sym:
                plan["valid"] = False
            else:
                plan["formulas"].extend(["CH2_F06_SYLVESTER", "CH2_F07_CHOLESKY", "CH2_F08_TRACE"])
        elif task == "linear_map":
            A = (
                np.asarray(problem["A"], float)
                if "A" in problem
                else standard_matrix_of_linear_map(problem["f"], problem["n_in"])
            )
            m, n = A.shape
            plan["observations"].append(f"Ánh xạ tuyến tính f: R^{n} -> R^{m}.")
            if "f" in problem:
                plan["formulas"].append("CH2_F09_LINEAR_MAP_MATRIX")
            plan["formulas"].append("CH2_F10_IM_KER_RANK_NULL")
            if "P_new_basis" in problem:
                if m != n:
                    plan["valid"] = False
                else:
                    plan["formulas"].append("CH2_F11_SIMILAR_MATRIX")
        elif task == "orthogonal_diagonalization":
            A = np.asarray(problem["A"], float)
            if not _is_symmetric(A):
                plan["valid"] = False
                plan["observations"].append("LỖI: Ma trận không đối xứng thực.")
            else:
                plan["formulas"].append("CH2_F12_ORTHO_DIAG")
        elif task == "pca":
            X = np.asarray(problem["X"], float)
            k = int(problem["k"])
            if not (1 <= k <= X.shape[1]) or X.shape[0] < 2:
                plan["valid"] = False
            else:
                plan["formulas"].extend(["CH2_F12_ORTHO_DIAG", "CH2_F13_PCA_FROM_SCRATCH"])
        else:
            plan["valid"] = False
            plan["observations"].append(f"Chưa hỗ trợ dạng bài: {task}")
        return plan

    def solve(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        plan = self.analyze(problem)
        if not plan["valid"]:
            return {"status": "invalid", "plan": plan, "result": {}}

        task = problem["task"]
        res: Dict[str, Any] = {}
        if task == "change_of_basis":
            P = change_of_basis_matrix(problem["B"], problem["S"])
            res["P_B_to_S"] = P
            if "u_S" in problem:
                res["u_B"] = transform_coordinates(P, problem["u_S"])
        elif task == "gram_schmidt":
            res["Q"] = gram_schmidt(problem["V"])
        elif task == "positive_definite_cholesky":
            A = np.asarray(problem["A"], float)
            is_pd, minors = check_sylvester(A)
            res.update({"is_positive_definite": is_pd, "leading_minors": minors, "trace": matrix_trace(A)})
            if is_pd:
                res["L"] = cholesky_decomposition(A)
        elif task == "linear_map":
            A = (
                np.asarray(problem["A"], float)
                if "A" in problem
                else standard_matrix_of_linear_map(problem["f"], problem["n_in"])
            )
            im_b, ker_b = im_and_ker_basis(A)
            res.update({"A": A, "im_basis": im_b, "ker_basis": ker_b})
            if "P_new_basis" in problem:
                res["A_new_basis"] = linear_map_change_basis(A, problem["P_new_basis"])
        elif task == "orthogonal_diagonalization":
            A = np.asarray(problem["A"], float)
            eigvals, P = orthogonal_diagonalization_jacobi(A)
            res.update({"eigenvalues": eigvals, "P": P, "D": np.diag(eigvals)})
            if "power_k" in problem:
                res["A_k"] = matrix_power_diag(A, int(problem["power_k"]))
        elif task == "pca":
            res.update(pca_from_scratch(problem["X"], int(problem["k"])))

        return {"status": "solved", "plan": plan, "result": res}
