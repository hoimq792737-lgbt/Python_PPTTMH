"""Chương 1 – Ma trận và Định thức (tổng hợp toàn bộ lõi & bài toán ứng dụng).

Gom từ:
- ch1_linear_algebra/src/mlmath/ch1.py
- ch1_linear_algebra/examples/lecture_examples.py
- ch1_linear_algebra/examples/linear_regression.py
- ch1_linear_algebra/examples/custom_basic_problem.py
- ch1_linear_algebra/examples/benchmark_determinant.py

Ghi chú cài đặt:
Các hàm lõi ma trận (nhân, chuyển vị, định thức, hạng, nghịch đảo, giải hệ) được
viết thuần Python + lưu trữ bằng mảng NumPy (không gọi ``np.linalg.*`` trong lõi).
"""

from __future__ import annotations

import operator
import statistics
import time
from typing import Any, Callable, Dict, List, Literal, NamedTuple, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "FORMULA_CATALOG_CH1",
    "SingularMatrixError",
    "LinearSystemInfo",
    "identity",
    "transpose",
    "conjugate_transpose",
    "add",
    "multiply",
    "matrix_power",
    "is_row_echelon",
    "is_upper_triangular",
    "is_lower_triangular",
    "is_diagonal",
    "is_identity",
    "is_symmetric",
    "is_hermitian",
    "classify_matrix_types",
    "minor_matrix",
    "cofactor",
    "det_laplace",
    "det_gauss",
    "row_echelon_form",
    "rank",
    "inverse_gj",
    "cofactor_matrix",
    "adjugate",
    "inverse_adj",
    "inverse_residual",
    "solve_gj",
    "classify_linear_system",
    "fit_normal_equations",
    "predict_linear",
    "r_squared",
    "make_house_price_data",
    "solve_matrix_equation_XA_At_B",
    "solve_parametric_3x3",
    "solve_parametric_4x4",
    "conditioning_experiment",
    "benchmark_determinant_methods",
]

Matrix = NDArray[Any]
Pivoting = Literal["partial", "first_nonzero"]
Scalar = Union[float, complex]

DEFAULT_RTOL: float = 1e-12
DEFAULT_SHAPE_ATOL: float = 1e-9

FORMULA_CATALOG_CH1: Dict[str, Dict[str, str]] = {
    "CH1_F01_TRANSPOSE": {
        "name": "Chuyển vị & Chuyển vị liên hợp",
        "math": r"(A^T)_{ij} = a_{ji},\quad (A^H)_{ij} = \overline{a_{ji}}",
    },
    "CH1_F02_ADD_MUL": {
        "name": "Cộng, Nhân ma trận & Lũy thừa A^k",
        "math": r"(AB)_{ij} = \sum_{k=1}^{p} a_{ik} b_{kj},\quad A^k \text{ (bình phương liên tiếp } O(n^3\log k)\text{)}",
    },
    "CH1_F03_DET_LAPLACE": {
        "name": "Định thức khai triển Laplace O(n!)",
        "math": r"\det(A) = \sum_{j=1}^n a_{ij}(-1)^{i+j}\det(M_{ij})",
    },
    "CH1_F04_DET_GAUSS": {
        "name": "Định thức bằng khử Gauss O(n³)",
        "math": r"\det(A) = (-1)^s \prod_{i=1}^n u_{ii}",
    },
    "CH1_F05_RANK_REF": {
        "name": "Dạng bậc thang & Hạng ma trận",
        "math": r"A \xrightarrow{\text{BĐSC hàng}} A^*,\quad \operatorname{rank}(A) = \text{số hàng khác } 0",
    },
    "CH1_F06_INVERSE_GJ": {
        "name": "Nghịch đảo Gauss–Jordan & Phụ hợp adj(A)/det(A)",
        "math": r"(A \mid I) \to (I \mid A^{-1}),\qquad A^{-1} = \frac{\operatorname{adj}(A)}{\det(A)}",
    },
    "CH1_F07_LINEAR_SYS": {
        "name": "Phân loại hệ Ax = b (Kronecker–Capelli) & Giải Gauss–Jordan",
        "math": r"(A \mid b) \to (I \mid x),\quad \operatorname{rank}(A) \text{ vs } \operatorname{rank}(A \mid b)",
    },
    "CH1_F08_OLS_NORMAL": {
        "name": "Hồi quy tuyến tính bằng Phương trình chuẩn",
        "math": r"(X^T X)w = X^T y \implies w = (X^T X)^{-1} X^T y",
    },
}


class SingularMatrixError(ValueError):
    """Ma trận suy biến (det = 0) nên không có nghịch đảo / hệ không giải duy nhất."""


class LinearSystemInfo(NamedTuple):
    """Kết quả phân loại hệ Ax = b theo định lý Kronecker–Capelli."""

    status: str  # "unique" | "infinite" | "none"
    rank_A: int
    rank_Ab: int
    n_unknowns: int


# ---------------------------------------------------------------------------
# Hàm phụ trợ: kiểm tra đầu vào, chuyển đổi
# ---------------------------------------------------------------------------
def _as_matrix(A: ArrayLike, name: str = "A") -> Matrix:
    if isinstance(A, (str, bytes)):
        raise TypeError(f"{name}: phải là ma trận số, nhận được chuỗi.")
    try:
        arr = np.asarray(A)
    except ValueError as exc:
        raise ValueError(f"{name}: các hàng có độ dài không đồng đều ({exc}).") from exc
    if arr.dtype.kind not in "iufc":
        raise TypeError(
            f"{name}: phần tử phải là số nguyên/thực/phức, nhận được dtype={arr.dtype}."
        )
    if arr.ndim != 2:
        raise ValueError(f"{name}: phải là mảng 2 chiều, nhận được ndim={arr.ndim}.")
    if arr.size == 0:
        raise ValueError(f"{name}: ma trận rỗng (shape={arr.shape}).")
    if arr.dtype.kind == "u":
        arr = arr.astype(np.int64)
    if arr.dtype.kind in "fc" and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: chứa NaN hoặc vô cùng (inf).")
    return arr


def _as_square(A: ArrayLike, name: str = "A") -> Matrix:
    arr = _as_matrix(A, name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name}: phải là ma trận vuông, nhận được shape={arr.shape}.")
    return arr


def _to_lists(arr: Matrix) -> List[List[Scalar]]:
    target = complex if arr.dtype.kind == "c" else float
    return arr.astype(target).tolist()


def _from_lists(rows: List[List[Any]], dtype: Any) -> Matrix:
    try:
        return np.array(rows, dtype=dtype)
    except OverflowError as exc:
        raise OverflowError(
            "Kết quả vượt phạm vi số nguyên 64-bit; hãy đổi dữ liệu sang float."
        ) from exc


def _max_abs(arr: Matrix) -> float:
    return float(np.max(np.abs(arr)))


def _resolve_tol(tol: Optional[float], scale: float) -> float:
    if tol is None:
        return DEFAULT_RTOL * scale
    if not isinstance(tol, (int, float, np.floating, np.integer)) or isinstance(tol, bool):
        raise TypeError("tol phải là số thực không âm hoặc None.")
    if tol < 0 or tol != tol:
        raise ValueError(f"tol phải >= 0, nhận được {tol}.")
    return float(tol)


def _shape_tol(arr: Matrix, tol: Optional[float]) -> float:
    if tol is None:
        return DEFAULT_SHAPE_ATOL * max(1.0, _max_abs(arr))
    return _resolve_tol(tol, 0.0)


def _check_pivoting(pivoting: str) -> None:
    if pivoting not in ("partial", "first_nonzero"):
        raise ValueError("pivoting phải là 'partial' hoặc 'first_nonzero'.")


def _select_pivot_row(
    M: List[List[Scalar]], col: int, start_row: int, tol: float, pivoting: str
) -> Optional[int]:
    if pivoting == "partial":
        best_row, best_val = None, tol
        for r in range(start_row, len(M)):
            v = abs(M[r][col])
            if v > best_val:
                best_row, best_val = r, v
        return best_row
    for r in range(start_row, len(M)):
        if abs(M[r][col]) > tol:
            return r
    return None


def identity(n: int, dtype: Any = float) -> Matrix:
    """Ma trận đơn vị cấp n (tự dựng, không dùng np.eye)."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError("n phải là số nguyên.")
    if n < 1:
        raise ValueError("n phải >= 1.")
    rows = [[1 if i == j else 0 for j in range(n)] for i in range(int(n))]
    return np.array(rows, dtype=dtype)


# ---------------------------------------------------------------------------
# A. Phép toán ma trận
# ---------------------------------------------------------------------------
def transpose(A: ArrayLike) -> Matrix:
    """Chuyển vị B = A^T."""
    arr = _as_matrix(A)
    m, n = arr.shape
    rows = arr.tolist()
    result = [[rows[i][j] for i in range(m)] for j in range(n)]
    return _from_lists(result, arr.dtype)


def conjugate_transpose(A: ArrayLike) -> Matrix:
    """Chuyển vị liên hợp B = A^H."""
    arr = _as_matrix(A)
    m, n = arr.shape
    rows = arr.tolist()
    result = [[rows[i][j].conjugate() for i in range(m)] for j in range(n)]
    return _from_lists(result, arr.dtype)


def add(A: ArrayLike, B: ArrayLike) -> Matrix:
    """Cộng hai ma trận cùng cỡ."""
    a, b = _as_matrix(A, "A"), _as_matrix(B, "B")
    if a.shape != b.shape:
        raise ValueError(f"Không thể cộng: A có shape {a.shape}, B có shape {b.shape}.")
    ra, rb = a.tolist(), b.tolist()
    m, n = a.shape
    result = [[ra[i][j] + rb[i][j] for j in range(n)] for i in range(m)]
    return _from_lists(result, np.result_type(a.dtype, b.dtype))


def multiply(A: ArrayLike, B: ArrayLike) -> Matrix:
    """Nhân hai ma trận theo định nghĩa C_ij = sum_k a_ik * b_kj."""
    a, b = _as_matrix(A, "A"), _as_matrix(B, "B")
    m, p = a.shape
    p2, n = b.shape
    if p != p2:
        raise ValueError(
            f"Không thể nhân: A có shape {a.shape}, B có shape {b.shape} "
            f"(số cột của A = {p} ≠ số hàng của B = {p2})."
        )
    ra, rb = a.tolist(), b.tolist()
    result: List[List[Any]] = []
    for i in range(m):
        row_i = ra[i]
        out_row = []
        for j in range(n):
            total = 0
            for k in range(p):
                total += row_i[k] * rb[k][j]
            out_row.append(total)
        result.append(out_row)
    return _from_lists(result, np.result_type(a.dtype, b.dtype))


def matrix_power(A: ArrayLike, k: int) -> Matrix:
    """Lũy thừa ma trận A^k (k nguyên >= 0) bằng bình phương liên tiếp."""
    arr = _as_square(A)
    if isinstance(k, (bool, np.bool_)):
        raise TypeError("k phải là số nguyên, không phải bool.")
    try:
        exponent = operator.index(k)
    except TypeError as exc:
        raise TypeError(f"k phải là số nguyên, nhận được {type(k).__name__}.") from exc
    if exponent < 0:
        raise ValueError("k phải >= 0. Với lũy thừa âm hãy tính inverse_gj(A) rồi lũy thừa |k|.")
    n = arr.shape[0]
    result = identity(n, dtype=arr.dtype)
    base = arr
    while exponent > 0:
        if exponent & 1:
            result = multiply(result, base)
        exponent >>= 1
        if exponent:
            base = multiply(base, base)
    return result


# ---------------------------------------------------------------------------
# B. Nhận dạng dạng ma trận
# ---------------------------------------------------------------------------
def is_row_echelon(A: ArrayLike, tol: Optional[float] = None) -> bool:
    arr = _as_matrix(A)
    eps = _shape_tol(arr, tol)
    previous_lead = -1
    seen_zero_row = False
    for row in arr.tolist():
        lead = next((j for j, v in enumerate(row) if abs(v) > eps), None)
        if lead is None:
            seen_zero_row = True
            continue
        if seen_zero_row or lead <= previous_lead:
            return False
        previous_lead = lead
    return True


def is_upper_triangular(A: ArrayLike, tol: Optional[float] = None) -> bool:
    arr = _as_matrix(A)
    if arr.shape[0] != arr.shape[1]:
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    n = arr.shape[0]
    return all(abs(rows[i][j]) <= eps for i in range(n) for j in range(i))


def is_lower_triangular(A: ArrayLike, tol: Optional[float] = None) -> bool:
    arr = _as_matrix(A)
    if arr.shape[0] != arr.shape[1]:
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    n = arr.shape[0]
    return all(abs(rows[i][j]) <= eps for i in range(n) for j in range(i + 1, n))


def is_diagonal(A: ArrayLike, tol: Optional[float] = None) -> bool:
    return is_upper_triangular(A, tol) and is_lower_triangular(A, tol)


def is_identity(A: ArrayLike, tol: Optional[float] = None) -> bool:
    arr = _as_matrix(A)
    if not is_diagonal(arr, tol):
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    return all(abs(rows[i][i] - 1) <= eps for i in range(arr.shape[0]))


def is_symmetric(A: ArrayLike, tol: Optional[float] = None) -> bool:
    arr = _as_matrix(A)
    if arr.shape[0] != arr.shape[1]:
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    n = arr.shape[0]
    return all(abs(rows[i][j] - rows[j][i]) <= eps for i in range(n) for j in range(i + 1, n))


def is_hermitian(A: ArrayLike, tol: Optional[float] = None) -> bool:
    arr = _as_matrix(A)
    if arr.shape[0] != arr.shape[1]:
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    n = arr.shape[0]
    return all(
        abs(rows[i][j] - rows[j][i].conjugate()) <= eps for i in range(n) for j in range(i, n)
    )


def classify_matrix_types(A: ArrayLike, tol: Optional[float] = None) -> Dict[str, bool]:
    """Kiểm tra toàn bộ 7 dạng đặc biệt của ma trận A."""
    return {
        "row_echelon": is_row_echelon(A, tol),
        "upper_triangular": is_upper_triangular(A, tol),
        "lower_triangular": is_lower_triangular(A, tol),
        "diagonal": is_diagonal(A, tol),
        "identity": is_identity(A, tol),
        "symmetric": is_symmetric(A, tol),
        "hermitian": is_hermitian(A, tol),
    }


# ---------------------------------------------------------------------------
# C. Định thức
# ---------------------------------------------------------------------------
def _minor_lists(rows: List[List[Any]], i: int, j: int) -> List[List[Any]]:
    return [r[:j] + r[j + 1:] for idx, r in enumerate(rows) if idx != i]


def minor_matrix(A: ArrayLike, i: int, j: int) -> Matrix:
    arr = _as_square(A)
    n = arr.shape[0]
    if n < 2:
        raise ValueError("Ma trận 1×1 không có ma trận con.")
    if not (0 <= i < n and 0 <= j < n):
        raise ValueError(f"Chỉ số (i={i}, j={j}) ngoài phạm vi 0..{n - 1}.")
    return _from_lists(_minor_lists(arr.tolist(), i, j), arr.dtype)


def _det_laplace_rec(M: List[List[Scalar]]) -> Scalar:
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    total: Scalar = 0.0
    sign = 1
    for j in range(n):
        a = M[0][j]
        if a != 0:
            total += sign * a * _det_laplace_rec(_minor_lists(M, 0, j))
        sign = -sign
    return total


def _clean(value: Scalar) -> Scalar:
    return complex(value) if isinstance(value, complex) else float(value)


def cofactor(A: ArrayLike, i: int, j: int) -> Scalar:
    minor = minor_matrix(A, i, j)
    sign = -1 if (i + j) % 2 else 1
    return _clean(sign * det_laplace(minor))


def det_laplace(A: ArrayLike, axis: Literal["row", "col"] = "row", index: int = 0) -> Scalar:
    """Định thức bằng khai triển Laplace đệ quy O(n!)."""
    arr = _as_square(A)
    if axis not in ("row", "col"):
        raise ValueError("axis phải là 'row' hoặc 'col'.")
    n = arr.shape[0]
    if not (0 <= index < n):
        raise ValueError(f"index={index} ngoài phạm vi 0..{n - 1}.")
    M = _to_lists(arr)
    if n <= 2:
        return _clean(_det_laplace_rec(M))
    if axis == "col":
        M = [[M[r][c] for r in range(n)] for c in range(n)]
    total: Scalar = 0.0
    for j in range(n):
        a = M[index][j]
        if a != 0:
            sign = -1 if (index + j) % 2 else 1
            total += sign * a * _det_laplace_rec(_minor_lists(M, index, j))
    return _clean(total)


def _det_gauss_lists(M: List[List[Scalar]], tol: float, pivoting: str) -> Scalar:
    n = len(M)
    swaps = 0
    for col in range(n):
        p = _select_pivot_row(M, col, col, tol, pivoting)
        if p is None:
            return 0.0
        if p != col:
            M[col], M[p] = M[p], M[col]
            swaps += 1
        pivot_row = M[col]
        pivot = pivot_row[col]
        for r in range(col + 1, n):
            row = M[r]
            factor = row[col] / pivot
            if factor != 0:
                for c in range(col + 1, n):
                    row[c] -= factor * pivot_row[c]
            row[col] = 0.0
    product: Scalar = 1.0
    for i in range(n):
        product *= M[i][i]
    return -product if swaps % 2 else product


def det_gauss(A: ArrayLike, tol: float = 0.0, pivoting: Pivoting = "partial") -> Scalar:
    """Định thức bằng khử Gauss đưa về tam giác trên O(n³)."""
    arr = _as_square(A)
    _check_pivoting(pivoting)
    tol = _resolve_tol(tol, 0.0)
    return _clean(_det_gauss_lists(_to_lists(arr), tol, pivoting))


# ---------------------------------------------------------------------------
# D. Hạng ma trận
# ---------------------------------------------------------------------------
def _fmt(x: Scalar) -> str:
    return f"{x:.6g}"


def row_echelon_form(
    A: ArrayLike,
    tol: Optional[float] = None,
    pivoting: Pivoting = "partial",
    steps: Optional[List[str]] = None,
) -> Tuple[Matrix, List[int], int]:
    """Đưa ma trận về dạng bậc thang, ghi lại từng bước biến đổi vào `steps` nếu truyền vào."""
    arr = _as_matrix(A)
    _check_pivoting(pivoting)
    eps = _resolve_tol(tol, _max_abs(arr))
    M = _to_lists(arr)
    m, n = arr.shape
    pivots: List[int] = []
    swaps = 0
    r = 0
    for c in range(n):
        if r >= m:
            break
        p = _select_pivot_row(M, c, r, eps, pivoting)
        if p is None:
            for rr in range(r, m):
                M[rr][c] = 0.0
            continue
        if p != r:
            M[r], M[p] = M[p], M[r]
            swaps += 1
            if steps is not None:
                steps.append(f"Đổi chỗ hàng {r + 1} ↔ hàng {p + 1} (chọn pivot cột {c + 1})")
        pivot = M[r][c]
        for rr in range(r + 1, m):
            factor = M[rr][c] / pivot
            if factor != 0:
                for cc in range(c, n):
                    M[rr][cc] -= factor * M[r][cc]
                if steps is not None:
                    steps.append(f"h{rr + 1} ← h{rr + 1} − ({_fmt(factor)})·h{r + 1}")
            M[rr][c] = 0.0
        pivots.append(c)
        r += 1
    return _from_lists(M, arr.dtype if arr.dtype.kind == "c" else float), pivots, swaps


def rank(A: ArrayLike, tol: Optional[float] = None, pivoting: Pivoting = "partial") -> int:
    _, pivots, _ = row_echelon_form(A, tol=tol, pivoting=pivoting)
    return len(pivots)


# ---------------------------------------------------------------------------
# E. Nghịch đảo và giải hệ
# ---------------------------------------------------------------------------
def _gauss_jordan_reduce(M: List[List[Scalar]], n: int, tol: float, pivoting: str) -> None:
    for col in range(n):
        p = _select_pivot_row(M, col, col, tol, pivoting)
        if p is None:
            raise SingularMatrixError(
                f"Ma trận suy biến (không tìm được pivot ở cột {col + 1}); không khả nghịch."
            )
        if p != col:
            M[col], M[p] = M[p], M[col]
        pivot = M[col][col]
        M[col] = [v / pivot for v in M[col]]
        pivot_row = M[col]
        for r in range(n):
            if r != col:
                factor = M[r][col]
                if factor != 0:
                    row = M[r]
                    for c in range(len(row)):
                        row[c] -= factor * pivot_row[c]
                    row[col] = 0.0


def inverse_gj(
    A: ArrayLike, tol: Optional[float] = None, pivoting: Pivoting = "partial"
) -> Matrix:
    """Nghịch đảo bằng Gauss–Jordan: (A | I) -> (I | A^-1)."""
    arr = _as_square(A)
    _check_pivoting(pivoting)
    eps = _resolve_tol(tol, _max_abs(arr))
    n = arr.shape[0]
    M = [row + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(_to_lists(arr))]
    if arr.dtype.kind == "c":
        M = [[complex(v) for v in row] for row in M]
    _gauss_jordan_reduce(M, n, eps, pivoting)
    inv = [row[n:] for row in M]
    return _from_lists(inv, complex if arr.dtype.kind == "c" else float)


def cofactor_matrix(A: ArrayLike, method: Literal["gauss", "laplace"] = "gauss") -> Matrix:
    arr = _as_square(A)
    if method not in ("gauss", "laplace"):
        raise ValueError("method phải là 'gauss' hoặc 'laplace'.")
    n = arr.shape[0]
    target = complex if arr.dtype.kind == "c" else float
    if n == 1:
        return np.array([[1.0]], dtype=target)
    M = _to_lists(arr)
    C: List[List[Scalar]] = []
    for i in range(n):
        row_out: List[Scalar] = []
        for j in range(n):
            minor = _minor_lists(M, i, j)
            d = (
                _det_laplace_rec(minor)
                if method == "laplace"
                else _det_gauss_lists(minor, 0.0, "partial")
            )
            row_out.append((-1 if (i + j) % 2 else 1) * d)
        C.append(row_out)
    return _from_lists(C, target)


def adjugate(A: ArrayLike, method: Literal["gauss", "laplace"] = "gauss") -> Matrix:
    return transpose(cofactor_matrix(A, method))


def inverse_adj(
    A: ArrayLike,
    method: Literal["gauss", "laplace"] = "gauss",
    det_tol: Optional[float] = None,
) -> Matrix:
    """Nghịch đảo theo công thức A^-1 = adj(A) / det(A)."""
    arr = _as_square(A)
    n = arr.shape[0]
    M = _to_lists(arr)
    d = (
        _det_laplace_rec(M)
        if method == "laplace"
        else _det_gauss_lists([r[:] for r in M], 0.0, "partial")
    )
    if det_tol is None:
        threshold = DEFAULT_RTOL * _max_abs(arr) ** n
    else:
        threshold = _resolve_tol(det_tol, 0.0)
    if abs(d) <= threshold:
        raise SingularMatrixError(
            f"det(A) = {d:.6g} ≈ 0 (≤ ngưỡng {threshold:.3g}); ma trận không khả nghịch."
        )
    adj = adjugate(arr, method)
    return _from_lists([[v / d for v in row] for row in adj.tolist()], adj.dtype)


def inverse_residual(A: ArrayLike, A_inv: ArrayLike) -> float:
    a = _as_square(A, "A")
    product = multiply(a, A_inv)
    diff = add(product, -identity(a.shape[0], dtype=float))
    return _max_abs(diff)


def solve_gj(
    A: ArrayLike,
    b: ArrayLike,
    tol: Optional[float] = None,
    pivoting: Pivoting = "partial",
) -> Matrix:
    """Giải hệ Ax = b (A vuông n×n) bằng Gauss–Jordan."""
    arr = _as_square(A)
    _check_pivoting(pivoting)
    n = arr.shape[0]
    rhs = np.asarray(b)
    is_vector = rhs.ndim == 1
    rhs2d = _as_matrix(rhs.reshape(-1, 1) if is_vector else rhs, "b")
    if rhs2d.shape[0] != n:
        raise ValueError(f"b có {rhs2d.shape[0]} hàng nhưng A có {n} hàng.")
    eps = _resolve_tol(tol, _max_abs(arr))
    is_complex = arr.dtype.kind == "c" or rhs2d.dtype.kind == "c"
    cast = complex if is_complex else float
    A_rows = arr.astype(cast).tolist()
    b_rows = rhs2d.astype(cast).tolist()
    M = [A_rows[i] + b_rows[i] for i in range(n)]
    _gauss_jordan_reduce(M, n, eps, pivoting)
    sol = [row[n:] for row in M]
    out = _from_lists(sol, cast)
    return out.reshape(-1) if is_vector else out


def classify_linear_system(A: ArrayLike, b: ArrayLike) -> LinearSystemInfo:
    """Phân loại hệ Ax = b theo định lý Kronecker–Capelli."""
    arr = _as_matrix(A)
    rhs = np.asarray(b)
    rhs2d = _as_matrix(rhs.reshape(-1, 1) if rhs.ndim == 1 else rhs, "b")
    if rhs2d.shape != (arr.shape[0], 1):
        raise ValueError(f"b phải có shape ({arr.shape[0]},) hoặc ({arr.shape[0]}, 1).")
    cast = complex if "c" in (arr.dtype.kind, rhs2d.dtype.kind) else float
    A_rows, b_rows = arr.astype(cast).tolist(), rhs2d.astype(cast).tolist()
    augmented = np.array([A_rows[i] + b_rows[i] for i in range(arr.shape[0])], dtype=cast)
    eps = DEFAULT_RTOL * _max_abs(augmented)
    r_a = rank(arr, tol=eps)
    r_ab = rank(augmented, tol=eps)
    n_unknowns = arr.shape[1]
    if r_a < r_ab:
        status = "none"
    elif r_a == n_unknowns:
        status = "unique"
    else:
        status = "infinite"
    return LinearSystemInfo(status, r_a, r_ab, n_unknowns)


# ---------------------------------------------------------------------------
# F. Các bài toán ứng dụng & bài giảng Chương 1 (gom từ examples/)
# ---------------------------------------------------------------------------
def fit_normal_equations(X: ArrayLike, y: ArrayLike) -> np.ndarray:
    """Giải phương trình chuẩn (X^T X)w = X^T y bằng Gauss–Jordan tự cài."""
    X_arr = _as_matrix(X, "X")
    y_arr = np.asarray(y, dtype=float).ravel()
    Xt = transpose(X_arr)
    XtX = multiply(Xt, X_arr)
    Xty = multiply(Xt, y_arr.reshape(-1, 1)).ravel()
    return solve_gj(XtX, Xty)


def predict_linear(X: ArrayLike, w: ArrayLike) -> np.ndarray:
    X_arr = _as_matrix(X, "X")
    w_arr = np.asarray(w, dtype=float).reshape(-1, 1)
    return multiply(X_arr, w_arr).ravel()


def r_squared(y: ArrayLike, y_hat: ArrayLike) -> float:
    y_a = np.asarray(y, dtype=float)
    yh = np.asarray(y_hat, dtype=float)
    ss_res = float(np.sum((y_a - yh) ** 2))
    ss_tot = float(np.sum((y_a - np.mean(y_a)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0


def make_house_price_data(seed: int = 2026, n: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Dữ liệu mẫu dự đoán giá nhà: [1, diện tích m², khoảng cách km] -> giá (tỷ đồng)."""
    rng = np.random.default_rng(seed)
    area = np.round(rng.uniform(30, 120, n), 1)
    dist = np.round(rng.uniform(1, 15, n), 1)
    noise = rng.normal(0, 0.15, n)
    price = np.round(0.5 + 0.05 * area - 0.12 * dist + noise, 2)
    X = np.column_stack([np.ones(n), area, dist])
    return X, price


def solve_matrix_equation_XA_At_B(A: ArrayLike, B: ArrayLike) -> Dict[str, Any]:
    """Bài giảng 4: Giải phương trình ma trận (X - A)A^T = B => X = B(A^T)^-1 + A."""
    A_arr = _as_square(A, "A").astype(float)
    B_arr = _as_matrix(B, "B").astype(float)
    d = float(det_gauss(A_arr))
    X = add(multiply(B_arr, inverse_gj(transpose(A_arr))), A_arr)
    lhs = multiply(add(X, -A_arr), transpose(A_arr))
    err = float(np.max(np.abs(lhs - B_arr)))
    return {"det_A": d, "X": X, "residual": err}


def solve_parametric_3x3(test_m: Tuple[float, ...] = (-2.0, 1.0, 0.0, 2.0, -1.0, 5.0)) -> Dict[str, Any]:
    """Bài giảng 3: Tìm m để A(m) = [[1,1,m],[1,m,1],[m,1,1]] khả nghịch."""
    def _det_family(m: float) -> float:
        return float(det_laplace([[1, 1, m], [1, m, 1], [m, 1, 1]]))

    nodes = [0.0, 1.0, 2.0, 3.0]
    V = [[x ** j for j in range(4)] for x in nodes]
    values = [_det_family(x) for x in nodes]
    coeffs = np.round(solve_gj(V, values), 9)  # c0 + c1 m + c2 m^2 + c3 m^3
    roots = np.sort(np.roots(coeffs[::-1]).real)
    table = {}
    for m in test_m:
        d = _det_family(m)
        try:
            inverse_gj([[1, 1, m], [1, m, 1], [m, 1, 1]])
            status = "khả nghịch"
        except SingularMatrixError:
            status = "KHÔNG khả nghịch"
        table[m] = (d, status)
    return {"coeffs": coeffs, "roots": roots, "table": table}


def solve_parametric_4x4() -> Dict[str, Any]:
    """Bài cơ bản tự đặt Chương 1: A(m) 4×4 có det(A(m)) = 2m - 8 và phân loại hệ A(m)x = b."""
    def A_of(m: float) -> np.ndarray:
        return np.array(
            [[1, 1, 0, 1], [1, 2, 1, 0], [0, 1, 3, 1], [1, 0, 1, m]], dtype=float
        )

    d0, d1 = float(det_laplace(A_of(0))), float(det_laplace(A_of(1)))
    alpha, beta = d1 - d0, d0
    m0 = -beta / alpha

    x_true = np.array([1.0, 2.0, -1.0, 1.0])
    A3 = A_of(3.0)
    b3 = multiply(A3, x_true.reshape(-1, 1)).ravel()
    info3 = classify_linear_system(A3, b3)
    x3 = solve_gj(A3, b3)

    A0 = A_of(m0)
    b_consistent = multiply(A0, x_true.reshape(-1, 1)).ravel()
    info_inf = classify_linear_system(A0, b_consistent)
    adj = adjugate(A0)
    null_vec = adj[:, int(np.argmax(np.sum(np.abs(adj), axis=0)))]
    left_null = adj[int(np.argmax(np.sum(np.abs(adj), axis=1))), :]
    b_bad = b_consistent + left_null
    info_none = classify_linear_system(A0, b_bad)

    return {
        "m0": m0,
        "alpha": alpha,
        "beta": beta,
        "rank_singular": rank(A0),
        "rank_regular": rank(A3),
        "info_unique": info3,
        "x3": x3,
        "b3": b3,
        "x_true": x_true,
        "info_infinite": info_inf,
        "null_vector": null_vec,
        "b_consistent": b_consistent,
        "info_none": info_none,
        "b_bad": b_bad,
    }


def conditioning_experiment(max_degree: int = 8) -> List[Dict[str, Any]]:
    """Thí nghiệm ảnh hưởng số điều kiện cond(X^T X) = cond(X)^2 trên hồi quy đa thức."""
    x = np.linspace(0, 10, 25)
    y = np.sin(x) + 0.1 * x
    rows: List[Dict[str, Any]] = []
    for d in range(1, max_degree + 1):
        X = np.vander(x, d + 1, increasing=True)
        cX = float(np.linalg.cond(X))
        cXtX = float(np.linalg.cond(np.asarray(multiply(transpose(X), X))))
        try:
            w = fit_normal_equations(X, y)
            w_ref = np.linalg.lstsq(X, y, rcond=None)[0]
            rel = float(np.linalg.norm(w - w_ref) / np.linalg.norm(w_ref))
        except SingularMatrixError:
            rel = None
        rows.append({"degree": d, "cond_X": cX, "cond_XtX": cXtX, "rel_err": rel})
    return rows


def benchmark_determinant_methods(
    max_laplace: int = 7, extra_gauss_sizes: Tuple[int, ...] = (15, 25, 40)
) -> List[Dict[str, Any]]:
    """Đo thời gian thực thi định thức Laplace O(n!) so với khử Gauss O(n³)."""
    def _timeit(func: Callable[[np.ndarray], Any], mat: np.ndarray, reps: int) -> float:
        samples = []
        for _ in range(reps):
            t0 = time.perf_counter()
            func(mat)
            samples.append(time.perf_counter() - t0)
        return statistics.median(samples)

    rng = np.random.default_rng(0)
    sizes = list(range(2, max_laplace + 1)) + [s for s in extra_gauss_sizes if s > max_laplace]
    rows: List[Dict[str, Any]] = []
    for n in sizes:
        A = rng.normal(size=(n, n))
        t_g = _timeit(det_gauss, A, 5 if n <= 40 else 3)
        d_g = float(det_gauss(A))
        d_np = float(np.linalg.det(A))
        t_l: Optional[float] = None
        if n <= max_laplace:
            reps_l = 3 if n <= 6 else 1
            t_l = _timeit(det_laplace, A, reps_l)
        rel_err = abs(d_g - d_np) / max(abs(d_np), 1e-300)
        rows.append(
            {
                "n": n,
                "t_laplace": t_l,
                "t_gauss": t_g,
                "ratio": (t_l / t_g) if (t_l is not None and t_g > 0) else None,
                "rel_err_vs_numpy": rel_err,
            }
        )
    return rows
