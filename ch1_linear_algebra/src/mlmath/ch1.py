"""Chương 1 – Ma trận và Định thức (tự cài đặt bằng Python + NumPy).

NumPy chỉ được dùng để *lưu trữ* mảng và kiểm tra kiểu / tính hữu hạn.
Mọi thuật toán (nhân ma trận, định thức, hạng, nghịch đảo, ...) được viết
bằng vòng lặp thuần Python. Không dùng ``@``, ``np.dot``, ``np.matmul``,
``np.linalg.*`` trong tệp này (có test tĩnh kiểm tra ràng buộc đó).

Quy ước lỗi
-----------
* ``TypeError``  : phần tử không phải số, ``k`` không phải số nguyên.
* ``ValueError`` : sai chiều/kích thước, rỗng, NaN/inf, tham số không hợp lệ.
* ``SingularMatrixError`` (con của ``ValueError``): ma trận không khả nghịch.
"""

from __future__ import annotations

import operator
from typing import Any, List, Literal, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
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
]

Matrix = NDArray[Any]
Pivoting = Literal["partial", "first_nonzero"]
Scalar = Union[float, complex]

#: Ngưỡng tương đối mặc định để coi pivot / định thức bằng 0.
DEFAULT_RTOL: float = 1e-12
#: Dung sai tuyệt đối mặc định (nhân với max(1, max|a|)) khi nhận dạng dạng ma trận.
DEFAULT_SHAPE_ATOL: float = 1e-9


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
    """Kiểm tra và chuyển ``A`` thành mảng 2 chiều số (int/float/complex).

    Trả về mảng mới/được giữ nguyên dtype (số nguyên không dấu đổi sang int64).
    """
    if isinstance(A, (str, bytes)):
        raise TypeError(f"{name}: phải là ma trận số, nhận được chuỗi.")
    try:
        arr = np.asarray(A)
    except ValueError as exc:  # danh sách các hàng có độ dài khác nhau
        raise ValueError(f"{name}: các hàng có độ dài không đồng đều ({exc}).") from exc
    if arr.dtype.kind not in "iufc":
        raise TypeError(
            f"{name}: phần tử phải là số nguyên/thực/phức, nhận được dtype={arr.dtype} "
            "(không chấp nhận bool, chuỗi, None, object)."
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
    """Như ``_as_matrix`` nhưng bắt buộc ma trận vuông."""
    arr = _as_matrix(A, name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name}: phải là ma trận vuông, nhận được shape={arr.shape}.")
    return arr


def _to_lists(arr: Matrix) -> List[List[Scalar]]:
    """Chuyển sang list-of-lists số thực (hoặc phức) để khử, tránh tràn số nguyên."""
    target = complex if arr.dtype.kind == "c" else float
    return arr.astype(target).tolist()


def _from_lists(rows: List[List[Any]], dtype: Any) -> Matrix:
    """Dựng lại ndarray từ list-of-lists, báo lỗi rõ ràng nếu tràn số nguyên."""
    try:
        return np.array(rows, dtype=dtype)
    except OverflowError as exc:
        raise OverflowError(
            "Kết quả vượt phạm vi số nguyên 64-bit; hãy đổi dữ liệu sang float "
            "(vd. A.astype(float))."
        ) from exc


def _max_abs(arr: Matrix) -> float:
    return float(np.max(np.abs(arr)))


def _resolve_tol(tol: Optional[float], scale: float) -> float:
    """Ngưỡng pivot: ``tol`` do người dùng đặt, hoặc ``DEFAULT_RTOL * scale``."""
    if tol is None:
        return DEFAULT_RTOL * scale
    if not isinstance(tol, (int, float, np.floating, np.integer)) or isinstance(tol, bool):
        raise TypeError("tol phải là số thực không âm hoặc None.")
    if tol < 0 or tol != tol:
        raise ValueError(f"tol phải >= 0, nhận được {tol}.")
    return float(tol)


def _shape_tol(arr: Matrix, tol: Optional[float]) -> float:
    """Dung sai cho các hàm nhận dạng dạng ma trận."""
    if tol is None:
        return DEFAULT_SHAPE_ATOL * max(1.0, _max_abs(arr))
    return _resolve_tol(tol, 0.0)


def _check_pivoting(pivoting: str) -> None:
    if pivoting not in ("partial", "first_nonzero"):
        raise ValueError("pivoting phải là 'partial' hoặc 'first_nonzero'.")


def _select_pivot_row(
    M: List[List[Scalar]], col: int, start_row: int, tol: float, pivoting: str
) -> Optional[int]:
    """Chọn hàng pivot trong cột ``col`` từ hàng ``start_row`` trở xuống.

    * ``partial``      : hàng có |phần tử| lớn nhất (giảm sai số làm tròn).
    * ``first_nonzero``: hàng đầu tiên có |phần tử| > tol.
    Trả về ``None`` nếu mọi phần tử đều có |.| <= tol.
    """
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
    """Ma trận đơn vị cấp ``n`` (tự dựng, không dùng ``np.eye``)."""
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
    """Chuyển vị: ``B = Aᵀ`` với ``b_ij = a_ji``. A cỡ m×n ⇒ B cỡ n×m. Độ phức tạp O(mn)."""
    arr = _as_matrix(A)
    m, n = arr.shape
    rows = arr.tolist()
    result = [[rows[i][j] for i in range(m)] for j in range(n)]
    return _from_lists(result, arr.dtype)


def conjugate_transpose(A: ArrayLike) -> Matrix:
    """Chuyển vị liên hợp: ``B = Aᴴ`` với ``b_ij = conj(a_ji)``. Với ma trận thực trùng ``Aᵀ``."""
    arr = _as_matrix(A)
    m, n = arr.shape
    rows = arr.tolist()
    result = [[rows[i][j].conjugate() for i in range(m)] for j in range(n)]
    return _from_lists(result, arr.dtype)


def add(A: ArrayLike, B: ArrayLike) -> Matrix:
    """Cộng hai ma trận cùng cỡ: ``c_ij = a_ij + b_ij``. Ném ``ValueError`` nếu khác cỡ."""
    a, b = _as_matrix(A, "A"), _as_matrix(B, "B")
    if a.shape != b.shape:
        raise ValueError(f"Không thể cộng: A có shape {a.shape}, B có shape {b.shape}.")
    ra, rb = a.tolist(), b.tolist()
    m, n = a.shape
    result = [[ra[i][j] + rb[i][j] for j in range(n)] for i in range(m)]
    return _from_lists(result, np.result_type(a.dtype, b.dtype))


def multiply(A: ArrayLike, B: ArrayLike) -> Matrix:
    """Nhân hai ma trận theo định nghĩa: ``c_ij = Σ_k a_ik · b_kj``.

    A cỡ m×p, B cỡ p×n ⇒ C cỡ m×n. Ba vòng lặp lồng nhau, độ phức tạp O(m·p·n).
    Ném ``ValueError`` nếu số cột của A khác số hàng của B.
    """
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
    """Lũy thừa ma trận ``Aᵏ`` (A vuông, k nguyên ≥ 0) bằng bình phương liên tiếp.

    ``A⁰ = I`` (quy ước, kể cả A = 0). Độ phức tạp O(n³ · log k).
    """
    arr = _as_square(A)
    if isinstance(k, (bool, np.bool_)):
        raise TypeError("k phải là số nguyên, không phải bool.")
    try:
        exponent = operator.index(k)
    except TypeError as exc:
        raise TypeError(f"k phải là số nguyên, nhận được {type(k).__name__}.") from exc
    if exponent < 0:
        raise ValueError(
            "k phải >= 0. Với lũy thừa âm hãy tính inverse_gj(A) rồi lũy thừa |k|."
        )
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
    """Kiểm tra ma trận bậc thang (có thể không vuông).

    (a) hàng toàn 0 nằm dưới mọi hàng khác 0;
    (b) phần tử khác 0 đầu tiên của hàng trên nằm chặt về bên trái hàng dưới.
    """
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
    """Tam giác trên: vuông và ``a_ij = 0`` với mọi i > j."""
    arr = _as_matrix(A)
    if arr.shape[0] != arr.shape[1]:
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    n = arr.shape[0]
    return all(abs(rows[i][j]) <= eps for i in range(n) for j in range(i))


def is_lower_triangular(A: ArrayLike, tol: Optional[float] = None) -> bool:
    """Tam giác dưới: vuông và ``a_ij = 0`` với mọi i < j."""
    arr = _as_matrix(A)
    if arr.shape[0] != arr.shape[1]:
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    n = arr.shape[0]
    return all(abs(rows[i][j]) <= eps for i in range(n) for j in range(i + 1, n))


def is_diagonal(A: ArrayLike, tol: Optional[float] = None) -> bool:
    """Đường chéo: vừa tam giác trên vừa tam giác dưới."""
    return is_upper_triangular(A, tol) and is_lower_triangular(A, tol)


def is_identity(A: ArrayLike, tol: Optional[float] = None) -> bool:
    """Ma trận đơn vị: đường chéo và ``a_ii = 1``."""
    arr = _as_matrix(A)
    if not is_diagonal(arr, tol):
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    return all(abs(rows[i][i] - 1) <= eps for i in range(arr.shape[0]))


def is_symmetric(A: ArrayLike, tol: Optional[float] = None) -> bool:
    """Đối xứng: vuông và ``A = Aᵀ`` (``|a_ij − a_ji| ≤ tol``)."""
    arr = _as_matrix(A)
    if arr.shape[0] != arr.shape[1]:
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    n = arr.shape[0]
    return all(abs(rows[i][j] - rows[j][i]) <= eps for i in range(n) for j in range(i + 1, n))


def is_hermitian(A: ArrayLike, tol: Optional[float] = None) -> bool:
    """Hermitian: vuông và ``A = Aᴴ`` (``|a_ij − conj(a_ji)| ≤ tol``, gồm cả đường chéo)."""
    arr = _as_matrix(A)
    if arr.shape[0] != arr.shape[1]:
        return False
    eps = _shape_tol(arr, tol)
    rows = arr.tolist()
    n = arr.shape[0]
    return all(
        abs(rows[i][j] - rows[j][i].conjugate()) <= eps for i in range(n) for j in range(i, n)
    )


# ---------------------------------------------------------------------------
# C. Định thức
# ---------------------------------------------------------------------------
def minor_matrix(A: ArrayLike, i: int, j: int) -> Matrix:
    """Ma trận con ``M_ij`` nhận được khi bỏ hàng i và cột j (chỉ số từ 0)."""
    arr = _as_square(A)
    n = arr.shape[0]
    if n < 2:
        raise ValueError("Ma trận 1×1 không có ma trận con (sẽ là ma trận 0×0).")
    if not (0 <= i < n and 0 <= j < n):
        raise ValueError(f"Chỉ số (i={i}, j={j}) ngoài phạm vi 0..{n - 1}.")
    rows = arr.tolist()
    return _from_lists(_minor_lists(rows, i, j), arr.dtype)


def _minor_lists(rows: List[List[Any]], i: int, j: int) -> List[List[Any]]:
    return [r[:j] + r[j + 1:] for idx, r in enumerate(rows) if idx != i]


def _det_laplace_rec(M: List[List[Scalar]]) -> Scalar:
    """Đệ quy Laplace theo hàng đầu. Cơ sở: 1×1 và 2×2."""
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    total: Scalar = 0.0
    sign = 1
    for j in range(n):
        a = M[0][j]
        if a != 0:  # bỏ qua số hạng 0 (không đổi bậc O(n!) ở trường hợp xấu nhất)
            total += sign * a * _det_laplace_rec(_minor_lists(M, 0, j))
        sign = -sign
    return total


def _clean(value: Scalar) -> Scalar:
    return complex(value) if isinstance(value, complex) else float(value)


def cofactor(A: ArrayLike, i: int, j: int) -> Scalar:
    """Phần bù đại số ``A_ij = (−1)^{i+j} · det(M_ij)`` (chỉ số từ 0; det con bằng Laplace)."""
    minor = minor_matrix(A, i, j)
    sign = -1 if (i + j) % 2 else 1
    return _clean(sign * det_laplace(minor))


def det_laplace(A: ArrayLike, axis: Literal["row", "col"] = "row", index: int = 0) -> Scalar:
    """Định thức bằng khai triển Laplace đệ quy.

    ``det A = Σ_j a_ij · (−1)^{i+j} · det(M_ij)`` (theo hàng ``index``) hoặc theo cột.
    Cơ sở: 1×1 ⇒ ``a``; 2×2 ⇒ ``a11·a22 − a12·a21``.

    Độ phức tạp: ``T(n) = n·T(n−1) + O(n²)`` ⇒ **O(n!)**.
    Chỉ dùng được với n nhỏ (n ≲ 10).
    """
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
        M = [[M[r][c] for r in range(n)] for c in range(n)]  # det(A) = det(Aᵀ)
    total: Scalar = 0.0
    for j in range(n):
        a = M[index][j]
        if a != 0:
            sign = -1 if (index + j) % 2 else 1
            total += sign * a * _det_laplace_rec(_minor_lists(M, index, j))
    return _clean(total)


def _det_gauss_lists(
    M: List[List[Scalar]], tol: float, pivoting: str
) -> Scalar:
    """Khử Gauss trên list-of-lists (sẽ bị sửa), trả về định thức."""
    n = len(M)
    swaps = 0
    for col in range(n):
        p = _select_pivot_row(M, col, col, tol, pivoting)
        if p is None:  # cả cột (từ hàng col xuống) bằng 0 ⇒ det = 0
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
    """Định thức bằng khử Gauss đưa về tam giác trên.

    ``det A = (−1)^s · Π u_ii`` với s là số lần đổi chỗ hai hàng.
    ``pivoting='partial'``: chọn phần tử |max| trong cột; ``'first_nonzero'``: phần tử khác 0 đầu tiên.
    Độ phức tạp ≈ (2/3)n³ ⇒ **O(n³)**.
    """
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
    """Đưa ma trận (bất kỳ cỡ m×n) về dạng bậc thang bằng biến đổi sơ cấp theo hàng.

    Trả về ``(U, pivot_columns, n_swaps)``. Nếu ``steps`` là một list, mỗi phép biến đổi
    được ghi vào đó dưới dạng chuỗi tiếng Việt (hàng đánh số từ 1).
    """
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
            for rr in range(r, m):  # dọn nhiễu nhỏ để dạng bậc thang sạch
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
    """Hạng = số pivot của dạng bậc thang. Luôn thỏa ``0 ≤ rank ≤ min(m, n)``."""
    _, pivots, _ = row_echelon_form(A, tol=tol, pivoting=pivoting)
    return len(pivots)


# ---------------------------------------------------------------------------
# E. Nghịch đảo và giải hệ
# ---------------------------------------------------------------------------
def _gauss_jordan_reduce(
    M: List[List[Scalar]], n: int, tol: float, pivoting: str
) -> None:
    """Biến đổi ``M = (A | R)`` (n hàng) thành ``(I | A⁻¹R)`` tại chỗ.

    Ném ``SingularMatrixError`` nếu không tìm được pivot ở một cột của A.
    """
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
    """Nghịch đảo bằng Gauss–Jordan: ``(A | I) → (I | A⁻¹)``.

    Ném ``SingularMatrixError`` khi A suy biến, ``ValueError`` khi A không vuông.
    """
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
    """Ma trận phần bù đại số ``C = (A_ij)``, ``A_ij = (−1)^{i+j}·det(M_ij)``."""
    arr = _as_square(A)
    if method not in ("gauss", "laplace"):
        raise ValueError("method phải là 'gauss' hoặc 'laplace'.")
    n = arr.shape[0]
    target = complex if arr.dtype.kind == "c" else float
    if n == 1:
        return np.array([[1.0]], dtype=target)  # det của ma trận rỗng = 1
    M = _to_lists(arr)
    C: List[List[Scalar]] = []
    for i in range(n):
        row_out: List[Scalar] = []
        for j in range(n):
            minor = _minor_lists(M, i, j)
            d = _det_laplace_rec(minor) if method == "laplace" else _det_gauss_lists(minor, 0.0, "partial")
            row_out.append((-1 if (i + j) % 2 else 1) * d)
        C.append(row_out)
    return _from_lists(C, target)


def adjugate(A: ArrayLike, method: Literal["gauss", "laplace"] = "gauss") -> Matrix:
    """Ma trận phụ hợp ``adj(A) = Cᵀ`` (chuyển vị của ma trận phần bù đại số)."""
    return transpose(cofactor_matrix(A, method))


def inverse_adj(
    A: ArrayLike,
    method: Literal["gauss", "laplace"] = "gauss",
    det_tol: Optional[float] = None,
) -> Matrix:
    """Nghịch đảo theo công thức ``A⁻¹ = adj(A) / det(A)``.

    ``det_tol``: ngưỡng coi det = 0; mặc định ``1e-12 · (max|a_ij|)ⁿ``.
    Ném ``SingularMatrixError`` (nêu giá trị det) nếu det = 0.
    """
    arr = _as_square(A)
    n = arr.shape[0]
    M = _to_lists(arr)
    d = _det_laplace_rec(M) if method == "laplace" else _det_gauss_lists([r[:] for r in M], 0.0, "partial")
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
    """Sai số kiểm chứng ``max |A·A_inv − I|`` (dùng ``multiply`` tự cài)."""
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
    """Giải ``A x = b`` (A vuông n×n) bằng Gauss–Jordan trên ma trận mở rộng ``(A | b)``.

    ``b`` có shape ``(n,)`` hoặc ``(n, k)``; kết quả cùng shape với ``b``.
    Ném ``SingularMatrixError`` khi A suy biến.
    """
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
    """Phân loại hệ ``A x = b`` (A cỡ m×n) bằng định lý Kronecker–Capelli.

    * ``rank A < rank (A|b)``                 ⇒ ``"none"`` (vô nghiệm);
    * ``rank A = rank (A|b) = n``             ⇒ ``"unique"``;
    * ``rank A = rank (A|b) < n``             ⇒ ``"infinite"``.
    """
    arr = _as_matrix(A)
    rhs = np.asarray(b)
    rhs2d = _as_matrix(rhs.reshape(-1, 1) if rhs.ndim == 1 else rhs, "b")
    if rhs2d.shape != (arr.shape[0], 1):
        raise ValueError(f"b phải có shape ({arr.shape[0]},) hoặc ({arr.shape[0]}, 1).")
    cast = complex if "c" in (arr.dtype.kind, rhs2d.dtype.kind) else float
    A_rows, b_rows = arr.astype(cast).tolist(), rhs2d.astype(cast).tolist()
    augmented = np.array([A_rows[i] + b_rows[i] for i in range(arr.shape[0])], dtype=cast)
    eps = DEFAULT_RTOL * _max_abs(augmented)  # cùng một ngưỡng cho cả hai hạng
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
