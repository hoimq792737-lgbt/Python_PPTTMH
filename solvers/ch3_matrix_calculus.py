"""Chương 3 – Giải tích Ma trận & Đạo hàm Hàm nhiều biến (tổng hợp).

Gom từ:
- ch3_matrix_calculus/ch3.py
- ch3_matrix_calculus/bt.py
- ch3_matrix_calculus/cthuc.py
- ch3_matrix_calculus/test.py
- ch3_matrix_calculus/import sympy as sp.py
(Loại bỏ các bản sao trùng lặp: 'ch3 - Sao chép.py', 'import numpy as np.py')
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import sympy as sp
from numpy.typing import ArrayLike

__all__ = [
    "FORMULA_CATALOG_CH3",
    "COMMON_GRADIENT_FORMS",
    "parse_sympy_expr",
    "higher_order_derivative_1d",
    "taylor_expansion",
    "gradient_and_hessian",
    "analyze_scalar_extrema",
    "vector_derivative_doc",
    "product_rule_vector",
    "chain_rule_composition",
    "common_matrix_gradient",
    "numerical_gradient_1d",
    "numerical_gradient_nd",
    "numerical_gradient_matrix",
    "verify_common_gradient",
]

FORMULA_CATALOG_CH3: Dict[str, Dict[str, str]] = {
    "CH3_F01_TAYLOR": {
        "name": "Khai triển Taylor / Maclaurin hàm 1 biến & phần dư Lagrange",
        "math": r"f(x) = \sum_{k=0}^{n} \frac{f^{(k)}(t_0)}{k!}(x - t_0)^k + R_n(x)",
    },
    "CH3_F02_GRAD_HESS": {
        "name": "Gradient, Ma trận Hessian & Phân loại cực trị hàm nhiều biến",
        "math": r"\nabla f(x) = 0,\quad H(x) = \left[\frac{\partial^2 f}{\partial x_i \partial x_j}\right],\quad \Delta = AC - B^2",
    },
    "CH3_F03_VEC_DERIV": {
        "name": "Ma trận đạo hàm hàm véc tơ f: R^m → R^n (quy ước m × n)",
        "math": r"(\nabla f(x))_{ij} = \frac{\partial f_j}{\partial x_i}\quad (i=1..m,\; j=1..n)",
    },
    "CH3_F04_PROD_RULE": {
        "name": "Quy tắc tích cho hàm véc tơ f(x)^T g(x)",
        "math": r"\nabla \big(f(x)^T g(x)\big) = \nabla f(x)\, g(x) + \nabla g(x)\, f(x)",
    },
    "CH3_F05_CHAIN_RULE": {
        "name": "Quy tắc chuỗi cho hàm hợp g(f(x))",
        "math": r"\nabla_x g(f(x)) = \nabla_x f(x) \cdot \nabla_f g(f)",
    },
    "CH3_F06_MATRIX_GRAD": {
        "name": "Bảng công thức đạo hàm hàm véc tơ / ma trận thường gặp (Mục 3.6)",
        "math": r"\nabla_x \|Ax - b\|_2^2 = 2A^T(Ax - b),\quad \nabla_X \|X\|_F^2 = 2X,\quad \nabla_X \det(X) = \det(X) X^{-T}",
    },
    "CH3_F07_NUM_GRAD": {
        "name": "Kiểm tra đạo hàm bằng sai phân trung tâm O(δ²)",
        "math": r"\frac{\partial f}{\partial x_i} \approx \frac{f(x + \delta e_i) - f(x - \delta e_i)}{2\delta}",
    },
}

COMMON_GRADIENT_FORMS: Tuple[str, ...] = (
    "a^T x",
    "A x",
    "x^T A x",
    "||Ax - b||_2^2",
    "a^T x x^T b",
    "trace(A X)",
    "a^T X b",
    "||X||_F^2",
    "trace(X^T A X)",
    "det(X)",
    "||AX - B||_F^2",
)


def parse_sympy_expr(expr_str: str, var_names: Sequence[str]) -> Tuple[sp.Expr, List[sp.Symbol]]:
    """Chuyển chuỗi biểu thức toán học sang SymPy Expr với tập biến thực cho trước."""
    symbols = [sp.Symbol(name.strip(), real=True) for name in var_names if name.strip()]
    local_dict: Dict[str, Any] = {str(s): s for s in symbols}
    local_dict.update(
        {
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "exp": sp.exp,
            "log": sp.log,
            "ln": sp.log,
            "sqrt": sp.sqrt,
            "pi": sp.pi,
            "E": sp.E,
            "e": sp.E,
        }
    )
    cleaned = expr_str.strip().replace("^", "**")
    expr = sp.sympify(cleaned, locals=local_dict)
    return expr, symbols


# ---------------------------------------------------------------------------
# 3.1 Đạo hàm cấp cao & Khai triển Taylor / Maclaurin
# ---------------------------------------------------------------------------
def higher_order_derivative_1d(expr: sp.Expr, var: sp.Symbol, n: int) -> sp.Expr:
    """Tính đạo hàm cấp n của hàm 1 biến f(x)."""
    if n < 0:
        raise ValueError("Cấp đạo hàm n phải >= 0.")
    return sp.simplify(sp.diff(expr, var, n))


def taylor_expansion(
    expr: sp.Expr,
    var: sp.Symbol,
    point: float = 0.0,
    order: int = 4,
    include_remainder: bool = False,
    eval_at: Optional[float] = None,
) -> Dict[str, Any]:
    """Khai triển Taylor của f(x) quanh `point` đến cấp `order` (point=0 là Maclaurin)."""
    if order < 0:
        raise ValueError("Cấp khai triển order phải >= 0.")
    t0 = sp.nsimplify(point) if isinstance(point, (int, float)) else point
    poly = sp.Integer(0)
    derivatives: List[sp.Expr] = []
    for k in range(order + 1):
        dk = sp.diff(expr, var, k)
        derivatives.append(sp.simplify(dk))
        val_k = dk.subs(var, t0)
        poly += (val_k / sp.factorial(k)) * (var - t0) ** k
    poly = sp.simplify(poly)

    res: Dict[str, Any] = {
        "expr": expr,
        "point": t0,
        "order": order,
        "polynomial": poly,
        "derivatives": derivatives,
    }
    if include_remainder:
        c = sp.Symbol("c", real=True)
        rem = (sp.diff(expr, var, order + 1).subs(var, c) / sp.factorial(order + 1)) * (
            var - t0
        ) ** (order + 1)
        res["remainder"] = sp.simplify(rem)

    if eval_at is not None:
        exact_val = float(sp.N(expr.subs(var, eval_at)))
        approx_val = float(sp.N(poly.subs(var, eval_at)))
        res["eval_at"] = float(eval_at)
        res["exact_value"] = exact_val
        res["approx_value"] = approx_val
        res["abs_error"] = abs(exact_val - approx_val)

    return res


# ---------------------------------------------------------------------------
# 3.2 - 3.3.1 Đạo hàm riêng, Gradient, Hessian & Phân loại cực trị
# ---------------------------------------------------------------------------
def gradient_and_hessian(
    expr: sp.Expr, vars_list: Sequence[sp.Symbol]
) -> Tuple[sp.Matrix, sp.Matrix]:
    """Tính vector cột Gradient (n×1) và ma trận Hessian (n×n)."""
    grad = sp.Matrix([sp.diff(expr, v) for v in vars_list])
    hess = sp.hessian(expr, vars_list)
    return grad, hess


def _numeric_real_eigenvalues(H_pt: sp.Matrix) -> Optional[List[float]]:
    """Chuyển trị riêng Hessian tại điểm dừng sang danh sách số thực để so sánh an toàn."""
    try:
        H_num = np.array(H_pt.evalf().tolist(), dtype=complex)
        if np.max(np.abs(H_num.imag)) > 1e-8:
            return None
        H_real = H_num.real
        vals = np.linalg.eigvalsh(0.5 * (H_real + H_real.T))
        return [float(v) for v in vals]
    except Exception:
        return None


def analyze_scalar_extrema(
    expr: sp.Expr, vars_list: Sequence[sp.Symbol]
) -> Dict[str, Any]:
    """Tính Gradient, Hessian, tìm điểm dừng và phân loại cực trị (hỗ trợ cả Delta 2 biến)."""
    vars_seq = list(vars_list)
    grad, hess = gradient_and_hessian(expr, vars_seq)
    raw_pts = sp.solve(grad, vars_seq, dict=True)

    # Chỉ giữ các điểm dừng thực
    stationary_results: List[Dict[str, Any]] = []
    for pt in raw_pts:
        # Bỏ qua nghiệm phức nếu có
        is_real_pt = True
        for v in vars_seq:
            if v in pt:
                val = sp.N(pt[v])
                if abs(sp.im(val)) > 1e-9:
                    is_real_pt = False
                    break
        if not is_real_pt:
            continue

        H_pt = sp.simplify(hess.subs(pt))
        f_val = sp.simplify(expr.subs(pt))
        eigvals_sym = H_pt.eigenvals()
        eigvals_num = _numeric_real_eigenvalues(H_pt)

        discriminant_2d: Optional[Dict[str, Any]] = None
        if len(vars_seq) == 2:
            A = sp.simplify(H_pt[0, 0])
            B = sp.simplify(H_pt[0, 1])
            C = sp.simplify(H_pt[1, 1])
            delta = sp.simplify(A * C - B**2)
            discriminant_2d = {"A": A, "B": B, "C": C, "Delta": delta}

        tol = 1e-9
        if eigvals_num is not None:
            if all(v > tol for v in eigvals_num):
                classification = "Cực tiểu địa phương (Hessian xác định dương)"
            elif all(v < -tol for v in eigvals_num):
                classification = "Cực đại địa phương (Hessian xác định âm)"
            elif any(v > tol for v in eigvals_num) and any(v < -tol for v in eigvals_num):
                classification = "Điểm yên ngựa (không đạt cực trị)"
            else:
                classification = "Chưa kết luận chắc chắn (Hessian suy biến / bán xác định)"
        else:
            classification = "Chưa kết luận chắc chắn (điểm dừng chứa tham số)"

        stationary_results.append(
            {
                "point": pt,
                "f_value": f_val,
                "hessian": H_pt,
                "eigenvalues_sym": eigvals_sym,
                "eigenvalues_num": eigvals_num,
                "discriminant_2d": discriminant_2d,
                "classification": classification,
            }
        )

    return {
        "expr": expr,
        "vars": vars_seq,
        "gradient": grad,
        "hessian": hess,
        "stationary_points": stationary_results,
    }


# ---------------------------------------------------------------------------
# 3.4 - 3.5 Đạo hàm hàm véc tơ, Quy tắc tích & Quy tắc chuỗi
# ---------------------------------------------------------------------------
def vector_derivative_doc(f_vec: sp.Matrix, vars_list: Sequence[sp.Symbol]) -> sp.Matrix:
    """Ma trận đạo hàm (m × n) theo quy ước (3.10): hàng = biến vào, cột = thành phần hàm ra."""
    return sp.Matrix(
        [
            [sp.diff(f_vec[j], vars_list[i]) for j in range(len(f_vec))]
            for i in range(len(vars_list))
        ]
    )


def product_rule_vector(
    f_vec: sp.Matrix, g_vec: sp.Matrix, vars_list: Sequence[sp.Symbol]
) -> Dict[str, Any]:
    """Quy tắc tích (3.11): grad(f^T g) = grad(f) g + grad(g) f, kèm đối chiếu tính trực tiếp."""
    df = vector_derivative_doc(f_vec, vars_list)
    dg = vector_derivative_doc(g_vec, vars_list)
    grad_rule = sp.simplify(df * g_vec + dg * f_vec)
    scalar_fg = sp.simplify((f_vec.T * g_vec)[0, 0])
    grad_direct = sp.Matrix([sp.simplify(sp.diff(scalar_fg, v)) for v in vars_list])
    matches = sp.simplify(grad_rule - grad_direct) == sp.zeros(len(vars_list), 1)
    return {
        "df": df,
        "dg": dg,
        "scalar_fg": scalar_fg,
        "grad_by_rule": grad_rule,
        "grad_direct": grad_direct,
        "matches_direct": bool(matches),
    }


def chain_rule_composition(
    f_vec: sp.Matrix,
    f_vars: Sequence[sp.Symbol],
    g_vec: sp.Matrix,
    g_vars: Sequence[sp.Symbol],
) -> Dict[str, Any]:
    """Quy tắc chuỗi (3.13): grad_x g(f(x)) = grad_x f(x) * grad_f g(f), kèm đối chiếu trực tiếp."""
    if len(f_vec) != len(g_vars):
        raise ValueError(f"Số thành phần của f ({len(f_vec)}) phải bằng số biến của g ({len(g_vars)}).")
    df_dx = vector_derivative_doc(f_vec, f_vars)
    dg_df = vector_derivative_doc(g_vec, g_vars)
    subs_map = {g_vars[k]: f_vec[k] for k in range(len(g_vars))}
    dg_df_sub = sp.simplify(dg_df.subs(subs_map))
    grad_chain = sp.simplify(df_dx * dg_df_sub)

    composed = sp.Matrix([sp.simplify(g_vec[j].subs(subs_map)) for j in range(len(g_vec))])
    grad_direct = sp.simplify(vector_derivative_doc(composed, f_vars))
    matches = sp.simplify(grad_chain - grad_direct) == sp.zeros(len(f_vars), len(g_vec))
    return {
        "df_dx": df_dx,
        "dg_df": dg_df,
        "composed": composed,
        "grad_by_chain": grad_chain,
        "grad_direct": grad_direct,
        "matches_direct": bool(matches),
    }


# ---------------------------------------------------------------------------
# 3.6 - 3.7 Bảng công thức đạo hàm ma trận/véc tơ & Numerical Gradient
# ---------------------------------------------------------------------------
def numerical_gradient_1d(f: Callable[[float], float], x_val: float, delta: float = 1e-6) -> float:
    """Xấp xỉ đạo hàm 1 biến bằng sai phân trung tâm O(delta^2)."""
    return float((f(x_val + delta) - f(x_val - delta)) / (2.0 * delta))


def numerical_gradient_nd(
    f: Callable[[np.ndarray], float], x_vec: ArrayLike, delta: float = 1e-6
) -> np.ndarray:
    """Xấp xỉ gradient hàm vô hướng nhiều biến f: R^n -> R bằng sai phân trung tâm."""
    x = np.asarray(x_vec, dtype=float).ravel()
    g = np.zeros_like(x)
    for i in range(x.size):
        ei = np.zeros_like(x)
        ei[i] = delta
        g[i] = (float(f(x + ei)) - float(f(x - ei))) / (2.0 * delta)
    return g


def numerical_gradient_matrix(
    f: Callable[[np.ndarray], float], X_mat: ArrayLike, delta: float = 1e-6
) -> np.ndarray:
    """Xấp xỉ gradient hàm vô hướng biến ma trận f: R^{m×n} -> R bằng sai phân trung tâm."""
    X = np.asarray(X_mat, dtype=float)
    G = np.zeros_like(X)
    m, n = X.shape
    for i in range(m):
        for j in range(n):
            E = np.zeros_like(X)
            E[i, j] = delta
            G[i, j] = (float(f(X + E)) - float(f(X - E))) / (2.0 * delta)
    return G


def common_matrix_gradient(name: str, **kw: ArrayLike) -> np.ndarray:
    """Tính gradient giải tích cho 11 dạng hàm véc tơ / ma trận phổ biến (Mục 3.6)."""
    if name == "a^T x":
        return np.asarray(kw["a"], dtype=float).ravel()
    if name == "A x":
        return np.asarray(kw["A"], dtype=float).T
    if name == "x^T A x":
        A = np.asarray(kw["A"], dtype=float)
        x = np.asarray(kw["x"], dtype=float).ravel()
        return (A + A.T) @ x
    if name == "||Ax - b||_2^2":
        A = np.asarray(kw["A"], dtype=float)
        b = np.asarray(kw["b"], dtype=float).ravel()
        x = np.asarray(kw["x"], dtype=float).ravel()
        return 2.0 * A.T @ (A @ x - b)
    if name == "a^T x x^T b":
        a = np.asarray(kw["a"], dtype=float).ravel()
        b = np.asarray(kw["b"], dtype=float).ravel()
        x = np.asarray(kw["x"], dtype=float).ravel()
        return (np.outer(a, b) + np.outer(b, a)) @ x
    if name == "trace(A X)":
        return np.asarray(kw["A"], dtype=float).T
    if name == "a^T X b":
        a = np.asarray(kw["a"], dtype=float).ravel()
        b = np.asarray(kw["b"], dtype=float).ravel()
        return np.outer(a, b)
    if name == "||X||_F^2":
        return 2.0 * np.asarray(kw["X"], dtype=float)
    if name == "trace(X^T A X)":
        A = np.asarray(kw["A"], dtype=float)
        X = np.asarray(kw["X"], dtype=float)
        return (A + A.T) @ X
    if name == "det(X)":
        X = np.asarray(kw["X"], dtype=float)
        return float(np.linalg.det(X)) * np.linalg.inv(X).T
    if name == "||AX - B||_F^2":
        A = np.asarray(kw["A"], dtype=float)
        B = np.asarray(kw["B"], dtype=float)
        X = np.asarray(kw["X"], dtype=float)
        return 2.0 * A.T @ (A @ X - B)
    raise ValueError(f"Chưa hỗ trợ dạng hàm: {name}")


def verify_common_gradient(name: str, delta: float = 1e-6, **kw: ArrayLike) -> Dict[str, Any]:
    """Tính đồng thời gradient giải tích & numerical gradient và trả về sai số tối đa."""
    grad_ana = common_matrix_gradient(name, **kw)
    grad_num: Optional[np.ndarray] = None

    if name == "a^T x":
        a = np.asarray(kw["a"], dtype=float).ravel()
        x = np.asarray(kw["x"], dtype=float).ravel()
        grad_num = numerical_gradient_nd(lambda v: float(np.dot(a, v)), x, delta)
    elif name == "x^T A x":
        A = np.asarray(kw["A"], dtype=float)
        x = np.asarray(kw["x"], dtype=float).ravel()
        grad_num = numerical_gradient_nd(lambda v: float(v @ A @ v), x, delta)
    elif name == "||Ax - b||_2^2":
        A = np.asarray(kw["A"], dtype=float)
        b = np.asarray(kw["b"], dtype=float).ravel()
        x = np.asarray(kw["x"], dtype=float).ravel()
        grad_num = numerical_gradient_nd(lambda v: float(np.sum((A @ v - b) ** 2)), x, delta)
    elif name == "a^T x x^T b":
        a = np.asarray(kw["a"], dtype=float).ravel()
        b = np.asarray(kw["b"], dtype=float).ravel()
        x = np.asarray(kw["x"], dtype=float).ravel()
        grad_num = numerical_gradient_nd(lambda v: float(np.dot(a, v) * np.dot(v, b)), x, delta)
    elif name == "trace(A X)":
        A = np.asarray(kw["A"], dtype=float)
        X = np.asarray(kw["X"], dtype=float)
        grad_num = numerical_gradient_matrix(lambda M: float(np.trace(A @ M)), X, delta)
    elif name == "a^T X b":
        a = np.asarray(kw["a"], dtype=float).ravel()
        b = np.asarray(kw["b"], dtype=float).ravel()
        X = np.asarray(kw["X"], dtype=float)
        grad_num = numerical_gradient_matrix(lambda M: float(a @ M @ b), X, delta)
    elif name == "||X||_F^2":
        X = np.asarray(kw["X"], dtype=float)
        grad_num = numerical_gradient_matrix(lambda M: float(np.sum(M * M)), X, delta)
    elif name == "trace(X^T A X)":
        A = np.asarray(kw["A"], dtype=float)
        X = np.asarray(kw["X"], dtype=float)
        grad_num = numerical_gradient_matrix(lambda M: float(np.trace(M.T @ A @ M)), X, delta)
    elif name == "det(X)":
        X = np.asarray(kw["X"], dtype=float)
        grad_num = numerical_gradient_matrix(lambda M: float(np.linalg.det(M)), X, delta)
    elif name == "||AX - B||_F^2":
        A = np.asarray(kw["A"], dtype=float)
        B = np.asarray(kw["B"], dtype=float)
        X = np.asarray(kw["X"], dtype=float)
        grad_num = numerical_gradient_matrix(lambda M: float(np.sum((A @ M - B) ** 2)), X, delta)

    max_err = float(np.max(np.abs(grad_ana - grad_num))) if grad_num is not None else None
    return {
        "name": name,
        "grad_analytic": grad_ana,
        "grad_numeric": grad_num,
        "max_abs_error": max_err,
    }
