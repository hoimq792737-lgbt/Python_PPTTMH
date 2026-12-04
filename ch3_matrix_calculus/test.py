import numpy as np
import sympy as sp


# ==============================================================================
# 3.1 XẤP XỈ HÀM SỐ MỘT BIẾN SỐ
# ==============================================================================
def dao_ham_cap_cao_1d(expr, var, n):
    """Tính đạo hàm cấp n của hàm 1 biến f(x)."""
    return sp.simplify(sp.diff(expr, var, n))


def khai_trien_taylor_1d(expr, var, t0, n, include_remainder=False):
    """
    Khai triển Taylor của f(x) tại t0 đến cấp n (công thức 3.1; t0=0 là Maclaurin 3.2).
    Phần dư cấp n: R_n(x) = f^(n+1)(c) / (n+1)! * (x - t0)^(n+1).
    """
    poly = sum(
        (sp.diff(expr, var, k).subs(var, t0) / sp.factorial(k)) * (var - t0) ** k
        for k in range(n + 1)
    )
    poly = sp.simplify(poly)
    if not include_remainder:
        return poly

    c = sp.Symbol("c", real=True)
    rem = (sp.diff(expr, var, n + 1).subs(var, c) / sp.factorial(n + 1)) * (
        var - t0
    ) ** (n + 1)
    return poly, sp.simplify(rem)


# ==============================================================================
# 3.2 & 3.3.1 HÀM NHIỀU BIẾN, ĐẠO HÀM RIÊNG, HESSIAN & CỰC TRỊ
# ==============================================================================
def dao_ham_rieng_va_hessian(expr, vars_list):
    """
    Trả về:
    - grad: ma trận cột (n x 1) đạo hàm bậc nhất (3.6)
    - hess: ma trận Hessian (n x n) đạo hàm bậc hai (3.7)
    """
    grad = sp.Matrix([sp.diff(expr, v) for v in vars_list])
    hess = sp.hessian(expr, vars_list)
    return grad, hess


def cuc_tri_ham_nhieu_bien(expr, vars_list):
    """Tìm điểm dừng và xét điều kiện đủ của cực trị qua ma trận Hessian."""
    grad, hess = dao_ham_rieng_va_hessian(expr, vars_list)
    pts = sp.solve(grad, vars_list, dict=True)
    ket_qua = []

    for pt in pts:
        H_pt = hess.subs(pt)
        eigvals = H_pt.eigenvals()
        if all(ev.is_real and ev > 0 for ev in eigvals):
            loai = "Cực tiểu"
        elif all(ev.is_real and ev < 0 for ev in eigvals):
            loai = "Cực đại"
        elif any(ev.is_real and ev > 0 for ev in eigvals) and any(
            ev.is_real and ev < 0 for ev in eigvals
        ):
            loai = "Không đạt cực trị / Điểm yên ngựa"
        else:
            loai = "Chưa kết luận chắc chắn"

        ket_qua.append({"diem_dung": pt, "hessian": H_pt, "loai": loai})

    return grad, hess, ket_qua


# ==============================================================================
# 3.3.2, 3.4 & 3.5 HÀM BIẾN MA TRẬN, HÀM VÉC TƠ, QUY TẮC TÍCH & CHUỖI
# ==============================================================================
def dao_ham_ham_vector(f_vec, vars_list):
    """
    Ma trận đạo hàm của f: R^m -> R^n theo quy ước (3.10): kích thước (m x n),
    cột j là gradient của thành phần f_j theo các biến đầu vào.
    """
    return sp.Matrix(
        [
            [sp.diff(f_vec[j], vars_list[i]) for j in range(len(f_vec))]
            for i in range(len(vars_list))
        ]
    )


def quy_tac_tich_vector(f_vec, g_vec, vars_list):
    """
    Công thức (3.11): grad(f(x)^T * g(x)) = grad(f(x)) * g(x) + grad(g(x)) * f(x).
    """
    df = dao_ham_ham_vector(f_vec, vars_list)
    dg = dao_ham_ham_vector(g_vec, vars_list)
    return sp.simplify(df * g_vec + dg * f_vec)


def quy_tac_chuoi(f_vec, f_vars, g_vec, g_vars):
    """
    Công thức (3.13): grad_x g(f(x)) = grad_x f(x) * grad_f g(f).
    """
    df_dx = dao_ham_ham_vector(f_vec, f_vars)
    dg_df = dao_ham_ham_vector(g_vec, g_vars)
    return sp.simplify(df_dx * dg_df)


# ==============================================================================
# 3.6 BẢNG ĐẠO HÀM CÁC HÀM VÉC TƠ & MA TRẬN THƯỜNG GẶP
# ==============================================================================
def dao_ham_thuong_gap(name, **kw):
    """
    Tính đạo hàm các dạng hàm phổ biến trong mục 3.6:
    - 'a^T x': truyền a -> trả về a
    - 'A x': truyền A -> trả về A.T
    - 'x^T A x': truyền A, x -> trả về (A + A.T) @ x
    - '||Ax - b||_2^2': truyền A, b, x -> trả về 2 * A.T @ (A @ x - b)
    - 'a^T x x^T b': truyền a, b, x -> trả về (np.outer(a, b) + np.outer(b, a)) @ x
    - 'trace(A X)': truyền A -> trả về A.T
    - 'a^T X b': truyền a, b -> trả về np.outer(a, b)
    - '||X||_F^2': truyền X -> trả về 2 * X
    - 'trace(X^T A X)': truyền A, X -> trả về (A + A.T) @ X
    - 'det(X)': truyền X (khả nghịch) -> trả về np.linalg.det(X) * np.linalg.inv(X).T
    - '||AX - B||_F^2': truyền A, B, X -> trả về 2 * A.T @ (A @ X - B)
    """
    if name == "a^T x":
        return np.asarray(kw["a"], dtype=float)
    if name == "A x":
        return np.asarray(kw["A"], dtype=float).T
    if name == "x^T A x":
        A = np.asarray(kw["A"], dtype=float)
        x = np.asarray(kw["x"], dtype=float)
        return (A + A.T) @ x
    if name == "||Ax - b||_2^2":
        A = np.asarray(kw["A"], dtype=float)
        b = np.asarray(kw["b"], dtype=float)
        x = np.asarray(kw["x"], dtype=float)
        return 2.0 * A.T @ (A @ x - b)
    if name == "a^T x x^T b":
        a = np.asarray(kw["a"], dtype=float)
        b = np.asarray(kw["b"], dtype=float)
        x = np.asarray(kw["x"], dtype=float)
        return (np.outer(a, b) + np.outer(b, a)) @ x
    if name == "trace(A X)":
        return np.asarray(kw["A"], dtype=float).T
    if name == "a^T X b":
        a = np.asarray(kw["a"], dtype=float)
        b = np.asarray(kw["b"], dtype=float)
        return np.outer(a, b)
    if name == "||X||_F^2":
        return 2.0 * np.asarray(kw["X"], dtype=float)
    if name == "trace(X^T A X)":
        A = np.asarray(kw["A"], dtype=float)
        X = np.asarray(kw["X"], dtype=float)
        return (A + A.T) @ X
    if name == "det(X)":
        X = np.asarray(kw["X"], dtype=float)
        return np.linalg.det(X) * np.linalg.inv(X).T
    if name == "||AX - B||_F^2":
        A = np.asarray(kw["A"], dtype=float)
        B = np.asarray(kw["B"], dtype=float)
        X = np.asarray(kw["X"], dtype=float)
        return 2.0 * A.T @ (A @ X - B)
    raise ValueError(f"Chưa hỗ trợ dạng hàm: {name}")


# ==============================================================================
# 3.7 KIỂM TRA ĐẠO HÀM BẰNG NUMERICAL GRADIENT
# ==============================================================================
def numerical_grad_1d(f, x_val, delta=1e-6):
    """Xấp xỉ đạo hàm 1 biến theo (3.18), sai số O(delta^2)."""
    return (f(x_val + delta) - f(x_val - delta)) / (2.0 * delta)


def numerical_grad_nd(f, x_vec, delta=1e-6):
    """Xấp xỉ gradient của hàm vô hướng nhiều biến f: R^n -> R theo từng biến."""
    x = np.asarray(x_vec, dtype=float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        ei = np.zeros_like(x)
        ei[i] = delta
        g[i] = (f(x + ei) - f(x - ei)) / (2.0 * delta)
    return g


# ==============================================================================
# CHẠY THỬ NHANH
# ==============================================================================
if __name__ == "__main__":
    x, y, z = sp.symbols("x y z", real=True)
    f1, f2, f3 = sp.symbols("f1 f2 f3", real=True)

    # 3.1 Maclaurin e^x cấp 4
    p_exp = khai_trien_taylor_1d(sp.exp(x), x, t0=0, n=4)
    print("3.1 Maclaurin e^x (n=4):", p_exp)

    # 3.2 - 3.3.1 Gradient, Hessian & Cực trị
    grad_s, hess_s, ct = cuc_tri_ham_nhieu_bien(x**2 - 2 * x * y + 2 * y**2, [x, y])
    print("3.2 Gradient:", grad_s.T, "| Cực trị:", ct)

    # 3.4 - 3.5 Đạo hàm véc tơ, quy tắc tích & chuỗi
    f_v = sp.Matrix([x, x + y, y])
    g_v = sp.Matrix([x, x - y, y])
    print("3.5.1 Quy tắc tích:", quy_tac_tich_vector(f_v, g_v, [x, y]).T)

    f_c = sp.Matrix([y, z, x])
    g_c = sp.Matrix([f1 + f3, f2 - f3])
    print("3.5.2 Quy tắc chuỗi:\n", quy_tac_chuoi(f_c, [x, y, z], g_c, [f1, f2, f3]))

    # 3.6 & 3.7 Công thức ma trận + kiểm tra số
    A = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    b = np.array([4.0, 1.0, 2.0])
    x0 = np.array([1.0, -1.0])
    g_ana = dao_ham_thuong_gap("||Ax - b||_2^2", A=A, b=b, x=x0)
    g_num = numerical_grad_nd(lambda v: float(np.sum((A @ v - b) ** 2)), x0)
    print("3.6/3.7 Sai số kiểm tra ||Ax - b||_2^2:", np.max(np.abs(g_ana - g_num)))