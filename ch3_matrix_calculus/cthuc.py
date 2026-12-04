import numpy as np
import sympy as sp


# ==============================================================================
# 1. KHAI TRIỂN TAYLOR, MACLAURIN & XẤP XỈ HÀM 1 BIẾN (MỤC 3.1)
# ==============================================================================
def taylor_expansion(expr, var, point, order):
    """Khai triển Taylor của expr quanh `point` đến cấp `order` (bỏ phần dư)."""
    poly = sp.Integer(0)
    for k in range(order + 1):
        deriv_k = sp.diff(expr, var, k).subs(var, point)
        poly += (deriv_k / sp.factorial(k)) * (var - point) ** k
    return sp.simplify(poly)


# ==============================================================================
# 2. ĐẠO HÀM RIÊNG, ĐIỂM DỪNG, HESSIAN & CỰC TRỊ HÀM NHIỀU BIẾN (MỤC 3.2 - 3.3.1)
# ==============================================================================
def analyze_scalar_function(expr, vars_list):
    """Tính Gradient, Hessian, tìm điểm dừng và phân loại cực trị."""
    grad = sp.Matrix([sp.diff(expr, v) for v in vars_list])
    hess = sp.hessian(expr, vars_list)
    stationary_pts = sp.solve(grad, vars_list, dict=True)

    print("=== PHÂN TÍCH HÀM SỐ VÔ HƯỚNG ===")
    print("Hàm số:", expr)
    print("Gradient:", grad.T)
    print("Ma trận Hessian:")
    sp.pprint(hess)
    print("Các điểm dừng:", stationary_pts)

    for pt in stationary_pts:
        H_at_pt = hess.subs(pt)
        eigenvals = H_at_pt.eigenvals()
        print(f"  - Tại {pt}: Hessian = {H_at_pt.tolist()}, Trị riêng = {eigenvals}")

        if all(ev.is_real and ev > 0 for ev in eigenvals):
            print("    => Cực tiểu địa phương (Hessian xác định dương).")
        elif all(ev.is_real and ev < 0 for ev in eigenvals):
            print("    => Cực đại địa phương (Hessian xác định âm).")
        elif any(ev.is_real and ev > 0 for ev in eigenvals) and any(
            ev.is_real and ev < 0 for ev in eigenvals
        ):
            print("    => Không đạt cực trị / Điểm yên ngựa.")
        else:
            print("    => Chưa kết luận chắc chắn.")


# ==============================================================================
# 3. ĐẠO HÀM HÀM GIÁ TRỊ VÉC TƠ & QUY TẮC CHUỖI (MỤC 3.4 - 3.5)
# ==============================================================================
def vector_derivative_doc(f_vec, vars_list):
    """
    Ma trận đạo hàm cho hàm f: R^m -> R^n theo quy ước (3.10) của tài liệu:
    kích thước (m x n), cột j là đạo hàm riêng của f_j theo từng biến x_i.
    """
    return sp.Matrix(
        [
            [sp.diff(f_vec[j], vars_list[i]) for j in range(len(f_vec))]
            for i in range(len(vars_list))
        ]
    )


def chain_rule_composition(f_map, f_vars, g_map, g_vars):
    """Tính đạo hàm hàm hợp u(x) = g(f(x)) theo quy tắc chuỗi (3.13)."""
    df_dx = vector_derivative_doc(f_map, f_vars)
    dg_df = vector_derivative_doc(g_map, g_vars)
    return sp.simplify(df_dx * dg_df)


# ==============================================================================
# 4. CÁC CÔNG THỨC ĐẠO HÀM MA TRẬN / VÉC TƠ THƯỜNG GẶP (MỤC 3.6)
# ==============================================================================
def get_common_gradients(A_val, b_val=None, B_val=None):
    """Trả về dictionary các hàm tính gradient phổ biến theo bảng mục 3.6."""
    A = np.asarray(A_val, dtype=float)
    grads = {}

    if A.ndim == 2 and A.shape[0] == A.shape[1]:
        # f(x) = x^T A x => (A + A^T) x
        grads["x^T A x"] = lambda x: (A + A.T) @ np.asarray(x, dtype=float)
        # f(X) = trace(X^T A X) => (A + A^T) X
        grads["trace(X^T A X)"] = lambda X: (A + A.T) @ np.asarray(X, dtype=float)

    if b_val is not None:
        b = np.asarray(b_val, dtype=float)
        # f(x) = ||A x - b||_2^2 => 2 A^T (A x - b)
        grads["||Ax - b||_2^2"] = lambda x: 2.0 * A.T @ (A @ np.asarray(x, dtype=float) - b)

    if B_val is not None:
        B = np.asarray(B_val, dtype=float)
        # f(X) = ||A X - B||_F^2 => 2 A^T (A X - B)
        grads["||AX - B||_F^2"] = lambda X: 2.0 * A.T @ (A @ np.asarray(X, dtype=float) - B)

    return grads


# ==============================================================================
# 5. NUMERICAL GRADIENT ĐỂ KIỂM TRA ĐẠO HÀM (MỤC 3.7)
# ==============================================================================
def numerical_gradient_1d(f, x_val, delta=1e-6):
    """Xấp xỉ đạo hàm hàm 1 biến (công thức 3.18, sai số O(delta^2))."""
    return (f(x_val + delta) - f(x_val - delta)) / (2.0 * delta)


def numerical_gradient_nd(f, x_vec, delta=1e-6):
    """Xấp xỉ gradient của hàm vô hướng nhiều biến f: R^n -> R (mục 3.7.2b)."""
    x_arr = np.asarray(x_vec, dtype=float)
    grad = np.zeros_like(x_arr)
    for i in range(len(x_arr)):
        e_i = np.zeros_like(x_arr)
        e_i[i] = delta
        grad[i] = (f(x_arr + e_i) - f(x_arr - e_i)) / (2.0 * delta)
    return grad


# ==============================================================================
# CHẠY THỬ CÁC VÍ DỤ TRONG CHƯƠNG 3
# ==============================================================================
if __name__ == "__main__":
    # 1. Taylor / Maclaurin
    x, y, z = sp.symbols("x y z", real=True)
    u, v, w = sp.symbols("u v w", real=True)
    poly_exp = taylor_expansion(sp.exp(x), x, point=0, order=4)
    print("Maclaurin cấp 4 của e^x:", poly_exp, "| xấp xỉ e:", float(poly_exp.subs(x, 1)))

    # 2. Cực trị hàm nhiều biến (VD7)
    x1, x2 = sp.symbols("x1 x2", real=True)
    analyze_scalar_function(x1**2 - 2 * x1 * x2 + 2 * x2**2, [x1, x2])

    # 3. Đạo hàm hàm véc tơ (VD9) & Quy tắc chuỗi (VD11)
    f_vec = sp.Matrix([x + y, x * y, x - y])
    print("\nĐạo hàm hàm véc tơ (VD9):")
    sp.pprint(vector_derivative_doc(f_vec, [x, y]))

    f_map = sp.Matrix([y, z, x])
    g_map = sp.Matrix([u + w, v - w])
    print("\nQuy tắc chuỗi g(f(x,y,z)) (VD11):")
    sp.pprint(chain_rule_composition(f_map, [x, y, z], g_map, [u, v, w]))

    # 4 & 5. Công thức ma trận/véc tơ + Kiểm tra numerical gradient
    A_ex = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    b_ex = np.array([4.0, 1.0, 2.0])
    x_ex = np.array([1.0, -1.0])

    grad_fns = get_common_gradients(A_ex, b_val=b_ex)
    g_ana = grad_fns["||Ax - b||_2^2"](x_ex)
    g_num = numerical_gradient_nd(lambda vec: float(np.sum((A_ex @ vec - b_ex) ** 2)), x_ex)

    print("\nGradient giải tích ||Ax - b||_2^2:", g_ana)
    print("Numerical gradient                 :", g_num)
    print("Sai số kiểm tra                    :", np.max(np.abs(g_ana - g_num)))