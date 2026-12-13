import numpy as np
import sympy as sp


def numerical_gradient_nd(f_scalar, x_vec, delta=1e-6):
    """Kiểm tra gradient bằng phương pháp sai phân trung tâm."""
    x = np.asarray(x_vec, dtype=float)
    grad = np.zeros_like(x)
    for i in range(len(x)):
        ei = np.zeros_like(x)
        ei[i] = delta
        grad[i] = (f_scalar(x + ei) - f_scalar(x - ei)) / (2.0 * delta)
    return grad


def doc_vector_deriv(vec_expr, vars_list):
    """Ma trận đạo hàm (m x n) theo quy ước (3.10): hàng = biến vào, cột = hàm ra."""
    return sp.Matrix(
        [
            [sp.diff(vec_expr[j], vars_list[i]) for j in range(len(vec_expr))]
            for i in range(len(vars_list))
        ]
    )


def solve_all():
    # ------------------------------------------------------------------
    # 1. f(x1, x2) = x1^2 - 2*x1*x2 + 2*x2^2: Gradient, Hessian & Số
    # ------------------------------------------------------------------
    print("=== 1. GRADIENT, HESSIAN & KIỂM TRA SỐ ===")
    x1, x2 = sp.symbols("x1 x2", real=True)
    f1_sym = x1**2 - 2 * x1 * x2 + 2 * x2**2

    grad_sym = sp.Matrix([sp.diff(f1_sym, x1), sp.diff(f1_sym, x2)])
    hess_sym = sp.hessian(f1_sym, (x1, x2))

    print("Gradient f(x1, x2):")
    sp.pprint(grad_sym)
    print("Hessian f(x1, x2):")
    sp.pprint(hess_sym)

    f1_num = lambda v: float(v[0] ** 2 - 2 * v[0] * v[1] + 2 * v[1] ** 2)
    grad_fn = sp.lambdify((x1, x2), grad_sym, "numpy")
    x_pt = np.array([1.5, -2.0])

    g_ana = np.array(grad_fn(x_pt[0], x_pt[1]), dtype=float).reshape(-1)
    g_num = numerical_gradient_nd(f1_num, x_pt)
    print(f"Tại x = {x_pt} | Giải tích: {g_ana} | Số: {g_num}")
    print("Sai số tuyệt đối:", np.max(np.abs(g_ana - g_num)))

    # ------------------------------------------------------------------
    # 2. Quy tắc chuỗi: f(x,y,z) = (y,z,x)^T và g(x,y,z) = (x+z, y-z)^T
    # ------------------------------------------------------------------
    print("\n=== 2. QUY TẮC CHUỖI g(f(x)) ===")
    x, y, z = sp.symbols("x y z", real=True)
    f1, f2, f3 = sp.symbols("f1 f2 f3", real=True)

    f_vec = sp.Matrix([y, z, x])
    g_vec = sp.Matrix([f1 + f3, f2 - f3])

    df_dx = doc_vector_deriv(f_vec, [x, y, z])
    dg_df = doc_vector_deriv(g_vec, [f1, f2, f3])
    grad_gf_chain = sp.simplify(df_dx * dg_df)

    # Tính trực tiếp: g(f(x,y,z)) = (y + x, z - x)^T
    g_direct_expr = sp.Matrix([y + x, z - x])
    grad_gf_direct = doc_vector_deriv(g_direct_expr, [x, y, z])

    print("nabla_x g(f(x)) theo quy tắc chuỗi:")
    sp.pprint(grad_gf_chain)
    print("nabla_x g(f(x)) tính trực tiếp:")
    sp.pprint(grad_gf_direct)

    # ------------------------------------------------------------------
    # 3. Quy tắc tích cho f(x)^T * g(x) với f, g là hàm véc tơ
    # ------------------------------------------------------------------
    print("\n=== 3. QUY TẮC TÍCH f(x)^T * g(x) ===")
    f_p = sp.Matrix([x1, x1 + x2, x2])
    g_p = sp.Matrix([x1, x1 - x2, x2])

    df_p = doc_vector_deriv(f_p, [x1, x2])
    dg_p = doc_vector_deriv(g_p, [x1, x2])

    grad_prod_rule = sp.simplify(df_p * g_p + dg_p * f_p)
    scalar_fg = sp.simplify((f_p.T * g_p)[0, 0])
    grad_prod_direct = sp.Matrix([sp.diff(scalar_fg, x1), sp.diff(scalar_fg, x2)])

    print("f(x)^T * g(x) =", scalar_fg)
    print("Theo quy tắc tích (df*g + dg*f):")
    sp.pprint(grad_prod_rule)
    print("Tính trực tiếp:")
    sp.pprint(grad_prod_direct)

    # ------------------------------------------------------------------
    # 4. nabla ||Ax - b||_2^2 = 2 A^T (Ax - b) và nabla ||X||_F^2 = 2 X
    # ------------------------------------------------------------------
    print("\n=== 4. GRADIENT CHUẨN L2 VÀ CHUẨN FROBENIUS ===")
    A = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    b = np.array([4.0, 1.0, 2.0])
    w = np.array([1.0, -1.0])

    grad_l2_ana = 2.0 * A.T @ (A @ w - b)
    grad_l2_num = numerical_gradient_nd(lambda v: float(np.sum((A @ v - b) ** 2)), w)
    print("||Ax - b||_2^2 | Công thức 2A^T(Ax - b):", grad_l2_ana)
    print("||Ax - b||_2^2 | Numerical gradient     :", grad_l2_num)

    X = np.array([[1.0, -2.0, 3.0], [0.5, 4.0, -1.0]])
    grad_fro_ana = 2.0 * X
    print("\n||X||_F^2 | Công thức 2X:\n", grad_fro_ana)


if __name__ == "__main__":
    solve_all()