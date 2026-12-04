import numpy as np
import sympy as sp


def taylor_1d(expr, var, t0=0, n=3):
    """Khai triển Taylor/Maclaurin cấp n của hàm 1 biến tại t0."""
    return sp.simplify(
        sum(
            (sp.diff(expr, var, k).subs(var, t0) / sp.factorial(k)) * (var - t0) ** k
            for k in range(n + 1)
        )
    )


def grad_hessian_cuc_tri(expr, vars_list):
    """Tính Gradient, Hessian, tìm điểm dừng và xét cực trị."""
    grad = sp.Matrix([sp.diff(expr, v) for v in vars_list])
    hess = sp.hessian(expr, vars_list)
    pts = sp.solve(grad, vars_list, dict=True)
    return grad, hess, pts


def jac_doc(vec_expr, vars_list):
    """Đạo hàm hàm véc tơ R^m -> R^n (kích thước m x n theo tài liệu)."""
    return sp.Matrix(
        [
            [sp.diff(vec_expr[j], vars_list[i]) for j in range(len(vec_expr))]
            for i in range(len(vars_list))
        ]
    )


def numerical_grad(f_scalar, x_vec, delta=1e-6):
    """Kiểm tra gradient bằng sai phân trung tâm."""
    x = np.asarray(x_vec, dtype=float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        ei = np.zeros_like(x)
        ei[i] = delta
        g[i] = (f_scalar(x + ei) - f_scalar(x - ei)) / (2.0 * delta)
    return g


if __name__ == "__main__":
    x, y, z = sp.symbols("x y z", real=True)
    f1, f2, f3 = sp.symbols("f1 f2 f3", real=True)

    # 1. Maclaurin cấp 4 của e^x
    print("Maclaurin e^x (n=4):", taylor_1d(sp.exp(x), x, t0=0, n=4))

    # 2. Gradient & Hessian của x^2 - 2xy + 2y^2
    g2, h2, pts2 = grad_hessian_cuc_tri(x**2 - 2 * x * y + 2 * y**2, [x, y])
    print("Gradient:", g2.T, "| Hessian:", h2.tolist(), "| Điểm dừng:", pts2)

    # 3. Quy tắc chuỗi cho g(f(x, y, z))
    f_vec = sp.Matrix([y, z, x])
    g_vec = sp.Matrix([f1 + f3, f2 - f3])
    chain_res = sp.simplify(jac_doc(f_vec, [x, y, z]) * jac_doc(g_vec, [f1, f2, f3]))
    print("Quy tắc chuỗi:\n", chain_res)

    # 4. Gradient ||Ax - b||_2^2 = 2 A^T (Ax - b) và kiểm tra số
    A = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    b = np.array([4.0, 1.0, 2.0])
    w = np.array([1.0, -1.0])
    g_ana = 2.0 * A.T @ (A @ w - b)
    g_num = numerical_grad(lambda v: float(np.sum((A @ v - b) ** 2)), w)
    print("||Ax - b||_2^2 giải tích:", g_ana, "| số:", g_num)