import numpy as np
import sympy as sp


def demo_khai_niem_chuong_3():
    x, y, z = sp.symbols("x y z", real=True)
    f1, f2, f3 = sp.symbols("f1 f2 f3", real=True)

    # 1. Khai triển Maclaurin (t = 0) & xấp xỉ hàm 1 biến
    f_1d = sp.sin(x)
    maclaurin_n3 = sum(
        (sp.diff(f_1d, x, k).subs(x, 0) / sp.factorial(k)) * x**k for k in range(4)
    )
    print("1. Maclaurin cấp 3 của sin(x):", sp.simplify(maclaurin_n3))
    print("   Giá trị tại x = 0.5 | Thực:", np.sin(0.5), "| Xấp xỉ:", float(maclaurin_n3.subs(x, 0.5)))

    # 2. Đạo hàm riêng, Gradient, Hessian & Điểm dừng / Cực trị
    f_2d = x**2 - 2 * x * y + 2 * y**2
    grad_2d = sp.Matrix([sp.diff(f_2d, x), sp.diff(f_2d, y)])
    hess_2d = sp.hessian(f_2d, (x, y))
    pts = sp.solve(grad_2d, (x, y), dict=True)
    print("\n2. Gradient:", grad_2d.T)
    print("   Hessian:\n", hess_2d)
    print("   Điểm dừng:", pts)

    # 3. Đạo hàm hàm véc tơ (quy ước m x n: hàng là biến vào, cột là hàm ra)
    f_vec = sp.Matrix([x + y, x * y, x - y])  # R^2 -> R^3
    jac_doc = sp.Matrix(
        [[sp.diff(f_vec[j], v) for j in range(len(f_vec))] for v in (x, y)]
    )
    print("\n3. Đạo hàm hàm véc tơ (R^2 -> R^3):\n", jac_doc)

    # 4. Quy tắc tích f(x)^T g(x) & Quy tắc chuỗi g(f(x))
    f_p = sp.Matrix([x, x + y, y])
    g_p = sp.Matrix([x, x - y, y])
    df_p = sp.Matrix([[sp.diff(f_p[j], v) for j in range(3)] for v in (x, y)])
    dg_p = sp.Matrix([[sp.diff(g_p[j], v) for j in range(3)] for v in (x, y)])
    prod_rule = sp.simplify(df_p * g_p + dg_p * f_p)
    print("\n4a. Quy tắc tích grad(f^T g):", prod_rule.T)

    f_c = sp.Matrix([y, z, x])
    g_c = sp.Matrix([f1 + f3, f2 - f3])
    df_c = sp.Matrix([[sp.diff(f_c[j], v) for j in range(3)] for v in (x, y, z)])
    dg_c = sp.Matrix([[sp.diff(g_c[j], u) for j in range(2)] for u in (f1, f2, f3)])
    chain_rule = sp.simplify(df_c * dg_c)
    print("4b. Quy tắc chuỗi grad_x g(f(x)):\n", chain_rule)

    # 5. Hàm ma trận/véc tơ thường gặp & Numerical Gradient (sai phân trung tâm)
    A = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    b = np.array([4.0, 1.0, 2.0])
    x0 = np.array([1.0, -1.0])

    grad_analytic = 2.0 * A.T @ (A @ x0 - b)
    loss_fn = lambda v: float(np.sum((A @ v - b) ** 2))
    delta = 1e-6
    grad_num = np.array(
        [
            (loss_fn(x0 + np.eye(len(x0))[i] * delta) - loss_fn(x0 - np.eye(len(x0))[i] * delta))
            / (2.0 * delta)
            for i in range(len(x0))
        ]
    )
    print("\n5. Gradient ||Ax - b||_2^2 giải tích:", grad_analytic)
    print("   Numerical gradient                :", grad_num)


if __name__ == "__main__":
    demo_khai_niem_chuong_3()
