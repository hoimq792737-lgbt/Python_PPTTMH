import sympy as sp

x, y = sp.symbols("x y", real=True)
f = x**3 - 3 * x * y + y**3

# 1. Gradient và ma trận Hessian
grad_f = sp.Matrix([sp.diff(f, x), sp.diff(f, y)])
hess_f = sp.hessian(f, (x, y))

print("Gradient f(x, y):")
sp.pprint(grad_f)
print("\nHessian f(x, y):")
sp.pprint(hess_f)

# 2. Tìm điểm dừng và xét cực trị bằng Delta = A*C - B^2
stationary_pts = sp.solve(grad_f, (x, y), dict=True)
print("\nCác điểm dừng:", stationary_pts)

for pt in stationary_pts:
    A = hess_f[0, 0].subs(pt)
    B = hess_f[0, 1].subs(pt)
    C = hess_f[1, 1].subs(pt)
    delta = sp.simplify(A * C - B**2)

    if delta < 0:
        ket_luan = "Không đạt cực trị (điểm yên ngựa)"
    elif delta > 0 and A > 0:
        ket_luan = f"Đạt cực tiểu, f_min = {f.subs(pt)}"
    elif delta > 0 and A < 0:
        ket_luan = f"Đạt cực đại, f_max = {f.subs(pt)}"
    else:
        ket_luan = "Chưa thể kết luận (Delta = 0)"

    print(f"Tại {pt}: A={A}, B={B}, C={C}, Delta={delta} => {ket_luan}")