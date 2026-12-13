"""Kiểm thử tự động cho Chương 3 – Giải tích Ma trận."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from matrix_calculus import (
    benchmark_delta_errors,
    build_derivative_table,
    numerical_gradient_central,
    numerical_gradient_forward,
    numerical_hessian,
    numerical_jacobian,
    relative_error,
    solve_custom_basic_matrix_fn,
    solve_custom_ml_ridge_and_logistic,
    taylor_2d_approx,
)


def test_lecture_example1_grad_hess_and_sympy_oracle():
    # Đề mẫu 1: f(x1, x2) = x1^2 - 2*x1*x2 + 2*x2^2
    f = lambda v: float(v[0] ** 2 - 2.0 * v[0] * v[1] + 2.0 * v[1] ** 2)
    x0 = np.array([1.5, -2.0])

    # Oracle SymPy
    x1, x2 = sp.symbols("x1 x2", real=True)
    expr = x1**2 - 2 * x1 * x2 + 2 * x2**2
    g_sym = np.array(
        [float(sp.diff(expr, v).subs({x1: x0[0], x2: x0[1]})) for v in (x1, x2)], dtype=float
    )
    H_sym = np.array(sp.hessian(expr, (x1, x2)).tolist(), dtype=float)

    g_num = numerical_gradient_central(f, x0, delta=1e-5)
    H_num = numerical_hessian(f, x0, delta=1e-4)

    assert relative_error(g_num, g_sym) < 1e-8
    assert relative_error(H_num, H_sym) < 1e-7
    assert np.all(np.linalg.eigvalsh(H_num) > 0)


def test_forward_vs_central_convergence_and_roundoff():
    f = lambda v: float(np.sin(v[0]) * np.exp(v[1]) + v[0] ** 3)
    grad_exact = lambda v: np.array(
        [np.cos(v[0]) * np.exp(v[1]) + 3.0 * v[0] ** 2, np.sin(v[0]) * np.exp(v[1])]
    )
    x = np.array([0.7, -0.4])
    rows = benchmark_delta_errors(f, grad_exact, x)
    by_d = {r["delta"]: r for r in rows}

    # Sai phân trung tâm O(delta^2) chính xác hơn sai phân tiến O(delta) hàng bậc tại delta=1e-5
    assert by_d[1e-5]["err_central"] < 1e-9
    assert by_d[1e-5]["err_central"] < by_d[1e-5]["err_forward"] * 1e-4
    # Khi delta quá nhỏ (1e-12), sai số làm tròn làm sai số tăng ngược trở lại so với delta=1e-5
    assert by_d[1e-12]["err_central"] > by_d[1e-5]["err_central"] * 1e2


def test_derivative_table_10_formulas():
    entries = build_derivative_table(seed=42)
    assert len(entries) == 10
    for e in entries:
        assert e["rel_err"] < 1e-6, f"Công thức {e['name']} sai số quá lớn: {e['rel_err']}"


def test_lecture_example2_chain_rule_and_example3_product_rule():
    # Đề mẫu 2 (Quy tắc chuỗi): f(x,y,z) = (y, z, x)^T, g(u,v,w) = (u+w, v-w)^T
    f = lambda v: np.array([v[1], v[2], v[0]], dtype=float)
    g = lambda u: np.array([u[0] + u[2], u[1] - u[2]], dtype=float)
    x = np.array([1.2, -0.7, 2.3])

    J_f = numerical_jacobian(f, x)
    J_g = numerical_jacobian(g, f(x))
    J_comp_chain = J_f @ J_g  # Quy ước (m x n): nabla_x g(f(x)) = nabla_x f @ nabla_f g
    J_comp_direct = numerical_jacobian(lambda v: g(f(v)), x)
    expected = np.array([[1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])

    assert np.allclose(J_comp_chain, expected, atol=1e-8)
    assert np.allclose(J_comp_chain, J_comp_direct, atol=1e-8)

    # Đề mẫu 3 (Quy tắc tích): grad(f(x)^T g(x)) = nabla f @ g + nabla g @ f
    fp = lambda v: np.array([v[0], v[0] + v[1], v[1]], dtype=float)
    gp = lambda v: np.array([v[0], v[0] - v[1], v[1]], dtype=float)
    x2 = np.array([2.0, -1.5])
    grad_prod_rule = numerical_jacobian(fp, x2) @ gp(x2) + numerical_jacobian(gp, x2) @ fp(x2)
    grad_prod_num = numerical_gradient_central(lambda v: float(fp(v) @ gp(v)), x2)
    assert relative_error(grad_prod_rule, grad_prod_num) < 1e-8


def test_taylor_2d_order1_and_order2_decay():
    f = lambda v: float(np.exp(v[0]) * np.cos(v[1]))
    grad_f = lambda v: np.array([np.exp(v[0]) * np.cos(v[1]), -np.exp(v[0]) * np.sin(v[1])])
    hess_f = lambda v: np.array(
        [
            [np.exp(v[0]) * np.cos(v[1]), -np.exp(v[0]) * np.sin(v[1])],
            [-np.exp(v[0]) * np.sin(v[1]), -np.exp(v[0]) * np.cos(v[1])],
        ]
    )
    x0 = np.array([0.0, 0.0])
    # Dùng hướng bất đối xứng [2h, h] để tránh h^T H(0,0) h = h1^2 - h2^2 = 0 (hàm điều hòa)
    r_far = taylor_2d_approx(f, grad_f, hess_f, x0, x0 + np.array([0.2, 0.1]))
    r_near = taylor_2d_approx(f, grad_f, hess_f, x0, x0 + np.array([0.02, 0.01]))

    # Khi khoảng cách giảm 10 lần: sai số bậc 1 giảm ~100 lần (O(h^2)), bậc 2 giảm ~1000 lần (O(h^3))
    assert r_near["err_order1"] < r_far["err_order1"] / 80.0
    assert r_near["err_order2"] < r_far["err_order2"] / 800.0
    assert r_near["err_order2"] < r_near["err_order1"] / 10.0


def test_custom_problems_and_edge_cases():
    basic = solve_custom_basic_matrix_fn()
    assert basic["rel_err"] < 1e-7

    ml = solve_custom_ml_ridge_and_logistic(seed=42)
    assert ml["ridge_grad_rel_err"] < 1e-7
    assert ml["ridge_hess_rel_err"] < 1e-6
    assert ml["ridge_hess_is_pd"] is True
    assert ml["logistic_grad_rel_err"] < 1e-7

    # Trường hợp biên: n = 1, x = [0], f trả int, không sửa x truyền vào, delta <= 0
    x1 = np.array([0.0])
    x1_orig = x1.copy()
    g1 = numerical_gradient_central(lambda v: int(3 * v[0] + 5) if v[0] == 0 else float(3 * v[0] + 5), x1)
    assert np.allclose(g1, [3.0], atol=1e-8)
    assert np.array_equal(x1, x1_orig)

    with pytest.raises(ValueError):
        numerical_gradient_central(lambda v: float(v[0]), x1, delta=0.0)
    with pytest.raises(ValueError):
        numerical_gradient_forward(lambda v: float(v[0]), x1, delta=-1e-5)
