import numpy as np
import pytest

from scipy.optimize import minimize

from mlmath.code1 import (
    FORMULA_CATALOG, is_convex_by_definition, is_convex_by_hessian,
    convexity_hessian_scan, numerical_gradient,
    gradient_descent, newton_method, solve_lagrange_quadratic
)
from mlmath.code2 import (
    solve_publisher_transport, solve_transportation, solve_cutting_stock,
    nearest_point_on_polytope, logistic_regression_gd,
    solve_linear_program, check_feasibility
)
from mlmath.code3 import solve_custom_basic, solve_custom_ml, Chapter5Solver


def test_formula_catalog():
    assert "CH5_F01_GENERAL_OPT" in FORMULA_CATALOG
    assert "CH5_F10_LOGISTIC_REGRESSION" in FORMULA_CATALOG


def test_convexity_examples():
    convex = lambda x: x[0]**2 + 2*x[1]**2
    nonconvex = lambda x: x[0]**2 - x[1]**2
    assert is_convex_by_definition(convex, 2, samples=200)
    assert not is_convex_by_definition(nonconvex, 2, samples=200)
    ok, eig, _ = is_convex_by_hessian(convex, [0.2, 0.3])
    assert ok and np.all(eig >= -1e-5)


def test_gradient_descent_and_newton():
    f = lambda x: (x[0]-2)**2 + 2*(x[1]+1)**2
    grad = lambda x: np.array([2*(x[0]-2), 4*(x[1]+1)])
    hess = lambda x: np.array([[2., 0.], [0., 4.]])
    gd = gradient_descent(f, grad, [0, 0], learning_rate=0.2,
                          max_iter=1000, backtracking=True)
    nt = newton_method(f, grad, hess, [0, 0])
    assert np.allclose(gd["x"], [2, -1], atol=1e-4)
    assert np.allclose(nt["x"], [2, -1], atol=1e-6)


def test_publisher_transport_example():
    res = solve_publisher_transport()
    assert np.isclose(res["value"], 64000.0)
    x = res["x"]
    assert np.isclose(x[0] + x[2], 800)
    assert np.isclose(x[1] + x[3], 600)
    assert x[0] + x[1] <= 1000 + 1e-8
    assert x[2] + x[3] <= 800 + 1e-8


def test_transportation_problem():
    cost = [[4, 6, 8], [5, 3, 7]]
    res = solve_transportation(cost, [30, 40], [20, 25, 25])
    assert np.allclose(res["shipment"].sum(axis=1), [30, 40])
    assert np.allclose(res["shipment"].sum(axis=0), [20, 25, 25])


def test_cutting_stock():
    A = [[2, 1, 0], [0, 1, 2]]
    res = solve_cutting_stock(A, [8, 6], [1, 2, 1])
    assert np.all(np.array(res["produced"]) >= np.array([8, 6]) - 1e-8)


def test_nearest_point_on_polytope():
    res = nearest_point_on_polytope([6, 5],
        [[1, 0], [-1, 0], [0, 1], [0, -1]], [4, 0, 3, 0], [2, 2])
    assert np.allclose(res["x"], [4, 3], atol=1e-5)
    assert np.isclose(res["distance"], np.sqrt(8), atol=1e-5)


def test_lagrange():
    res = solve_lagrange_quadratic([[2, 0], [0, 1]], [0, 0], 1)
    assert np.isclose(np.sum(res["x"]), 1)
    assert np.allclose(res["x"], [1/3, 2/3], atol=1e-8)


def test_logistic_regression():
    X = np.array([[0.5], [1], [1.5], [2], [3], [3.5], [4], [4.5]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    res = logistic_regression_gd(X, y, learning_rate=0.2, lam=0.01)
    assert np.mean(res["predict"](X) == y) >= 0.875
    assert res["history"][-1] < res["history"][0]


def test_custom_problems_and_analyzer():
    basic = solve_custom_basic()
    ml = solve_custom_ml()
    assert np.allclose(basic["newton"]["x"], [2, -1], atol=1e-6)
    assert ml["history"][-1] < ml["history"][0]
    plan = Chapter5Solver().analyze({"task": "quadratic_programming"})
    assert plan["valid"] and "CH5_F09_QUADRATIC_PROGRAMMING" in plan["formulas"]


# ===================== Test bổ sung sau khi rà soát lỗi =====================
F = lambda x: (x[0] - 2) ** 2 + 2 * (x[1] + 1) ** 2
GRAD = lambda x: np.array([2 * (x[0] - 2), 4 * (x[1] + 1)])
HESS = lambda x: np.array([[2., 0.], [0., 4.]])


def test_numerical_gradient_matches_analytic():
    x = np.array([0.3, -0.7])
    assert np.allclose(numerical_gradient(F, x), GRAD(x), atol=1e-6)


@pytest.mark.parametrize("lr,mom", [(0.2, 0.0), (0.2, 0.2), (0.2, 0.9), (0.5, 0.2)])
def test_gd_backtracking_does_not_stop_early(lr, mom):
    # Lỗi cũ: dừng sai ở (2, -1.68) khi lr=0.2, momentum=0.9 vì xét độ dài bước.
    r = gradient_descent(F, GRAD, [0, 0], learning_rate=lr, momentum=mom,
                         backtracking=True, max_iter=5000)
    assert r["converged"] and np.allclose(r["x"], [2, -1], atol=1e-5)


def test_gd_diminishing_step_decreases_loss():
    r = gradient_descent(F, GRAD, [0, 0], learning_rate=0.5, diminishing=True,
                         max_iter=2000, tol=1e-4)
    assert r["history"][-1] < r["history"][0] * 1e-3


def test_gd_reports_non_convergence_when_step_too_large():
    # L = 4 nên lr = 0.5 = 2/L làm GD dao động mãi: phải báo converged=False.
    r = gradient_descent(F, GRAD, [0, 0], learning_rate=0.5, max_iter=200)
    assert not r["converged"] and r["grad_norm"] > 1.0


def test_newton_indefinite_hessian_still_descends():
    f = lambda x: x[0] ** 4 - 3 * x[0] ** 2
    g = lambda x: np.array([4 * x[0] ** 3 - 6 * x[0]])
    h = lambda x: np.array([[12 * x[0] ** 2 - 6]])
    r = newton_method(f, g, h, [0.1])           # H(0.1) < 0
    assert r["value"] < f(np.array([0.1])) and abs(abs(r["x"][0]) - np.sqrt(1.5)) < 1e-5


def test_hessian_scan_many_points():
    assert convexity_hessian_scan(lambda z: z[0] ** 2 + z[1] ** 2, 2)[0]
    assert convexity_hessian_scan(lambda z: np.exp(z[0]) + z[1] ** 2, 2)[0]
    assert not convexity_hessian_scan(lambda z: z[0] ** 2 - z[1] ** 2, 2)[0]
    # sin(x)+y^2: lồi ở một số điểm nhưng không lồi toàn cục -> quét nhiều điểm phải phát hiện
    assert not convexity_hessian_scan(lambda z: np.sin(z[0]) + z[1] ** 2, 2)[0]


def test_transportation_optimal_value_by_hand():
    # Tính tay: x = [[20,0,10],[0,25,15]] -> 80 + 80 + 75 + 105 = 340
    res = solve_transportation([[4, 6, 8], [5, 3, 7]], [30, 40], [20, 25, 25])
    assert np.isclose(res["value"], 340.0) and res["feasible"]


def test_unbalanced_transport_raises():
    with pytest.raises(ValueError):
        solve_transportation([[1, 2]], [10], [5, 4])


def test_open_transportation_adds_dummy_and_solves():
    # Thừa cung: kho 1 có 30, kho 2 có 60 (tổng 90 > cầu 80) -> thêm cột thu giả lượng 10 (chi phí 0)
    # Nghiệm tay: kho 1 gửi 20->col1 (80) & giữ 10 tại điểm thu giả (0); kho 2 gửi 35->col2 (105) + 25->col3 (50) = 235
    cost = [[4, 6, 8], [5, 3, 2]]
    res_sup = solve_transportation(cost, [30, 60], [20, 35, 25], allow_unbalanced=True)
    assert res_sup["dummy_type"] == "dummy_demand"
    assert res_sup["feasible"] and res_sup["shipment"].shape == (2, 4)
    assert np.isclose(res_sup["shipment"][:, -1].sum(), 10.0)
    assert np.isclose(res_sup["value"], 235.0)

    # Thiếu cung: tổng cung 70 < tổng cầu 80 -> thêm hàng phát giả lượng 10 (chi phí 0)
    # Nghiệm tay: kho 1 gửi 20->col1 (80) + 10->col2 (60); kho 2 gửi 15->col2 (45) + 25->col3 (50); nguồn giả bù 10->col2 (0) = 235
    res_dem = solve_transportation(cost, [30, 40], [20, 35, 25], allow_unbalanced=True)
    assert res_dem["dummy_type"] == "dummy_supply"
    assert res_dem["feasible"] and res_dem["shipment"].shape == (3, 3)
    assert np.isclose(res_dem["shipment"][-1, :].sum(), 10.0)
    assert np.isclose(res_dem["value"], 235.0)


def test_cutting_stock_optimal_waste_by_hand():
    # 4 thanh mẫu 1 (hao 1) + 3 thanh mẫu 3 (hao 1) = 7
    res = solve_cutting_stock([[2, 1, 0], [0, 1, 2]], [8, 6], [1, 2, 1])
    assert np.isclose(res["waste"], 7.0) and res["feasible"]


def test_check_feasibility_detects_violation():
    ok = check_feasibility([1, 1], A_ub=[[1, 1]], b_ub=[2])
    bad = check_feasibility([2, 1], A_ub=[[1, 1]], b_ub=[2])
    neg = check_feasibility([-1, 1])
    assert ok["feasible"] and not bad["feasible"] and not neg["feasible"]


def test_linear_program_infeasible_and_unbounded():
    with pytest.raises(ValueError):
        solve_linear_program([1, 1], A_ub=[[1, 1]], b_ub=[-1])       # vô nghiệm
    with pytest.raises(ValueError):
        solve_linear_program([-1, 0], A_ub=[[0, 1]], b_ub=[1])       # không bị chặn


def test_lagrange_with_linear_term_satisfies_kkt():
    Q = np.array([[2., 0.5], [0.5, 1.]])
    c = np.array([1., -1.])
    res = solve_lagrange_quadratic(Q, c, 1.0)
    # KKT: 2Qx + c + lambda*1 = 0 và sum(x) = 1
    assert np.allclose(2 * Q @ res["x"] + c + res["lambda"], 0, atol=1e-9)
    assert np.isclose(res["x"].sum(), 1.0)
    # đối chiếu số: nghiệm Lagrange không tệ hơn nghiệm SLSQP
    s = minimize(lambda x: x @ Q @ x + c @ x, [0.5, 0.5], method="SLSQP",
                 constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                 options={"ftol": 1e-14})
    assert res["value"] <= s.fun + 1e-9


def test_lagrange_singular_raises_value_error():
    with pytest.raises(ValueError):
        solve_lagrange_quadratic([[0, 0], [0, 0]], [0, 0], 1)


def test_logistic_converges_and_matches_scipy():
    X = np.array([[0.5], [1], [1.5], [2], [3], [3.5], [4], [4.5]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    res = logistic_regression_gd(X, y, learning_rate=0.5, lam=0.01)
    assert res["converged"] and res["grad_norm"] < 1e-6

    X1 = np.column_stack([np.ones(len(X)), X])

    def loss(w):
        z = X1 @ w
        return np.mean(np.logaddexp(0, z) - y * z) + 0.01 * w[1] ** 2 / 2

    ref = minimize(loss, np.zeros(2), method="BFGS", options={"gtol": 1e-10})
    assert np.allclose(res["weights"], ref.x, atol=1e-3)
