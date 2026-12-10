import numpy as np
from mlmath.code1 import gradient_descent, newton_method
from mlmath.code2 import (
    solve_linear_program, solve_publisher_transport,
    nearest_point_on_polytope, logistic_regression_gd
)


class Chapter5Solver:
    """Bộ phân tích và đề xuất công thức cho các dạng bài Chương 5."""

    def analyze(self, problem):
        task = problem["task"]
        plan = {"task": task, "valid": True, "observations": [], "formulas": []}

        if task == "convexity":
            plan["observations"].append("Kiểm tra tính lồi bằng định nghĩa và Hessian.")
            plan["formulas"] = ["CH5_F02_CONVEX_SET", "CH5_F03_CONVEX_FUNCTION",
                                "CH5_F04_HESSIAN"]
        elif task == "linear_programming":
            plan["observations"].append("Bài toán có hàm mục tiêu và ràng buộc tuyến tính.")
            plan["formulas"] = ["CH5_F01_GENERAL_OPT", "CH5_F05_LINEAR_PROGRAMMING"]
        elif task == "gradient_descent":
            plan["observations"].append("Tìm cực tiểu bằng cập nhật theo gradient.")
            plan["formulas"] = ["CH5_F06_GRADIENT_DESCENT"]
        elif task == "newton":
            plan["observations"].append("Dùng gradient và Hessian để cập nhật nghiệm.")
            plan["formulas"] = ["CH5_F07_NEWTON"]
        elif task == "lagrange":
            plan["observations"].append("Bài toán có ràng buộc đẳng thức.")
            plan["formulas"] = ["CH5_F08_LAGRANGE"]
        elif task == "quadratic_programming":
            plan["observations"].append("Hàm mục tiêu là dạng toàn phương trên đa diện lồi.")
            plan["formulas"] = ["CH5_F09_QUADRATIC_PROGRAMMING"]
        elif task == "logistic_regression":
            plan["observations"].append("Bài toán phân loại nhị phân có chính quy hóa L2.")
            plan["formulas"] = ["CH5_F10_LOGISTIC_REGRESSION"]
        else:
            plan["valid"] = False
            plan["observations"].append("Dạng bài toán chưa được hỗ trợ.")
        return plan

    def solve_publisher(self):
        return solve_publisher_transport()

    def solve_basic_lp(self, c, A_ub=None, b_ub=None, A_eq=None, b_eq=None):
        return solve_linear_program(c, A_ub, b_ub, A_eq, b_eq)

    def solve_qp(self, a, G, h):
        return nearest_point_on_polytope(a, G, h)


# ==============================================================================
# 2 BÀI TỰ ĐẶT THEO YÊU CẦU
# ==============================================================================
def solve_custom_basic():
    """Bài cơ bản: min (x-2)^2 + 2(y+1)^2."""
    f = lambda z: (z[0] - 2) ** 2 + 2 * (z[1] + 1) ** 2
    grad = lambda z: np.array([2 * (z[0] - 2), 4 * (z[1] + 1)])
    hess = lambda z: np.array([[2.0, 0.0], [0.0, 4.0]])
    gd = gradient_descent(f, grad, [0, 0], learning_rate=0.2,
                          max_iter=500, backtracking=True)
    nt = newton_method(f, grad, hess, [0, 0])
    return {"gradient_descent": gd, "newton": nt, "minimum_expected": [2, -1]}


def solve_custom_ml():
    """Bài ứng dụng ML: phân loại nhị phân bằng Logistic Regression L2."""
    X = np.array([[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [4.5]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    return logistic_regression_gd(X, y, learning_rate=0.5, lam=0.01)
