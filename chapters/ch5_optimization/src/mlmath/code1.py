import numpy as np

# ==============================================================================
# 1. KHO CÔNG THỨC CHƯƠNG 5
# ==============================================================================
FORMULA_CATALOG = {
    "CH5_F01_GENERAL_OPT": {
        "name": "Bài toán tối ưu tổng quát",
        "math": "x* = argmin f(x), voi x thuoc D",
    },
    "CH5_F02_CONVEX_SET": {
        "name": "Tập lồi",
        "math": "lambda*x + (1-lambda)*y thuoc D, voi x,y thuoc D va lambda thuoc [0,1]",
    },
    "CH5_F03_CONVEX_FUNCTION": {
        "name": "Hàm lồi",
        "math": "f(lambda*x+(1-lambda)*y) <= lambda*f(x)+(1-lambda)*f(y)",
    },
    "CH5_F04_HESSIAN": {
        "name": "Kiểm tra hàm lồi bằng Hessian",
        "math": "Hessian(f)(x) >= 0 voi moi x trong mien xac dinh",
    },
    "CH5_F05_LINEAR_PROGRAMMING": {
        "name": "Quy hoạch tuyến tính",
        "math": "min c.T @ x, voi A_ub*x <= b_ub, A_eq*x = b_eq, x >= 0",
    },
    "CH5_F06_GRADIENT_DESCENT": {
        "name": "Gradient Descent",
        "math": "x_(k+1) = x_k - alpha * grad(f(x_k))",
    },
    "CH5_F07_NEWTON": {
        "name": "Phương pháp Newton",
        "math": "x_(k+1) = x_k - inv(Hessian(f(x_k))) @ grad(f(x_k))",
    },
    "CH5_F08_LAGRANGE": {
        "name": "Nhân tử Lagrange",
        "math": "grad(f(x)) + lambda*grad(h(x)) = 0; h(x) = 0",
    },
    "CH5_F09_QUADRATIC_PROGRAMMING": {
        "name": "Quy hoạch toàn phương",
        "math": "min 0.5*x.T@P@x + q.T@x, voi G@x <= h",
    },
    "CH5_F10_LOGISTIC_REGRESSION": {
        "name": "Logistic Regression với L2",
        "math": "min -sum[y*log(p)+(1-y)*log(1-p)]/n + lambda*||w||^2/2",
    },
}


# ==============================================================================
# 2. CÁC HÀM PHỤ TRỢ VÀ KIỂM TRA TÍNH LỒI
# ==============================================================================
def numerical_gradient(f, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        g[i] = (f(xp) - f(xm)) / (2 * eps)
    return g


def numerical_hessian(f, x, eps=1e-4):
    x = np.asarray(x, dtype=float)
    n = len(x)
    H = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = eps, eps
            H[i, j] = (
                f(x + ei + ej) - f(x + ei - ej)
                - f(x - ei + ej) + f(x - ei - ej)
            ) / (4 * eps * eps)
    return (H + H.T) / 2


def is_convex_by_definition(f, dim, samples=500, seed=42, tol=1e-7):
    """Kiểm tra gần đúng định nghĩa hàm lồi bằng cách lấy mẫu cặp điểm."""
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        x = rng.uniform(-2, 2, dim)
        y = rng.uniform(-2, 2, dim)
        t = rng.uniform(0, 1)
        left = f(t * x + (1 - t) * y)
        right = t * f(x) + (1 - t) * f(y)
        if left > right + tol:
            return False
    return True


def is_convex_by_hessian(f, x, tol=1e-6):
    """Kiểm tra Hessian tại một điểm; đây là kiểm tra tại điểm được chọn."""
    H = numerical_hessian(f, x)
    eigenvalues = np.linalg.eigvalsh(H)
    return bool(np.min(eigenvalues) >= -tol), eigenvalues, H


# ==============================================================================
# 3. CÁC PHƯƠNG PHÁP TỐI ƯU KHÔNG RÀNG BUỘC
# ==============================================================================
def convexity_hessian_scan(f, dim, n_points=200, box=2.0, seed=0, tol=1e-6):
    """Quét Hessian tại nhiều điểm ngẫu nhiên trong [-box, box]^dim.

    Trả về (ok, min_eig, worst_point). ok=True nghĩa là KHÔNG tìm thấy điểm nào
    có trị riêng nhỏ nhất < -tol (vẫn chỉ là kiểm tra bằng lấy mẫu).
    """
    rng = np.random.default_rng(seed)
    min_eig, worst = np.inf, None
    for _ in range(n_points):
        x = rng.uniform(-box, box, dim)
        eig = np.linalg.eigvalsh(numerical_hessian(f, x))
        if eig[0] < min_eig:
            min_eig, worst = float(eig[0]), x
    return bool(min_eig >= -tol), min_eig, worst


def gradient_descent(f, grad, x0, learning_rate=0.1, max_iter=1000,
                     tol=1e-7, momentum=0.0, backtracking=False,
                     diminishing=False, c1=1e-4):
    """Gradient descent.

    Quy tắc bước: cố định (mặc định), giảm dần alpha_k = lr/sqrt(k+1)
    (diminishing=True) hoặc backtracking với điều kiện Armijo (backtracking=True).
    Dừng khi ||grad|| < tol (KHÔNG dừng theo độ dài bước, vì bước nhỏ có thể do
    backtracking chứ chưa chắc đã hội tụ). Kết quả có cờ "converged".
    """
    x = np.asarray(x0, dtype=float).copy()
    velocity = np.zeros_like(x)
    history = [float(f(x))]
    path = [x.copy()]
    converged = False
    for k in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        if np.linalg.norm(g) < tol:
            converged = True
            break
        velocity = momentum * velocity + g
        if g @ velocity <= 0:          # hướng momentum không còn là hướng giảm
            velocity = g.copy()
        alpha = learning_rate / np.sqrt(k + 1) if diminishing else learning_rate
        if backtracking:
            fx, slope = f(x), g @ velocity
            while alpha > 1e-14 and f(x - alpha * velocity) > fx - c1 * alpha * slope:
                alpha *= 0.5
            if alpha <= 1e-14:         # không tìm được bước giảm: dừng, báo chưa hội tụ
                break
        x = x - alpha * velocity
        history.append(float(f(x)))
        path.append(x.copy())
    g_final = np.asarray(grad(x), dtype=float)
    converged = converged or bool(np.linalg.norm(g_final) < tol)
    return {"x": x, "value": float(f(x)), "iterations": len(history) - 1,
            "history": np.asarray(history), "path": np.asarray(path),
            "converged": converged,
            "grad_norm": float(np.linalg.norm(g_final))}


def newton_method(f, grad, hess, x0, max_iter=100, tol=1e-8, c1=1e-4):
    """Newton có backtracking Armijo; nếu Hessian không xác định dương thì cộng
    thêm mu*I (Levenberg) để hướng tìm luôn là hướng giảm."""
    x = np.asarray(x0, dtype=float).copy()
    history = [float(f(x))]
    path = [x.copy()]
    converged = False
    for _ in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        if np.linalg.norm(g) < tol:
            converged = True
            break
        H = np.atleast_2d(np.asarray(hess(x), dtype=float))
        mu = 0.0
        while True:
            try:
                np.linalg.cholesky(H + mu * np.eye(len(x)))
                break
            except np.linalg.LinAlgError:
                mu = 1e-3 if mu == 0 else mu * 10
        direction = np.linalg.solve(H + mu * np.eye(len(x)), g)
        fx, slope = f(x), g @ direction
        alpha = 1.0
        while alpha > 1e-14 and f(x - alpha * direction) > fx - c1 * alpha * slope:
            alpha *= 0.5
        if alpha <= 1e-14:
            break
        x = x - alpha * direction
        history.append(float(f(x)))
        path.append(x.copy())
    g_final = np.asarray(grad(x), dtype=float)
    converged = converged or bool(np.linalg.norm(g_final) < tol)
    return {"x": x, "value": float(f(x)), "iterations": len(history) - 1,
            "history": np.asarray(history), "path": np.asarray(path),
            "converged": converged,
            "grad_norm": float(np.linalg.norm(g_final))}


def solve_lagrange_quadratic(Q, c, target):
    """Minimize x.T Q x subject to sum(x)=target bằng điều kiện Lagrange."""
    Q = np.asarray(Q, dtype=float)
    c = np.asarray(c, dtype=float)
    n = len(c)
    if Q.shape != (n, n):
        raise ValueError("Kích thước Q không phù hợp.")
    K = np.block([[2 * Q, np.ones((n, 1))],
                  [np.ones((1, n)), np.zeros((1, 1))]])
    rhs = np.concatenate([-c, [target]])
    try:
        solution = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
        raise ValueError("Hệ KKT suy biến: Q phải xác định dương trên không gian ràng buộc.")
    x, lam = solution[:-1], solution[-1]
    return {"x": x, "lambda": float(lam),
            "value": float(x @ Q @ x + c @ x)}
