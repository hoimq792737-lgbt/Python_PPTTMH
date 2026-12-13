import numpy as np


# ==============================================================================
# 1. BỔ SUNG KHO TRA CỨU CÔNG THỨC (FORMULA CATALOG - PART 2)
# ==============================================================================
FORMULA_CATALOG_PART2 = {
    "CH2_F09_LINEAR_MAP_MATRIX": {
        "name": "Lập ma trận chính tắc của ánh xạ tuyến tính f: R^n -> R^m",
        "math": "A = [ f(e_1) | f(e_2) | ... | f(e_n) ] (m x n)",
    },
    "CH2_F10_IM_KER_RANK_NULL": {
        "name": "Tìm cơ sở Im(f), Ker(f) qua RREF & Định lý hạng - số khuyết",
        "math": "Im(f) = span(các cột pivot của A); Ker(f) = {x : RREF(A)x = 0}; dim(Im f) + dim(Ker f) = n",
    },
    "CH2_F11_SIMILAR_MATRIX": {
        "name": "Công thức đổi cơ sở cho phép biến đổi tuyến tính",
        "math": "A' = P^(-1) * A * P, với P là ma trận chuyển từ cơ sở cũ sang cơ sở mới",
    },
    "CH2_F12_ORTHO_DIAG": {
        "name": "Chéo hóa trực giao ma trận đối xứng (Jacobi) & tính A^k",
        "math": "P^T * A * P = D = diag(lambda_1..lambda_n) ;  A^k = P * D^k * P^T (P^T P = I)",
    },
    "CH2_F13_PCA_FROM_SCRATCH": {
        "name": "PCA từ đầu bằng chéo hóa trực giao ma trận hiệp phương sai",
        "math": "X_c = X - mean(X); Sigma = (X_c^T X_c)/(n-1); Z = X_c * W_k (k vector riêng ứng với k trị riêng lớn nhất)",
    },
}


# ==============================================================================
# 2. CÁC HÀM PHỤ TRỢ TỰ CÀI (RREF, NGHỊCH ĐẢO, ĐỐI XỨNG)
# ==============================================================================
def _rref(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, list[int]]:
    """Đưa ma trận A (m x n) về dạng bậc thang rút gọn (RREF) và trả về danh sách cột pivot."""
    M = np.array(A, dtype=float, copy=True)
    m, n = M.shape
    pivot_cols = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        pivot = row + int(np.argmax(np.abs(M[row:, col])))
        if abs(M[pivot, col]) < tol:
            continue
        if pivot != row:
            M[[row, pivot]] = M[[pivot, row]]
        M[row] /= M[row, col]
        for r in range(m):
            if r != row:
                M[r] -= M[r, col] * M[row]
        pivot_cols.append(col)
        row += 1
    return M, pivot_cols


def _inverse_gj(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Tìm ma trận nghịch đảo bằng Gauss-Jordan (có thể import từ Chương 1)."""
    n = A.shape[0]
    aug = np.hstack([A.astype(float).copy(), np.eye(n, dtype=float)])
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(aug[col:, col])))
        if abs(aug[pivot, col]) < tol:
            raise ValueError("Ma trận P suy biến, không thể nghịch đảo.")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        aug[col] /= aug[col, col]
        for row in range(n):
            if row != col:
                aug[row] -= aug[row, col] * aug[col]
    return aug[:, n:]


def _is_symmetric(A: np.ndarray, tol: float = 1e-10) -> bool:
    return A.ndim == 2 and A.shape[0] == A.shape[1] and bool(np.allclose(A, A.T, atol=tol))


# ==============================================================================
# 3. CÁC HÀM GIẢI LÕI CHƯƠNG 2 - PHẦN 2 (GẮN TAG CÔNG THỨC)
# ==============================================================================
def verify_linearity(
    f, n: int, num_trials: int = 20, seed: int = 42, tol: float = 1e-9
) -> tuple[bool, float]:
    """
    [FORMULA: CH2_F09_LINEAR_MAP_MATRIX]
    Kiểm chứng tính tuyến tính f(alpha * u + beta * v) = alpha * f(u) + beta * f(v)
    và f(0) = 0 trên `num_trials` bộ thử ngẫu nhiên cố định seed.
    Trả về (is_linear, max_error).
    """
    rng = np.random.default_rng(seed)
    f0 = np.asarray(f(np.zeros(n, dtype=float)), dtype=float)
    max_err = float(np.max(np.abs(f0))) if f0.size else 0.0
    for _ in range(num_trials):
        u = rng.normal(size=n)
        v = rng.normal(size=n)
        alpha = float(rng.normal())
        beta = float(rng.normal())
        lhs = np.asarray(f(alpha * u + beta * v), dtype=float)
        rhs = alpha * np.asarray(f(u), dtype=float) + beta * np.asarray(f(v), dtype=float)
        err = float(np.max(np.abs(lhs - rhs)))
        if err > max_err:
            max_err = err
    return (max_err <= tol), max_err


def standard_matrix_of_linear_map(f, n: int) -> np.ndarray:
    """
    [FORMULA: CH2_F09_LINEAR_MAP_MATRIX]
    Lập ma trận chính tắc A của ánh xạ tuyến tính f: R^n -> R^m bằng cách tính ảnh của e_1..e_n.
    """
    cols = []
    for j in range(n):
        e_j = np.zeros(n, dtype=float)
        e_j[j] = 1.0
        # [FORMULA: CH2_F09_LINEAR_MAP_MATRIX] Cột thứ j của A là ảnh f(e_j)
        cols.append(np.asarray(f(e_j), dtype=float).ravel())
    return np.column_stack(cols)


def im_and_ker_basis(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """
    [FORMULA: CH2_F10_IM_KER_RANK_NULL]
    Tìm cơ sở của Im(f) (theo cột) và Ker(f) (theo cột) từ ma trận A (m x n).
    """
    A = np.asarray(A, dtype=float)
    _, n = A.shape
    R, pivot_cols = _rref(A, tol)

    # [FORMULA: CH2_F10_IM_KER_RANK_NULL] Cơ sở Im(f): các cột của A ứng với vị trí cột pivot
    im_basis = A[:, pivot_cols] if pivot_cols else np.zeros((A.shape[0], 0))

    # [FORMULA: CH2_F10_IM_KER_RANK_NULL] Cơ sở Ker(f): nghiệm cơ bản từ các biến tự do
    free_cols = [c for c in range(n) if c not in pivot_cols]
    ker_vectors = []
    for free_c in free_cols:
        vec = np.zeros(n, dtype=float)
        vec[free_c] = 1.0
        for r, piv_c in enumerate(pivot_cols):
            vec[piv_c] = -R[r, free_c]
        ker_vectors.append(vec)
    ker_basis = np.column_stack(ker_vectors) if ker_vectors else np.zeros((n, 0))
    return im_basis, ker_basis


def linear_map_change_basis(A: np.ndarray, P: np.ndarray) -> np.ndarray:
    """
    [FORMULA: CH2_F11_SIMILAR_MATRIX]
    Tính ma trận của phép biến đổi tuyến tính trong cơ sở mới: A' = P^(-1) * A * P.
    """
    # [FORMULA: CH2_F11_SIMILAR_MATRIX] A' = P^(-1) * A * P
    P_inv = _inverse_gj(P)
    return P_inv @ A @ P


def orthogonal_diagonalization_jacobi(
    A: np.ndarray, tol: float = 1e-10, max_iter: int = 1000
) -> tuple[np.ndarray, np.ndarray]:
    """
    [FORMULA: CH2_F12_ORTHO_DIAG]
    Chéo hóa trực giao ma trận đối xứng thực A bằng thuật toán xoay Jacobi:
    Trả về (eigenvalues giảm dần, ma trận trực giao P theo cột) sao cho P^T @ A @ P = diag(eigenvalues).
    """
    if not _is_symmetric(A, tol):
        raise ValueError("Chỉ chéo hóa trực giao được cho ma trận đối xứng thực.")
    D = np.array(A, dtype=float, copy=True)
    n = D.shape[0]
    P = np.eye(n, dtype=float)

    for _ in range(max_iter):
        off_diag = np.abs(np.triu(D, k=1))
        idx = int(np.argmax(off_diag))
        p, q = divmod(idx, n)
        if off_diag[p, q] < tol:
            break

        # [FORMULA: CH2_F12_ORTHO_DIAG] Tính góc xoay Givens (c = cos, s = sin) triệt tiêu D[p, q]
        tau = (D[q, q] - D[p, p]) / (2.0 * D[p, q])
        t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + np.sqrt(1.0 + tau * tau))
        c = 1.0 / np.sqrt(1.0 + t * t)
        s = t * c

        G = np.eye(n, dtype=float)
        G[p, p], G[q, q] = c, c
        G[p, q], G[q, p] = s, -s
        D = G.T @ D @ G
        P = P @ G

    eigvals = np.diag(D)
    order = np.argsort(eigvals)[::-1]
    return eigvals[order], P[:, order]


def matrix_power_diag(A: np.ndarray, k: int) -> np.ndarray:
    """
    [FORMULA: CH2_F12_ORTHO_DIAG]
    Tính lũy thừa ma trận đối xứng A^k = P * D^k * P^T.
    """
    eigvals, P = orthogonal_diagonalization_jacobi(A)
    # [FORMULA: CH2_F12_ORTHO_DIAG] A^k = P * diag(lambda^k) * P^T
    return P @ np.diag(eigvals ** k) @ P.T


def pca_from_scratch(X: np.ndarray, k: int) -> dict:
    """
    [FORMULA: CH2_F13_PCA_FROM_SCRATCH]
    Cài đặt PCA từ đầu bằng chéo hóa trực giao ma trận hiệp phương sai.
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if not (1 <= k <= d):
        raise ValueError(f"Số thành phần chính k phải nằm trong [1, {d}].")

    # [FORMULA: CH2_F13_PCA_FROM_SCRATCH] Bước 1: Chuẩn hóa tâm dữ liệu X_c = X - mean(X)
    mean_vec = np.mean(X, axis=0)
    X_c = X - mean_vec

    # [FORMULA: CH2_F13_PCA_FROM_SCRATCH] Bước 2: Lập ma trận hiệp phương sai đối xứng Sigma
    cov_matrix = (X_c.T @ X_c) / (n - 1)

    # [FORMULA: CH2_F13_PCA_FROM_SCRATCH] Bước 3: Chéo hóa trực giao Sigma = W * Lambda * W^T
    eigvals, W = orthogonal_diagonalization_jacobi(cov_matrix)
    W_k = W[:, :k]

    # [FORMULA: CH2_F13_PCA_FROM_SCRATCH] Bước 4: Chiếu dữ liệu lên k thành phần chính Z = X_c * W_k
    Z = X_c @ W_k
    explained_ratio = eigvals[:k] / np.sum(eigvals)
    return {
        "X_projected": Z,
        "components": W_k,
        "eigenvalues": eigvals,
        "explained_variance_ratio": explained_ratio,
        "cov_matrix": cov_matrix,
    }


# ==============================================================================
# 4. HỆ THỐNG PHÂN TÍCH -> ĐỀ XUẤT CÔNG THỨC -> THỰC THI GIẢI (PART 2)
# ==============================================================================
class Chapter2SolverPart2:
    """Mở rộng hệ thống giải cho Ánh xạ tuyến tính, Chéo hóa trực giao & PCA."""

    def analyze(self, problem: dict) -> dict:
        task = problem["task"]
        plan = {"task": task, "valid": True, "observations": [], "formulas": []}

        if task == "linear_map":
            n = problem["n_in"]
            A = problem["A"] if "A" in problem else standard_matrix_of_linear_map(problem["f"], n)
            m, n = A.shape
            plan["observations"].append(f"Ánh xạ tuyến tính f: R^{n} -> R^{m}, ma trận chính tắc cỡ {m}x{n}.")
            if "f" in problem:
                plan["formulas"].append("CH2_F09_LINEAR_MAP_MATRIX")
            plan["formulas"].append("CH2_F10_IM_KER_RANK_NULL")
            if "P_new_basis" in problem:
                if m != n:
                    plan["valid"] = False
                    plan["observations"].append("LỖI: Chỉ đổi cơ sở A' = P^(-1)AP cho phép biến đổi (m == n).")
                else:
                    plan["observations"].append("Có yêu cầu đổi cơ sở sang cơ sở mới B'.")
                    plan["formulas"].append("CH2_F11_SIMILAR_MATRIX")

        elif task == "orthogonal_diagonalization":
            A = np.asarray(problem["A"], float)
            sym = _is_symmetric(A)
            plan["observations"].append(f"Ma trận kích thước {A.shape}, đối xứng thực: {sym}.")
            if not sym:
                plan["valid"] = False
                plan["observations"].append("LỖI: Ma trận không đối xứng thực => Không chéo hóa trực giao được.")
            else:
                plan["observations"].append("Ma trận đối xứng thực => Luôn tồn tại ma trận trực giao P làm chéo hóa A.")
                plan["formulas"].append("CH2_F12_ORTHO_DIAG")

        elif task == "pca":
            X = np.asarray(problem["X"], float)
            k = problem["k"]
            n, d = X.shape
            plan["observations"].append(f"Tập dữ liệu gồm {n} mẫu, {d} chiều; yêu cầu giảm xuống k = {k} chiều.")
            if not (1 <= k <= d) or n < 2:
                plan["valid"] = False
                plan["observations"].append("LỖI: Tham số k hoặc số mẫu n không hợp lệ.")
            else:
                plan["observations"].append("Ma trận hiệp phương sai Sigma đối xứng bán xác định dương => Chéo hóa trực giao được.")
                plan["formulas"].extend(["CH2_F12_ORTHO_DIAG", "CH2_F13_PCA_FROM_SCRATCH"])
        else:
            plan["valid"] = False
            plan["observations"].append(f"Chưa hỗ trợ dạng bài: {task}")

        return plan

    def run(self, problem: dict) -> dict:
        print("=" * 75)
        print(f"BÀI TOÁN: {problem.get('title', problem['task'])}")
        print("-" * 75)

        plan = self.analyze(problem)
        print("[1] PHÂN TÍCH BÀI TOÁN:")
        for obs in plan["observations"]:
            print(f"    - {obs}")

        print("[2] CÔNG THỨC PHÙ HỢP ĐƯỢC CHỌN:")
        for fid in plan["formulas"]:
            info = FORMULA_CATALOG_PART2[fid]
            print(f"    * [{fid}] {info['name']}")
            print(f"      Công thức: {info['math']}")

        if not plan["valid"]:
            print("[3] DỪNG GIẢI: Không thỏa điều kiện áp dụng.\n")
            return {"status": "invalid", "plan": plan}

        print("[3] KẾT QUẢ GIẢI:")
        task = problem["task"]
        res = {}

        if task == "linear_map":
            A = problem["A"] if "A" in problem else standard_matrix_of_linear_map(problem["f"], problem["n_in"])
            im_b, ker_b = im_and_ker_basis(A)
            dim_im, dim_ker = im_b.shape[1], ker_b.shape[1]
            res.update({"A": A, "im_basis": im_b, "ker_basis": ker_b})
            print("    Ma trận chính tắc A =\n", np.round(A, 4))
            print(f"    dim(Im f) = {dim_im}, dim(Ker f) = {dim_ker} -> Tổng = {dim_im + dim_ker} == n ({A.shape[1]})")
            print("    Cơ sở Im(f) (theo cột) =\n", np.round(im_b, 4))
            print("    Cơ sở Ker(f) (theo cột) =", "Chỉ có vector 0" if dim_ker == 0 else f"\n{np.round(ker_b, 4)}")
            if "P_new_basis" in problem:
                A_new = linear_map_change_basis(A, np.asarray(problem["P_new_basis"], float))
                res["A_new_basis"] = A_new
                print("    Ma trận trong cơ sở mới A' = P^(-1)AP =\n", np.round(A_new, 4))

        elif task == "orthogonal_diagonalization":
            A = np.asarray(problem["A"], float)
            eigvals, P = orthogonal_diagonalization_jacobi(A)
            D = np.diag(eigvals)
            res.update({"eigenvalues": eigvals, "P": P, "D": D})
            print("    Trị riêng (giảm dần):", np.round(eigvals, 4))
            print("    Ma trận trực giao P (theo cột) =\n", np.round(P, 4))
            print("    Kiểm chứng P^T @ P ≈ I:", np.allclose(P.T @ P, np.eye(len(eigvals)), atol=1e-8))
            print("    Kiểm chứng P^T @ A @ P ≈ D:", np.allclose(P.T @ A @ P, D, atol=1e-8))
            print(f"    Kiểm chứng tổng trị riêng ({eigvals.sum():.4f}) == trace(A) ({np.trace(A):.4f})")
            if "power_k" in problem:
                k = problem["power_k"]
                A_k = matrix_power_diag(A, k)
                res["A_k"] = A_k
                print(f"    Lũy thừa A^{k} = P @ D^{k} @ P^T =\n", np.round(A_k, 4))

        elif task == "pca":
            pca_out = pca_from_scratch(problem["X"], problem["k"])
            res.update(pca_out)
            print("    Trị riêng của ma trận hiệp phương sai:", np.round(pca_out["eigenvalues"], 4))
            print("    Tỷ lệ phương sai giữ lại:", np.round(pca_out["explained_variance_ratio"] * 100, 2), "%")
            print("    Tổng phương sai giữ lại:", f"{np.sum(pca_out['explained_variance_ratio']) * 100:.2f}%")
            print("    Kích thước dữ liệu sau chiếu Z:", pca_out["X_projected"].shape)

        print()
        return {"status": "solved", "plan": plan, "result": res}


if __name__ == "__main__":
    solver = Chapter2SolverPart2()

    problem_4 = {
        "title": "Ánh xạ tuyến tính f(x, y, z) = (2x, x+y, x-y, x+z) (VD8 - Ch2)",
        "task": "linear_map",
        "n_in": 3,
        "f": lambda v: [2 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]],
    }
    solver.run(problem_4)

    problem_4b = {
        "title": "Đổi cơ sở phép biến đổi f(x, y) = (x+y, 4y-2x) sang B' = {(1,1), (1,2)} (VD10 - Ch2)",
        "task": "linear_map",
        "n_in": 2,
        "f": lambda v: [v[0] + v[1], 4 * v[1] - 2 * v[0]],
        "P_new_basis": [[1, 1], [1, 2]],
    }
    solver.run(problem_4b)

    problem_5 = {
        "title": "Chéo hóa trực giao ma trận B và tính B^4 (VD5 - Ch2)",
        "task": "orthogonal_diagonalization",
        "A": [[3, -2, 0], [-2, 3, 0], [0, 0, 5]],
        "power_k": 4,
    }
    solver.run(problem_5)

    rng = np.random.default_rng(42)
    t = rng.normal(0, 3, size=100)
    X_3d = np.column_stack([t, 2 * t + rng.normal(0, 0.5, 100), -0.5 * t + rng.normal(0, 0.2, 100)])
    problem_6 = {
        "title": "Ứng dụng ML: PCA từ đầu giảm chiều dữ liệu R^3 -> R^2",
        "task": "pca",
        "X": X_3d,
        "k": 2,
    }
    solver.run(problem_6)