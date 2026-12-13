import numpy as np


# ==============================================================================
# KHO TRA CỨU CÔNG THỨC CHƯƠNG 2 (FORMULA CATALOG)
# ==============================================================================
FORMULA_CATALOG = {
    "CH2_F01_NORM_LP": {
        "name": "Chuẩn vector (Euclid L2 / Lp / Max L_inf)",
        "math": "||x||_p = (sum |x_i|^p)^(1/p); ||x||_inf = max |x_i|",
    },
    "CH2_F02_NORM_FROB": {
        "name": "Chuẩn Frobenius của ma trận",
        "math": "||A||_F = sqrt(sum_i sum_j a_ij^2)",
    },
    "CH2_F03_CHANGE_BASIS": {
        "name": "Thuật toán tìm ma trận chuyển cơ sở P(B -> S)",
        "math": "(B* | S*) --(Biến đổi sơ cấp hàng)--> (I | P), với cột của B*, S* là các vector cơ sở",
    },
    "CH2_F04_COORD_TRANS": {
        "name": "Công thức đổi tọa độ vector giữa hai cơ sở",
        "math": "[u]_B = P(B -> S) * [u]_S",
    },
    "CH2_F05_GRAM_SCHMIDT": {
        "name": "Quá trình trực chuẩn hóa Gram-Schmidt",
        "math": "u'_k = v_k - sum_{j<k} <v_k, u_j> u_j ;  u_k = u'_k / ||u'_k||_2",
    },
    "CH2_F06_SYLVESTER": {
        "name": "Tiêu chuẩn Sylvester kiểm tra xác định dương",
        "math": "A xác định dương <=> A đối xứng và det(A_k) > 0 với mọi ma trận con góc trái A_k (k=1..n)",
    },
    "CH2_F07_CHOLESKY": {
        "name": "Khai triển Cholesky (A = L * L^T)",
        "math": "L_ii = sqrt(A_ii - sum_{k<i} L_ik^2) ;  L_ij = (A_ij - sum_{k<j} L_ik * L_jk) / L_jj (i > j)",
    },
    "CH2_F08_TRACE": {
        "name": "Vết của ma trận vuông",
        "math": "trace(A) = sum_{i=1..n} a_ii",
    },
}


# ==============================================================================
# CÁC HÀM PHỤ TRỢ ĐẠI SỐ TỰ CÀI (Có thể import lại từ Chương 1)
# ==============================================================================
def _det_gauss(A: np.ndarray, tol: float = 1e-12) -> float:
    """Tính định thức bằng khử Gauss đưa về tam giác trên."""
    M = np.array(A, dtype=float, copy=True)
    n = M.shape[0]
    swaps = 0
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(M[col:, col])))
        if abs(M[pivot, col]) < tol:
            return 0.0
        if pivot != col:
            M[[col, pivot]] = M[[pivot, col]]
            swaps += 1
        for row in range(col + 1, n):
            M[row, col:] -= (M[row, col] / M[col, col]) * M[col, col:]
    return float(((-1) ** swaps) * np.prod(np.diag(M)))


def _is_symmetric(A: np.ndarray, tol: float = 1e-10) -> bool:
    return A.ndim == 2 and A.shape[0] == A.shape[1] and bool(np.allclose(A, A.T, atol=tol))


# ==============================================================================
# CÁC HÀM GIẢI LÕI CHƯƠNG 2 (GẮN TAG CÔNG THỨC CỤ THỂ)
# ==============================================================================
def vector_norm(x: np.ndarray, p: float = 2.0) -> float:
    """[FORMULA: CH2_F01_NORM_LP] Tính chuẩn L2, Lp hoặc L_inf của vector."""
    x = np.asarray(x, dtype=float).ravel()
    if p == np.inf:
        # [FORMULA: CH2_F01_NORM_LP] ||x||_inf = max |x_i|
        return float(np.max(np.abs(x)))
    # [FORMULA: CH2_F01_NORM_LP] ||x||_p = (sum |x_i|^p)^(1/p)
    return float(np.sum(np.abs(x) ** p) ** (1.0 / p))


def frobenius_norm(A: np.ndarray) -> float:
    """[FORMULA: CH2_F02_NORM_FROB] Tính chuẩn Frobenius của ma trận."""
    A = np.asarray(A, dtype=float)
    # [FORMULA: CH2_F02_NORM_FROB] ||A||_F = sqrt(sum a_ij^2)
    return float(np.sqrt(np.sum(A ** 2)))


def change_of_basis_matrix(B_cols: np.ndarray, S_cols: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """
    [FORMULA: CH2_F03_CHANGE_BASIS]
    Tìm ma trận chuyển P(B -> S) bằng biến đổi sơ cấp: (B* | S*) -> (I | P).
    Lưu ý: các vector cơ sở được xếp theo CỘT trong B_cols và S_cols.
    """
    n = B_cols.shape[0]
    aug = np.hstack([B_cols.astype(float).copy(), S_cols.astype(float).copy()])

    # [FORMULA: CH2_F03_CHANGE_BASIS] Khử Gauss-Jordan đưa nửa trái B* về ma trận đơn vị I
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(aug[col:, col])))
        if abs(aug[pivot, col]) < tol:
            raise ValueError("Hệ B không độc lập tuyến tính, không thể làm cơ sở.")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        aug[col] /= aug[col, col]
        for row in range(n):
            if row != col:
                aug[row] -= aug[row, col] * aug[col]
    return aug[:, n:]


def transform_coordinates(P_B_to_S: np.ndarray, u_S: np.ndarray) -> np.ndarray:
    """[FORMULA: CH2_F04_COORD_TRANS] Tính [u]_B = P(B -> S) * [u]_S."""
    # [FORMULA: CH2_F04_COORD_TRANS] Nhân ma trận chuyển với cột tọa độ [u]_S
    u_S = np.asarray(u_S, dtype=float).reshape(-1, 1)
    m, n = P_B_to_S.shape
    res = np.zeros(m, dtype=float)
    for i in range(m):
        res[i] = float(np.sum(P_B_to_S[i, :] * u_S.ravel()))
    return res


def gram_schmidt(V_cols: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """
    [FORMULA: CH2_F05_GRAM_SCHMIDT]
    Trực chuẩn hóa các vector cột của V_cols thành ma trận trực chuẩn Q (Q^T Q = I).
    """
    V = np.asarray(V_cols, dtype=float)
    m, k = V.shape
    Q = np.zeros((m, k), dtype=float)

    for j in range(k):
        u = V[:, j].copy()
        for i in range(j):
            # [FORMULA: CH2_F05_GRAM_SCHMIDT] Trừ hình chiếu lên các vector đã trực chuẩn: <v_j, u_i> * u_i
            proj_coeff = float(np.sum(V[:, j] * Q[:, i]))
            u = u - proj_coeff * Q[:, i]
        norm_u = vector_norm(u, p=2.0)
        if norm_u < tol:
            raise ValueError(f"Vector thứ {j + 1} phụ thuộc tuyến tính với các vector trước đó.")
        # [FORMULA: CH2_F05_GRAM_SCHMIDT] Chuẩn hóa độ dài về 1: u_j = u'_j / ||u'_j||_2
        Q[:, j] = u / norm_u
    return Q


def gram_schmidt_modified(V_cols: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """
    [FORMULA: CH2_F05_GRAM_SCHMIDT]
    Biến thể Modified Gram-Schmidt (MGS): khử hình chiếu trực tiếp trên vector đang cập nhật u
    để giảm mất mát tính trực giao trên ma trận có số điều kiện lớn.
    """
    V = np.asarray(V_cols, dtype=float)
    m, k = V.shape
    Q = np.zeros((m, k), dtype=float)

    for j in range(k):
        u = V[:, j].copy()
        for i in range(j):
            proj_coeff = float(np.sum(u * Q[:, i]))
            u = u - proj_coeff * Q[:, i]
        norm_u = vector_norm(u, p=2.0)
        if norm_u < tol:
            raise ValueError(f"Vector thứ {j + 1} phụ thuộc tuyến tính với các vector trước đó.")
        Q[:, j] = u / norm_u
    return Q


def check_sylvester(A: np.ndarray, tol: float = 1e-10) -> tuple[bool, list[float]]:
    """
    [FORMULA: CH2_F06_SYLVESTER]
    Kiểm tra tính xác định dương bằng định thức các ma trận con chính góc trái A_k.
    """
    if not _is_symmetric(A, tol):
        return False, []
    n = A.shape[0]
    minors = []
    for k in range(1, n + 1):
        # [FORMULA: CH2_F06_SYLVESTER] Tính det(A_k) của ma trận con k x k góc trên trái
        det_k = _det_gauss(A[:k, :k])
        minors.append(det_k)
    is_pd = all(d > tol for d in minors)
    return is_pd, minors


def cholesky_decomposition(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """
    [FORMULA: CH2_F07_CHOLESKY]
    Khai triển Cholesky A = L * L^T cho ma trận đối xứng xác định dương.
    """
    A = np.asarray(A, dtype=float)
    if not _is_symmetric(A, tol):
        raise ValueError("Ma trận không đối xứng, không thể khai triển Cholesky.")
    n = A.shape[0]
    L = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1):
            s = float(np.sum(L[i, :j] * L[j, :j]))
            if i == j:
                val = A[i, i] - s
                if val <= tol:
                    raise ValueError("Ma trận không xác định dương, không thể khai triển Cholesky.")
                # [FORMULA: CH2_F07_CHOLESKY] Phần tử đường chéo: L_ii = sqrt(A_ii - sum L_ik^2)
                L[i, i] = np.sqrt(val)
            else:
                # [FORMULA: CH2_F07_CHOLESKY] Phần tử dưới đường chéo: L_ij = (A_ij - sum L_ik*L_jk) / L_jj
                L[i, j] = (A[i, j] - s) / L[j, j]
    return L


def matrix_trace(A: np.ndarray) -> float:
    """[FORMULA: CH2_F08_TRACE] Tính vết của ma trận vuông."""
    # [FORMULA: CH2_F08_TRACE] trace(A) = sum a_ii
    return float(sum(A[i, i] for i in range(A.shape[0])))


# ==============================================================================
# HỆ THỐNG PHÂN TÍCH -> ĐỀ XUẤT CÔNG THỨC -> THỰC THI GIẢI (CH2 SOLVER SYSTEM)
# ==============================================================================
class Chapter2SolverSystem:
    """Hệ thống phân tích bài toán Chương 2, đề xuất công thức trước rồi mới giải."""

    def analyze(self, problem: dict) -> dict:
        """Bước 1 & 2: Phân tích đầu vào, kiểm tra điều kiện và chọn danh sách công thức."""
        task = problem["task"]
        plan = {
            "task": task,
            "valid": True,
            "observations": [],
            "formulas": [],
        }

        if task == "change_of_basis":
            B, S = np.asarray(problem["B"], float), np.asarray(problem["S"], float)
            det_B, det_S = _det_gauss(B), _det_gauss(S)
            plan["observations"].append(f"Kích thước không gian: R^{B.shape[0]}.")
            plan["observations"].append(f"det(B*) = {det_B:.4f}, det(S*) = {det_S:.4f}.")
            if abs(det_B) < 1e-10 or abs(det_S) < 1e-10:
                plan["valid"] = False
                plan["observations"].append("LỖI: Một trong hai hệ không phải cơ sở (det = 0).")
            else:
                plan["observations"].append("Cả B và S đều độc lập tuyến tính => Đủ điều kiện làm cơ sở.")
                plan["formulas"].append("CH2_F03_CHANGE_BASIS")
                if "u_S" in problem:
                    plan["formulas"].append("CH2_F04_COORD_TRANS")

        elif task == "gram_schmidt":
            V = np.asarray(problem["V"], float)
            plan["observations"].append(f"Đầu vào gồm {V.shape[1]} vector trong R^{V.shape[0]}.")
            if V.shape[0] == V.shape[1]:
                det_V = _det_gauss(V)
                plan["observations"].append(f"det(V) = {det_V:.4f} => {'Độc lập tuyến tính' if abs(det_V) > 1e-10 else 'Phụ thuộc tuyến tính'}.")
                if abs(det_V) <= 1e-10:
                    plan["valid"] = False
            plan["formulas"].extend(["CH2_F01_NORM_LP", "CH2_F05_GRAM_SCHMIDT"])

        elif task == "positive_definite_cholesky":
            A = np.asarray(problem["A"], float)
            sym = _is_symmetric(A)
            plan["observations"].append(f"Ma trận kích thước {A.shape}, đối xứng: {sym}.")
            if not sym:
                plan["valid"] = False
                plan["observations"].append("LỖI: Ma trận không đối xứng => Không áp dụng Sylvester / Cholesky.")
            else:
                plan["formulas"].extend(["CH2_F06_SYLVESTER", "CH2_F07_CHOLESKY", "CH2_F08_TRACE"])

        else:
            plan["valid"] = False
            plan["observations"].append(f"Chưa hỗ trợ dạng bài toán: {task}")

        return plan

    def run(self, problem: dict) -> dict:
        """Chạy trọn quy trình: In phân tích -> In công thức -> Thực thi giải."""
        print("=" * 72)
        print(f"BÀI TOÁN: {problem.get('title', problem['task'])}")
        print("-" * 72)

        plan = self.analyze(problem)
        print("[1] PHÂN TÍCH BÀI TOÁN:")
        for obs in plan["observations"]:
            print(f"    - {obs}")

        print("[2] CÔNG THỨC PHÙ HỢP ĐƯỢC CHỌN:")
        for fid in plan["formulas"]:
            info = FORMULA_CATALOG[fid]
            print(f"    * [{fid}] {info['name']}")
            print(f"      Công thức: {info['math']}")

        if not plan["valid"]:
            print("[3] DỪNG GIẢI: Bài toán không thỏa điều kiện áp dụng công thức.\n")
            return {"status": "invalid", "plan": plan}

        print("[3] KẾT QUẢ GIẢI:")
        result = {}
        task = problem["task"]

        if task == "change_of_basis":
            B, S = np.asarray(problem["B"], float), np.asarray(problem["S"], float)
            P = change_of_basis_matrix(B, S)
            result["P_B_to_S"] = P
            print("    Ma trận chuyển cơ sở P(B -> S) =\n", np.round(P, 4))
            if "u_S" in problem:
                u_B = transform_coordinates(P, np.asarray(problem["u_S"], float))
                result["u_B"] = u_B
                print("    Tọa độ [u]_B =", np.round(u_B, 4))

        elif task == "gram_schmidt":
            V = np.asarray(problem["V"], float)
            Q = gram_schmidt(V)
            result["Q"] = Q
            print("    Hệ cơ sở trực chuẩn Q (theo cột) =\n", np.round(Q, 4))
            print("    Kiểm chứng trực chuẩn (Q^T @ Q ≈ I):", np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-8))

        elif task == "positive_definite_cholesky":
            A = np.asarray(problem["A"], float)
            is_pd, minors = check_sylvester(A)
            tr = matrix_trace(A)
            result["is_positive_definite"] = is_pd
            result["leading_minors"] = minors
            result["trace"] = tr
            print(f"    Định thức con góc trái (Sylvester): {[round(x, 4) for x in minors]}")
            print(f"    Kết luận xác định dương: {is_pd} | trace(A) = {tr:.4f}")
            if is_pd:
                L = cholesky_decomposition(A)
                result["L"] = L
                print("    Ma trận Cholesky L =\n", np.round(L, 4))
                print("    Kiểm chứng (L @ L^T ≈ A):", np.allclose(L @ L.T, A, atol=1e-8))

        print()
        return {"status": "solved", "plan": plan, "result": result}


if __name__ == "__main__":
    solver = Chapter2SolverSystem()

    problem_1 = {
        "title": "Đổi cơ sở trong R^3 (VD2 - Chương 2)",
        "task": "change_of_basis",
        "B": [[1, 1, 0], [0, 1, 1], [1, 0, 1]],
        "S": [[1, 0, 0], [2, 1, 0], [3, 0, 1]],
        "u_S": [2, -3, 5],
    }
    solver.run(problem_1)

    problem_2 = {
        "title": "Trực chuẩn hóa Gram-Schmidt hệ {(1,1,1), (1,1,0), (0,1,1)}",
        "task": "gram_schmidt",
        "V": [[1, 1, 0], [1, 1, 1], [1, 0, 1]],
    }
    solver.run(problem_2)

    problem_3 = {
        "title": "Kiểm tra Sylvester và khai triển Cholesky ma trận 3x3",
        "task": "positive_definite_cholesky",
        "A": [[4, 2, -2], [2, 10, 2], [-2, 2, 5]],
    }
    solver.run(problem_3)