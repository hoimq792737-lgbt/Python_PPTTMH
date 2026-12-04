import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hệ thống Giải Toán ML (Chương 1 & 2)", layout="wide")


# ==============================================================================
# CÁC HÀM LÕI TỰ CÀI ĐẶT (CHƯƠNG 1 & CHƯƠNG 2)
# ==============================================================================
def transpose_matrix(A: np.ndarray) -> np.ndarray:
    m, n = A.shape
    res = np.zeros((n, m), dtype=float)
    for i in range(m):
        for j in range(n):
            res[j, i] = A[i, j]
    return res


def matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    m, p = A.shape
    _, n = B.shape
    C = np.zeros((m, n), dtype=float)
    for i in range(m):
        for j in range(n):
            s = 0.0
            for k in range(p):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C


def det_triangular(A: np.ndarray, tol: float = 1e-12) -> float:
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
    return float(((-1.0) ** swaps) * np.prod(np.diag(M)))


def matrix_rank(A: np.ndarray, tol: float = 1e-10) -> int:
    M = np.array(A, dtype=float, copy=True)
    m, n = M.shape
    rank = 0
    for col in range(n):
        if rank >= m:
            break
        pivot = rank + int(np.argmax(np.abs(M[rank:, col])))
        if abs(M[pivot, col]) < tol:
            continue
        if pivot != rank:
            M[[rank, pivot]] = M[[pivot, rank]]
        for row in range(rank + 1, m):
            M[row, col:] -= (M[row, col] / M[rank, col]) * M[rank, col:]
        rank += 1
    return rank


def gauss_jordan_inverse(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    n = A.shape[0]
    aug = np.hstack([A.astype(float).copy(), np.eye(n, dtype=float)])
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(aug[col:, col])))
        if abs(aug[pivot, col]) < tol:
            raise ValueError("Ma trận suy biến (det = 0), không khả nghịch.")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        aug[col] /= aug[col, col]
        for row in range(n):
            if row != col:
                aug[row] -= aug[row, col] * aug[col]
    return aug[:, n:]


def change_of_basis_matrix(B_cols: np.ndarray, S_cols: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    n = B_cols.shape[0]
    aug = np.hstack([B_cols.astype(float).copy(), S_cols.astype(float).copy()])
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(aug[col:, col])))
        if abs(aug[pivot, col]) < tol:
            raise ValueError("Hệ B không độc lập tuyến tính.")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        aug[col] /= aug[col, col]
        for row in range(n):
            if row != col:
                aug[row] -= aug[row, col] * aug[col]
    return aug[:, n:]


def gram_schmidt(V_cols: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    V = np.asarray(V_cols, dtype=float)
    m, k = V.shape
    Q = np.zeros((m, k), dtype=float)
    for j in range(k):
        u = V[:, j].copy()
        for i in range(j):
            u -= float(np.sum(V[:, j] * Q[:, i])) * Q[:, i]
        norm_u = float(np.sqrt(np.sum(u ** 2)))
        if norm_u < tol:
            raise ValueError(f"Vector cột {j + 1} phụ thuộc tuyến tính.")
        Q[:, j] = u / norm_u
    return Q


def cholesky_decomposition(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    n = A.shape[0]
    L = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1):
            s = float(np.sum(L[i, :j] * L[j, :j]))
            if i == j:
                val = A[i, i] - s
                if val <= tol:
                    raise ValueError("Ma trận không xác định dương.")
                L[i, i] = np.sqrt(val)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]
    return L


def jacobi_ortho_diag(A: np.ndarray, tol: float = 1e-10, max_iter: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    D = np.array(A, dtype=float, copy=True)
    n = D.shape[0]
    P = np.eye(n, dtype=float)
    for _ in range(max_iter):
        off = np.abs(np.triu(D, k=1))
        p, q = divmod(int(np.argmax(off)), n)
        if off[p, q] < tol:
            break
        tau = (D[q, q] - D[p, p]) / (2.0 * D[p, q])
        t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + np.sqrt(1.0 + tau * tau))
        c = 1.0 / np.sqrt(1.0 + t * t)
        s = t * c
        G = np.eye(n, dtype=float)
        G[p, p], G[q, q], G[p, q], G[q, p] = c, c, s, -s
        D = G.T @ D @ G
        P = P @ G
    eigvals = np.diag(D)
    order = np.argsort(eigvals)[::-1]
    return eigvals[order], P[:, order]


def matrix_editor(label: str, default_data: list, key: str) -> np.ndarray:
    st.markdown(f"**{label}**")
    df = pd.DataFrame(default_data)
    edited = st.data_editor(df, num_rows="dynamic", key=key, use_container_width=True)
    return edited.to_numpy(dtype=float)


# ==============================================================================
# GIAO DIỆN CHÍNH THỐNG NHẤT (CHƯƠNG 1 + CHƯƠNG 2)
# ==============================================================================
st.title("Hệ thống Phân tích & Giải Toán ML (Chương 1 & Chương 2)")
st.caption("Quy trình: Chọn Chương & Dạng bài -> Nhập dữ liệu -> Đề xuất công thức -> Tự giải & Kiểm chứng Oracle")

with st.sidebar:
    st.header("Điều hướng")
    chapter = st.radio("Chọn Chương:", ["Chương 1: Ma trận – Định thức", "Chương 2: Không gian Vector & Ánh xạ"])
    use_sample = st.checkbox("Nạp đề mẫu", value=True)
    show_oracle = st.checkbox("Bật đối chiếu Oracle (NumPy)", value=True)


# ==============================================================================
# PHẦN CHƯƠNG 1
# ==============================================================================
if chapter == "Chương 1: Ma trận – Định thức":
    task1 = st.sidebar.selectbox(
        "Chọn dạng bài Chương 1:",
        [
            "1. Phép toán, Định thức, Hạng & Nghịch đảo",
            "2. Ứng dụng ML: Hồi quy tuyến tính (Normal Equation)",
        ],
    )

    if task1 == "1. Phép toán, Định thức, Hạng & Nghịch đảo":
        st.subheader("Chương 1 – Bài cơ bản: Nhân ma trận, Chuyển vị, Định thức, Hạng & $A^{-1}$")
        c1, c2 = st.columns(2)
        def_A = [[1, 2], [3, 4]] if use_sample else [[1, 0], [0, 1]]
        def_B = [[2, 0], [1, 2]] if use_sample else [[1, 0], [0, 1]]
        with c1:
            A = matrix_editor("Ma trận A", def_A, "ch1_A")
        with c2:
            B = matrix_editor("Ma trận B", def_B, "ch1_B")

        if st.button("Phân tích & Giải Chương 1", type="primary"):
            st.markdown("### [1] Công thức áp dụng")
            st.info("**Tag:** `CH1_F01`, `CH1_F04`, `CH1_F08`, `CH1_F09`, `CH1_F10`")
            st.latex(r"C = AB,\quad A^T,\quad \det(A),\quad \text{rank}(A),\quad (A \mid I) \to (I \mid A^{-1})")

            st.markdown("### [2] Kết quả giải")
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                if A.shape[1] == B.shape[0]:
                    AB = matrix_multiply(A, B)
                    st.write(r"**Tích $A \cdot B$:**")
                    st.dataframe(pd.DataFrame(np.round(AB, 4)), use_container_width=True)
                else:
                    st.warning("Không thể nhân A và B do kích thước không khớp.")
                st.write("**Chuyển vị $A^T$:**")
                st.dataframe(pd.DataFrame(np.round(transpose_matrix(A), 4)), use_container_width=True)

            with col_r2:
                rA = matrix_rank(A)
                st.write(f"**Hạng $\\text{{rank}}(A)$:** `{rA}`")
                if A.shape[0] == A.shape[1]:
                    dA = det_triangular(A)
                    st.write(f"**Định thức $\\det(A)$:** `{dA:.4f}`")
                    try:
                        invA = gauss_jordan_inverse(A)
                        st.write("**Nghịch đảo $A^{-1}$ (Gauss–Jordan):**")
                        st.dataframe(pd.DataFrame(np.round(invA, 4)), use_container_width=True)
                        if show_oracle:
                            ok = np.allclose(invA, np.linalg.inv(A), atol=1e-8)
                            st.caption(f"Oracle Check (`np.linalg.inv`): {'PASS' if ok else 'FAIL'}")
                    except ValueError as e:
                        st.error(str(e))
                else:
                    st.info("Ma trận A không vuông nên không có định thức và nghịch đảo.")

    else:
        st.subheader("Chương 1 – Ứng dụng ML: Hồi quy tuyến tính bằng Phương trình chuẩn")
        def_data = [[0, 1], [1, 3], [2, 5]] if use_sample else [[1, 2], [2, 4]]
        data = matrix_editor("Bảng dữ liệu (Cột 0: đặc trưng x, Cột cuối: nhãn y)", def_data, "ch1_ml")
        x_pred_val = st.number_input("Nhập giá trị x cần dự đoán y_hat:", value=3.0)

        if st.button("Huấn luyện & Dự đoán", type="primary"):
            X_raw = data[:, :-1]
            y = data[:, -1:]
            X = np.hstack([np.ones((X_raw.shape[0], 1)), X_raw])

            st.markdown("### [1] Công thức áp dụng (`CH1_F13_OLS_NORMAL`)")
            st.latex(r"\beta = (X^T X)^{-1} X^T y, \qquad \hat{y} = X_{\text{new}} \beta")

            try:
                Xt = transpose_matrix(X)
                beta = matrix_multiply(gauss_jordan_inverse(matrix_multiply(Xt, X)), matrix_multiply(Xt, y)).ravel()
                y_hat = float(beta[0] + beta[1] * x_pred_val) if len(beta) == 2 else float(np.dot(beta, np.r_[1.0, [x_pred_val] * (len(beta) - 1)]))

                st.markdown("### [2] Kết quả giải")
                st.success(f"Trọng số tìm được $\\beta$: `{np.round(beta, 4).tolist()}`")
                st.metric(label=f"Dự đoán $\\hat{{y}}$ tại x = {x_pred_val}", value=f"{y_hat:.4f}")

                if show_oracle:
                    beta_ora, *_ = np.linalg.lstsq(X, y.ravel(), rcond=None)
                    ok = np.allclose(beta, beta_ora, atol=1e-8)
                    st.caption(f"Oracle Check (`np.linalg.lstsq`): {'PASS' if ok else 'FAIL'}")
            except ValueError as e:
                st.error(f"Lỗi: {e}")


# ==============================================================================
# PHẦN CHƯƠNG 2
# ==============================================================================
else:
    task2 = st.sidebar.selectbox(
        "Chọn dạng bài Chương 2:",
        [
            "1. Đổi cơ sở & Tọa độ vector",
            "2. Trực chuẩn hóa Gram–Schmidt",
            "3. Xác định dương (Sylvester) & Cholesky",
            "4. Chéo hóa trực giao & Lũy thừa A^k",
        ],
    )

    if task2 == "1. Đổi cơ sở & Tọa độ vector":
        st.subheader("Chương 2 – Đổi cơ sở trong $\\mathbb{R}^n$ (Các vector xếp theo CỘT)")
        c1, c2 = st.columns(2)
        def_B = [[1, 1, 0], [0, 1, 1], [1, 0, 1]] if use_sample else [[1, 0], [0, 1]]
        def_S = [[1, 0, 0], [2, 1, 0], [3, 0, 1]] if use_sample else [[1, 1], [0, 1]]
        def_u = [[2], [-3], [5]] if use_sample else [[1], [1]]
        with c1:
            B = matrix_editor("Cơ sở B* (theo cột)", def_B, "ch2_B")
        with c2:
            S = matrix_editor("Cơ sở S* (theo cột)", def_S, "ch2_S")
        u_S = matrix_editor("Tọa độ [u]_S", def_u, "ch2_u").ravel()

        if st.button("Phân tích & Giải Chương 2", type="primary"):
            st.latex(r"(B^* \mid S^*) \to (I \mid P_{B \to S}), \qquad [u]_B = P_{B \to S} \cdot [u]_S")
            try:
                P = change_of_basis_matrix(B, S)
                u_B = P @ u_S
                st.dataframe(pd.DataFrame(np.round(P, 4)), use_container_width=True)
                st.success(f"Tọa độ $[u]_B$: `{np.round(u_B, 4).tolist()}`")
                if show_oracle:
                    ok = np.allclose(P, np.linalg.inv(B) @ S, atol=1e-8)
                    st.caption(f"Oracle Check: {'PASS' if ok else 'FAIL'}")
            except ValueError as e:
                st.error(str(e))

    elif task2 == "2. Trực chuẩn hóa Gram–Schmidt":
        st.subheader("Chương 2 – Trực chuẩn hóa Gram–Schmidt (Mỗi cột là 1 vector)")
        def_V = [[1, 1, 0], [1, 1, 1], [1, 0, 1]] if use_sample else [[1, 1], [0, 1]]
        V = matrix_editor("Ma trận hệ vector V (theo cột)", def_V, "ch2_V")

        if st.button("Phân tích & Giải Chương 2", type="primary"):
            st.latex(r"u'_k = v_k - \sum_{j<k} \langle v_k, u_j \rangle u_j, \qquad u_k = \frac{u'_k}{\|u'_k\|_2}")
            try:
                Q = gram_schmidt(V)
                st.dataframe(pd.DataFrame(np.round(Q, 4)), use_container_width=True)
                st.success(f"Kiểm tra $Q^T Q = I$: {np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-8)}")
            except ValueError as e:
                st.error(str(e))

    elif task2 == "3. Xác định dương (Sylvester) & Cholesky":
        st.subheader("Chương 2 – Tiêu chuẩn Sylvester & Khai triển Cholesky")
        def_A = [[4, 2, -2], [2, 10, 2], [-2, 2, 5]] if use_sample else [[2, 1], [1, 2]]
        A = matrix_editor("Ma trận vuông đối xứng A", def_A, "ch2_A_chol")

        if st.button("Phân tích & Giải Chương 2", type="primary"):
            st.latex(r"\det(A_k) > 0 \; (\forall k=1..n) \iff A \succ 0 \implies A = L L^T")
            if not np.allclose(A, A.T, atol=1e-10):
                st.error("Ma trận không đối xứng.")
            else:
                minors = [det_triangular(A[:k, :k]) for k in range(1, A.shape[0] + 1)]
                st.write(f"Định thức con góc trái: `{[round(x, 4) for x in minors]}`")
                if all(d > 1e-10 for d in minors):
                    L = cholesky_decomposition(A)
                    st.dataframe(pd.DataFrame(np.round(L, 4)), use_container_width=True)
                    if show_oracle:
                        st.caption(f"Oracle Check (`np.linalg.cholesky`): {'PASS' if np.allclose(L, np.linalg.cholesky(A), atol=1e-8) else 'FAIL'}")
                else:
                    st.warning("Ma trận không xác định dương.")

    else:
        st.subheader("Chương 2 – Chéo hóa trực giao (Jacobi) & Tính $A^k$")
        def_B = [[3, -2, 0], [-2, 3, 0], [0, 0, 5]] if use_sample else [[2, 1], [1, 2]]
        A = matrix_editor("Ma trận đối xứng thực A", def_B, "ch2_A_diag")
        k_pow = st.number_input("Số mũ k:", min_value=1, max_value=20, value=4)

        if st.button("Phân tích & Giải Chương 2", type="primary"):
            st.latex(r"P^T A P = D, \qquad A^k = P D^k P^T")
            if not np.allclose(A, A.T, atol=1e-10):
                st.error("Ma trận không đối xứng thực.")
            else:
                eigvals, P = jacobi_ortho_diag(A)
                A_k = P @ np.diag(eigvals ** k_pow) @ P.T
                st.write("**Trị riêng:**", np.round(eigvals, 4).tolist())
                c1, c2 = st.columns(2)
                with c1:
                    st.write("**Ma trận trực giao P:**")
                    st.dataframe(pd.DataFrame(np.round(P, 4)), use_container_width=True)
                with c2:
                    st.write(f"**$A^{{{k_pow}}}$:**")
                    st.dataframe(pd.DataFrame(np.round(A_k, 4)), use_container_width=True)