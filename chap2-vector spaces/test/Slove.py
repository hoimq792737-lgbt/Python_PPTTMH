import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hệ thống Giải Toán ML – Chương 2", layout="wide")


def _det_gauss(A: np.ndarray, tol: float = 1e-12) -> float:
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


def change_of_basis_matrix(B_cols: np.ndarray, S_cols: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """[FORMULA: CH2_F03_CHANGE_BASIS] (B* | S*) -> (I | P)"""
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
    """[FORMULA: CH2_F05_GRAM_SCHMIDT] Trực chuẩn hóa các cột của V."""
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


def check_sylvester(A: np.ndarray, tol: float = 1e-10) -> tuple[bool, list[float]]:
    """[FORMULA: CH2_F06_SYLVESTER] Kiểm tra định thức ma trận con góc trái."""
    minors = [_det_gauss(A[:k, :k]) for k in range(1, A.shape[0] + 1)]
    return all(d > tol for d in minors), minors


def cholesky_decomposition(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """[FORMULA: CH2_F07_CHOLESKY] A = L @ L.T"""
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
    """[FORMULA: CH2_F12_ORTHO_DIAG] Chéo hóa trực giao ma trận đối xứng."""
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


st.title("Hệ thống Phân tích & Giải Toán ML – Chương 2")
st.caption("Quy trình: Nhập dữ liệu -> Phân tích điều kiện -> Đề xuất công thức LaTeX -> Thực thi giải & Kiểm chứng")

with st.sidebar:
    st.header("Cấu hình bài toán")
    task = st.selectbox(
        "Chọn dạng bài toán Chương 2:",
        [
            "1. Đổi cơ sở & Tọa độ vector",
            "2. Trực chuẩn hóa Gram–Schmidt",
            "3. Xác định dương (Sylvester) & Cholesky",
            "4. Chéo hóa trực giao & Lũy thừa A^k",
        ],
    )
    use_sample = st.checkbox("Nạp đề mẫu từ bài giảng", value=True)
    show_oracle = st.checkbox("Bật đối chiếu Oracle (NumPy)", value=True)


def matrix_editor(label: str, default_data: list[list[float]], key: str) -> np.ndarray:
    st.markdown(f"**{label}**")
    df = pd.DataFrame(default_data)
    edited = st.data_editor(df, num_rows="dynamic", key=key, use_container_width=True)
    return edited.to_numpy(dtype=float)


if task == "1. Đổi cơ sở & Tọa độ vector":
    st.subheader("Dạng 1: Đổi cơ sở trong $\\mathbb{R}^n$ (Các vector xếp theo CỘT)")
    col1, col2 = st.columns(2)
    default_B = [[1, 1, 0], [0, 1, 1], [1, 0, 1]] if use_sample else [[1, 0], [0, 1]]
    default_S = [[1, 0, 0], [2, 1, 0], [3, 0, 1]] if use_sample else [[1, 1], [0, 1]]
    default_u = [[2], [-3], [5]] if use_sample else [[1], [1]]

    with col1:
        B = matrix_editor("Ma trận cơ sở B* (mỗi cột là 1 vector)", default_B, "mat_B")
    with col2:
        S = matrix_editor("Ma trận cơ sở S* (mỗi cột là 1 vector)", default_S, "mat_S")
    u_S = matrix_editor("Tọa độ [u]_S (vector cột)", default_u, "vec_u").ravel()

    if st.button("Phân tích & Giải bài toán", type="primary"):
        det_B, det_S = _det_gauss(B), _det_gauss(S)
        st.markdown("### [1] Phân tích đầu vào")
        st.write(f"- Không gian: $\\mathbb{{R}}^{{{B.shape[0]}}}$ | $\\det(B^*) = {det_B:.4f}$, $\\det(S^*) = {det_S:.4f}$")

        if abs(det_B) < 1e-10 or abs(det_S) < 1e-10:
            st.error("Một trong hai hệ không phải cơ sở (định thức bằng 0). Dừng giải.")
        else:
            st.success("Cả B và S đều độc lập tuyến tính -> Đủ điều kiện làm cơ sở.")
            st.markdown("### [2] Công thức phù hợp được chọn")
            st.info("**Tag:** `CH2_F03_CHANGE_BASIS` & `CH2_F04_COORD_TRANS`")
            st.latex(r"(B^* \mid S^*) \xrightarrow{\text{BĐSC hàng}} (I \mid P_{B \to S}), \qquad [u]_B = P_{B \to S} \cdot [u]_S")

            st.markdown("### [3] Kết quả giải")
            P = change_of_basis_matrix(B, S)
            u_B = P @ u_S
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Ma trận chuyển cơ sở $P(B \\to S)$:**")
                st.dataframe(pd.DataFrame(np.round(P, 4)), use_container_width=True)
            with c2:
                st.write("**Tọa độ $[u]_B$:**")
                st.dataframe(pd.DataFrame(np.round(u_B, 4), columns=["[u]_B"]), use_container_width=True)

            if show_oracle:
                P_oracle = np.linalg.inv(B) @ S
                ok = np.allclose(P, P_oracle, atol=1e-8)
                st.caption(f"Oracle Check (`np.linalg.inv(B) @ S`): {'PASS' if ok else 'FAIL'}")

elif task == "2. Trực chuẩn hóa Gram–Schmidt":
    st.subheader("Dạng 2: Trực chuẩn hóa Gram–Schmidt (Mỗi cột là 1 vector)")
    default_V = [[1, 1, 0], [1, 1, 1], [1, 0, 1]] if use_sample else [[1, 1], [0, 1]]
    V = matrix_editor("Ma trận hệ vector V (theo cột)", default_V, "mat_V")

    if st.button("Phân tích & Giải bài toán", type="primary"):
        st.markdown("### [1] Phân tích đầu vào")
        st.write(f"- Hệ gồm **{V.shape[1]} vector** trong $\\mathbb{{R}}^{{{V.shape[0]}}}$.")
        st.markdown("### [2] Công thức phù hợp được chọn")
        st.info("**Tag:** `CH2_F01_NORM_LP` & `CH2_F05_GRAM_SCHMIDT`")
        st.latex(r"u'_k = v_k - \sum_{j=1}^{k-1} \langle v_k, u_j \rangle u_j, \qquad u_k = \frac{u'_k}{\|u'_k\|_2}")

        try:
            Q = gram_schmidt(V)
            st.markdown("### [3] Kết quả giải")
            st.write("**Ma trận hệ trực chuẩn $Q$ (theo cột):**")
            st.dataframe(pd.DataFrame(np.round(Q, 4)), use_container_width=True)
            is_ortho = np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-8)
            st.success(f"Kiểm tra tính trực chuẩn $Q^T Q = I$: {'ĐẠT' if is_ortho else 'CHƯA ĐẠT'}")
            if show_oracle:
                Q_oracle, _ = np.linalg.qr(V)
                st.caption(f"Oracle Check (`np.linalg.qr` - so sánh trị tuyệt đối): {'PASS' if np.allclose(np.abs(Q), np.abs(Q_oracle), atol=1e-8) else 'FAIL'}")
        except ValueError as e:
            st.error(f"Lỗi: {e}")

elif task == "3. Xác định dương (Sylvester) & Cholesky":
    st.subheader("Dạng 3: Tiêu chuẩn Sylvester & Khai triển Cholesky")
    default_A = [[4, 2, -2], [2, 10, 2], [-2, 2, 5]] if use_sample else [[2, 1], [1, 2]]
    A = matrix_editor("Ma trận vuông đối xứng A", default_A, "mat_A_chol")

    if st.button("Phân tích & Giải bài toán", type="primary"):
        sym = _is_symmetric(A)
        st.markdown("### [1] Phân tích đầu vào")
        st.write(f"- Kích thước: `{A.shape}` | Đối xứng ($A = A^T$): **{sym}**")
        if not sym:
            st.error("Ma trận không đối xứng -> Không thể áp dụng Sylvester / Cholesky.")
        else:
            st.markdown("### [2] Công thức phù hợp được chọn")
            st.info("**Tag:** `CH2_F06_SYLVESTER` & `CH2_F07_CHOLESKY`")
            st.latex(r"\det(A_k) > 0 \; (\forall k=1..n) \iff A \succ 0 \implies A = L L^T")

            is_pd, minors = check_sylvester(A)
            st.markdown("### [3] Kết quả giải")
            st.write(f"- Các định thức con góc trái: `{[round(x, 4) for x in minors]}`")
            if is_pd:
                st.success("Kết luận: Ma trận **Xác định dương** -> Tồn tại khai triển Cholesky duy nhất.")
                L = cholesky_decomposition(A)
                st.write("**Ma trận tam giác dưới $L$:**")
                st.dataframe(pd.DataFrame(np.round(L, 4)), use_container_width=True)
                if show_oracle:
                    ok = np.allclose(L, np.linalg.cholesky(A), atol=1e-8)
                    st.caption(f"Oracle Check (`np.linalg.cholesky`): {'PASS' if ok else 'FAIL'}")
            else:
                st.warning("Ma trận **không xác định dương**, không thực hiện khai triển Cholesky.")

elif task == "4. Chéo hóa trực giao & Lũy thừa A^k":
    st.subheader("Dạng 4: Chéo hóa trực giao (Jacobi) & Tính $A^k$")
    default_B = [[3, -2, 0], [-2, 3, 0], [0, 0, 5]] if use_sample else [[2, 1], [1, 2]]
    A = matrix_editor("Ma trận đối xứng thực A", default_B, "mat_A_diag")
    k_pow = st.number_input("Số mũ k muốn tính A^k:", min_value=1, max_value=20, value=4)

    if st.button("Phân tích & Giải bài toán", type="primary"):
        sym = _is_symmetric(A)
        st.markdown("### [1] Phân tích đầu vào")
        st.write(f"- Kích thước: `{A.shape}` | Đối xứng thực: **{sym}**")
        if not sym:
            st.error("Ma trận không đối xứng thực -> Không chéo hóa trực giao được.")
        else:
            st.markdown("### [2] Công thức phù hợp được chọn")
            st.info("**Tag:** `CH2_F12_ORTHO_DIAG`")
            st.latex(r"P^T A P = D = \text{diag}(\lambda_1, \dots, \lambda_n), \qquad A^k = P D^k P^T")

            eigvals, P = jacobi_ortho_diag(A)
            A_k = P @ np.diag(eigvals ** k_pow) @ P.T
            st.markdown("### [3] Kết quả giải")
            st.write("**Trị riêng (giảm dần):**", np.round(eigvals, 4).tolist())
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Ma trận trực giao $P$ (theo cột):**")
                st.dataframe(pd.DataFrame(np.round(P, 4)), use_container_width=True)
            with c2:
                st.write(f"**Lũy thừa $A^{{{k_pow}}}$:**")
                st.dataframe(pd.DataFrame(np.round(A_k, 4)), use_container_width=True)

            if show_oracle:
                w_ora, _ = np.linalg.eigh(A)
                ok_eig = np.allclose(eigvals, w_ora[::-1], atol=1e-8)
                ok_pow = np.allclose(A_k, np.linalg.matrix_power(A, int(k_pow)), atol=1e-6)
                st.caption(f"Oracle Check (`eigh` & `matrix_power`): {'PASS' if (ok_eig and ok_pow) else 'FAIL'}")