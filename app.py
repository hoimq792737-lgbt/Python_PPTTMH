"""Hệ thống Phân tích, Giải Toán & Kiểm chứng Oracle (Chương 1, 2, 3, 4, 5, 6).

Toàn bộ thuật toán lõi và bài toán đã được gom về cụm module `solvers/`:
- solvers/ch1_linear_algebra.py
- solvers/ch2_vector_spaces.py
- solvers/ch3_matrix_calculus.py
- solvers/ch4_probability.py
- solvers/ch5_optimization.py
- solvers/ch6_estimation.py
- solvers/runner.py

Chạy ứng dụng:
    streamlit run app.py
"""

from __future__ import annotations

import math
from typing import Any, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import CategoricalNB
import streamlit as st
import sympy as sp

from solvers import (
    CHAPTER_METADATA,
    ch1_linear_algebra as ch1,
    ch2_vector_spaces as ch2,
    ch3_matrix_calculus as ch3,
    ch4_probability as ch4,
    ch5_optimization as ch5,
    ch6_estimation as ch6,
)
from solvers.runner import run_all_checks

st.set_page_config(
    page_title="Hệ thống Giải Toán ML (Chương 1, 2, 3, 4, 5, 6)",
    page_icon="📐",
    layout="wide",
)


# ==============================================================================
# HÀM TIỆN ÍCH GIAO DIỆN
# ==============================================================================
def matrix_editor(
    label: str,
    default_data: List[List[float]],
    key: str,
    columns: Sequence[str] | None = None,
    dynamic_rows: bool = True,
) -> np.ndarray:
    st.markdown(f"**{label}**")
    df = pd.DataFrame(default_data, columns=columns) if columns else pd.DataFrame(default_data)
    edited = st.data_editor(
        df,
        num_rows="dynamic" if dynamic_rows else "fixed",
        key=key,
    )
    cleaned = edited.dropna(how="all")
    return cleaned.to_numpy(dtype=float)


def show_matrix(mat: np.ndarray, title: str | None = None, decimals: int = 4) -> None:
    if title:
        st.markdown(f"**{title}**")
    arr = np.asarray(mat)
    if np.iscomplexobj(arr):
        df = pd.DataFrame(np.vectorize(lambda z: f"{z.real:.{decimals}f}{z.imag:+.{decimals}f}j")(arr))
    else:
        arr_2d = arr.reshape(-1, 1) if arr.ndim == 1 else arr
        df = pd.DataFrame(np.round(arr_2d, decimals))
    st.dataframe(df)


def parse_number_list(text: str, as_int: bool = False) -> List[Any]:
    tokens = [t.strip() for t in text.replace(";", ",").replace("\n", ",").split(",") if t.strip()]
    if not tokens:
        raise ValueError("Danh sách số không được để trống.")
    return [int(float(t)) if as_int else float(t) for t in tokens]


def oracle_caption(label: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    suffix = f" — {detail}" if detail else ""
    if ok:
        st.success(f"Oracle Check (`{label}`): **{status}**{suffix}")
    else:
        st.error(f"Oracle Check (`{label}`): **{status}**{suffix}")


# ==============================================================================
# 0. TỔNG QUAN & CHẠY THỬ TOÀN BỘ SOURCE
# ==============================================================================
def render_overview() -> None:
    st.header("Tổng quan cụm `solvers/` & Kiểm chứng toàn bộ Source")
    st.markdown(
        "Toàn bộ các file `.py` của cả **6 chương** trong repository đã được gom thành **1 cụm module thống nhất "
        "trong thư mục `solvers/`** (loại bỏ các file trùng lặp, chuẩn hóa chữ ký hàm) "
        "và kết nối trực tiếp lên `app.py` để chạy thử tương tác."
    )

    rows = []
    for meta in CHAPTER_METADATA:
        rows.append(
            {
                "Chương": meta["title"],
                "Module hợp nhất": meta["module"],
                "Số file gốc gom lại": len(meta["sources"]),
                "Các file nguồn gốc": ", ".join(meta["sources"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.divider()
    st.subheader("Chạy thử & Đối chiếu Oracle toàn bộ 6 Chương")
    st.caption(
        "Chạy tự động 12 nhóm bài toán phủ đủ Chương 1, 2, 3, 4, 5, 6 và đối chiếu với "
        "NumPy, SciPy, SymPy, KKT và scikit-learn."
    )
    if st.button("Chạy kiểm chứng toàn bộ Source (12/12 nhóm bài)", type="primary", key="btn_run_all"):
        with st.spinner("Đang chạy kiểm chứng toàn bộ cụm solvers/..."):
            results = run_all_checks()

        n_pass = sum(1 for r in results if r.passed)
        total_ms = sum(r.duration_ms for r in results)
        c1, c2, c3 = st.columns(3)
        c1.metric("Kết quả kiểm chứng", f"{n_pass} / {len(results)} ĐẠT")
        c2.metric("Tỷ lệ PASS", f"{(100.0 * n_pass / len(results)):.0f}%")
        c3.metric("Tổng thời gian thực thi", f"{total_ms:.1f} ms")

        table = pd.DataFrame(
            [
                {
                    "Trạng thái": "PASS" if r.passed else "FAIL",
                    "Chương": r.chapter,
                    "Nhóm bài toán": r.task_name,
                    "Thời gian (ms)": round(r.duration_ms, 2),
                    "Kết quả chính": r.summary,
                    "Đối chiếu Oracle": r.oracle_detail,
                }
                for r in results
            ]
        )
        st.dataframe(table, hide_index=True)
        if n_pass == len(results):
            st.success("Tất cả 12/12 nhóm bài toán thuộc 6 chương đều PASS kiểm chứng Oracle!")
        else:
            st.error("Có nhóm bài toán chưa đạt, xem chi tiết trong bảng trên.")

    st.divider()
    st.subheader("Tra cứu nhanh Kho công thức (Formula Catalog)")
    catalog_map = {
        "Chương 1: Ma trận – Định thức": ch1.FORMULA_CATALOG_CH1,
        "Chương 2: Không gian Vector & Ánh xạ": ch2.FORMULA_CATALOG_CH2,
        "Chương 3: Giải tích Ma trận": ch3.FORMULA_CATALOG_CH3,
        "Chương 4: Tổ hợp & Xác suất": ch4.FORMULA_CATALOG_CH4,
        "Chương 5: Các bài toán Tối ưu": ch5.FORMULA_CATALOG_CH5,
        "Chương 6: Thống kê & Ước lượng": ch6.FORMULA_CATALOG_CH6,
    }
    picked = st.selectbox("Chọn kho công thức:", list(catalog_map.keys()), key="overview_cat")
    for fid, info in catalog_map[picked].items():
        with st.expander(f"`{fid}` — {info['name']}", expanded=False):
            st.latex(info["math"])


# ==============================================================================
# 1. CHƯƠNG 1: MA TRẬN – ĐỊNH THỨC
# ==============================================================================
def render_ch1(use_sample: bool, show_oracle: bool) -> None:
    task = st.sidebar.selectbox(
        "Chọn dạng bài Chương 1:",
        [
            "1. Phép toán, Nhận dạng, Định thức, Hạng & Nghịch đảo",
            "2. Hệ phương trình tuyến tính Ax = b (Kronecker–Capelli)",
            "3. Bài giảng & Bài tự đặt (PT ma trận, A(m) 3×3 & 4×4)",
            "4. Ứng dụng ML: Hồi quy Phương trình chuẩn & Benchmark",
        ],
    )

    if task.startswith("1."):
        st.subheader("Chương 1 – Phép toán ma trận, Nhận dạng, Định thức, Hạng & Nghịch đảo")
        def_A = [[1, 2, -1], [1, 2, 1], [2, 3, 0]] if use_sample else [[1, 2], [3, 4]]
        def_B = [[2, 0, 1], [1, 2, 0], [0, -1, 3]] if use_sample else [[2, 0], [1, 2]]
        c1, c2 = st.columns(2)
        with c1:
            A = matrix_editor("Ma trận A", def_A, "ch1_t1_A")
        with c2:
            B = matrix_editor("Ma trận B", def_B, "ch1_t1_B")
        k_pow = st.number_input("Số mũ k để tính A^k:", min_value=0, max_value=15, value=3, key="ch1_pow")

        if st.button("Phân tích & Giải Chương 1", type="primary", key="btn_ch1_1"):
            try:
                st.latex(r"A+B,\quad AB,\quad A^T,\quad A^k,\quad \det(A),\quad \operatorname{rank}(A),\quad A^{-1}")
                types = ch1.classify_matrix_types(A)
                active_types = [k for k, v in types.items() if v]
                st.info(f"**Nhận dạng ma trận A:** `{active_types if active_types else ['ma trận tổng quát']}`")

                col1, col2 = st.columns(2)
                with col1:
                    if A.shape == B.shape:
                        show_matrix(ch1.add(A, B), "Tổng A + B:")
                    if A.shape[1] == B.shape[0]:
                        AB = ch1.multiply(A, B)
                        show_matrix(AB, "Tích A · B:")
                        if show_oracle:
                            oracle_caption("A @ B", bool(np.allclose(AB, A @ B, atol=1e-9)))
                    else:
                        st.warning("Không thể nhân A và B do số cột A ≠ số hàng B.")
                    show_matrix(ch1.transpose(A), "Chuyển vị A^T:")

                with col2:
                    steps: List[str] = []
                    U, pivots, swaps = ch1.row_echelon_form(A, steps=steps)
                    rk = len(pivots)
                    st.write(f"**Hạng rank(A):** `{rk}` | **Cột pivot (từ 1):** `{[p + 1 for p in pivots]}` | **Số đổi hàng:** `{swaps}`")
                    with st.expander("Xem từng bước khử Gauss đưa về dạng bậc thang"):
                        for i, s in enumerate(steps, 1):
                            st.write(f"Bước {i}: {s}")
                        show_matrix(U, "Dạng bậc thang A*:")

                    if A.shape[0] == A.shape[1]:
                        d_gauss = float(ch1.det_gauss(A))
                        msg = f"**det_gauss(A):** `{d_gauss:.6f}`"
                        if A.shape[0] <= 8:
                            d_lap = float(ch1.det_laplace(A))
                            msg += f" | **det_laplace(A):** `{d_lap:.6f}`"
                        st.write(msg)
                        show_matrix(ch1.matrix_power(A, int(k_pow)), f"Lũy thừa A^{int(k_pow)}:")
                        try:
                            inv_gj = ch1.inverse_gj(A)
                            inv_adj = ch1.inverse_adj(A)
                            res_err = ch1.inverse_residual(A, inv_gj)
                            show_matrix(inv_gj, "Nghịch đảo A⁻¹ (Gauss–Jordan):")
                            with st.expander("Xem thêm Ma trận phụ hợp adj(A) & A⁻¹ = adj(A)/det(A)"):
                                show_matrix(ch1.adjugate(A), "adj(A) = C^T:")
                                show_matrix(inv_adj, "A⁻¹ (adj/det):")
                            st.caption(f"Sai số dư max|A·A⁻¹ − I| = `{res_err:.2e}`")
                            if show_oracle:
                                inv_np = np.linalg.inv(A)
                                oracle_caption(
                                    "np.linalg.inv & det",
                                    bool(np.allclose(inv_gj, inv_np, atol=1e-8) and np.isclose(d_gauss, np.linalg.det(A))),
                                    f"|GJ - NumPy|_max = {np.max(np.abs(inv_gj - inv_np)):.2e}",
                                )
                        except ch1.SingularMatrixError as exc:
                            st.error(str(exc))
                    else:
                        st.info("Ma trận A không vuông nên không có định thức, lũy thừa và nghịch đảo.")
            except Exception as exc:
                st.error(f"Lỗi: {exc}")

    elif task.startswith("2."):
        st.subheader("Chương 1 – Phân loại & Giải hệ Ax = b (Kronecker–Capelli + Gauss–Jordan)")
        def_A = [[1, 1, 0, 1], [1, 2, 1, 0], [0, 1, 3, 1], [1, 0, 1, 3]] if use_sample else [[2, 1], [1, 3]]
        def_b = [[4], [4], [0], [3]] if use_sample else [[5], [5]]
        c1, c2 = st.columns([3, 1])
        with c1:
            A = matrix_editor("Ma trận hệ số A (m × n)", def_A, "ch1_t2_A")
        with c2:
            b = matrix_editor("Vế phải b (m × 1)", def_b, "ch1_t2_b").ravel()

        if st.button("Phân loại & Giải hệ Ax = b", type="primary", key="btn_ch1_2"):
            try:
                info = ch1.classify_linear_system(A, b)
                status_vi = {
                    "unique": "Nghiệm duy nhất (rank A = rank(A|b) = n)",
                    "infinite": "Vô số nghiệm (rank A = rank(A|b) < n)",
                    "none": "Vô nghiệm (rank A < rank(A|b))",
                }[info.status]
                st.info(
                    f"**Kết luận:** {status_vi} — `rank(A) = {info.rank_A}`, "
                    f"`rank(A|b) = {info.rank_Ab}`, `số ẩn n = {info.n_unknowns}`"
                )
                if info.status == "unique" and A.shape[0] == A.shape[1]:
                    x = ch1.solve_gj(A, b)
                    show_matrix(x, "Nghiệm x (Gauss–Jordan):")
                    if show_oracle:
                        x_np = np.linalg.solve(A, b)
                        oracle_caption(
                            "np.linalg.solve",
                            bool(np.allclose(x, x_np, atol=1e-9)),
                            f"max|x - x_np| = {np.max(np.abs(x - x_np)):.2e}",
                        )
            except Exception as exc:
                st.error(f"Lỗi: {exc}")

    elif task.startswith("3."):
        st.subheader("Chương 1 – Bài giảng (Bài 3, Bài 4) & Bài cơ bản tự đặt (4×4 có tham số m)")
        tab_a, tab_b, tab_c = st.tabs(
            ["Bài 3: Tham số A(m) 3×3", "Bài 4: PT ma trận (X − A)Aᵀ = B", "Bài tự đặt: A(m) 4×4"]
        )
        with tab_a:
            st.latex(r"A(m) = \begin{pmatrix}1 & 1 & m\\ 1 & m & 1\\ m & 1 & 1\end{pmatrix},\quad \det A(m) = -m^3 + 3m - 2 = -(m-1)^2(m+2)")
            if st.button("Chạy Bài giảng 3", type="primary", key="btn_ch1_p3"):
                res = ch1.solve_parametric_3x3()
                st.write(f"**Hệ số đa thức nội suy (c0..c3):** `{res['coeffs'].tolist()}`")
                st.write(f"**Nghiệm det = 0:** `{np.round(res['roots'], 4).tolist()}` ⇒ Khả nghịch khi `m ≠ 1` và `m ≠ -2`.")
                df_t = pd.DataFrame(
                    [{"m": m, "det A(m)": round(v[0], 4), "Trạng thái": v[1]} for m, v in res["table"].items()]
                )
                st.dataframe(df_t, hide_index=True)

        with tab_b:
            st.latex(r"(X - A)A^T = B \iff X = B(A^T)^{-1} + A")
            c1, c2 = st.columns(2)
            with c1:
                A4 = matrix_editor("Ma trận A", [[2, 1, 0], [0, 3, 1], [1, 0, 2]], "ch1_p4_A")
            with c2:
                B4 = matrix_editor("Ma trận B", [[1, 2, 3], [0, 1, 4], [5, 6, 0]], "ch1_p4_B")
            if st.button("Giải (X − A)Aᵀ = B", type="primary", key="btn_ch1_p4"):
                try:
                    res = ch1.solve_matrix_equation_XA_At_B(A4, B4)
                    st.write(f"`det(A) = {res['det_A']:.4f}` | Sai số kiểm tra `max|(X-A)A^T - B| = {res['residual']:.2e}`")
                    show_matrix(res["X"], "Nghiệm ma trận X:")
                    if show_oracle:
                        X_np = B4 @ np.linalg.inv(A4.T) + A4
                        oracle_caption("B @ inv(A.T) + A", bool(np.allclose(res["X"], X_np, atol=1e-10)))
                except Exception as exc:
                    st.error(str(exc))

        with tab_c:
            st.latex(r"A(m)=\begin{pmatrix}1&1&0&1\\1&2&1&0\\0&1&3&1\\1&0&1&m\end{pmatrix},\quad \det A(m)=2m-8")
            if st.button("Chạy Bài tự đặt 4×4", type="primary", key="btn_ch1_p_custom"):
                r = ch1.solve_parametric_4x4()
                st.success(f"Nội suy: `det A(m) = {r['alpha']:g}·m + ({r['beta']:g})` ⇒ Suy biến tại **`m = {r['m0']:g}`**")
                st.write(f"- Với `m = 3`: `{r['info_unique']}` | Nghiệm `x = {np.round(r['x3'], 4).tolist()}`")
                st.write(f"- Với `m = 4` (vế phải tương thích `b`): `{r['info_infinite']}` | Vector nhân `v = {np.round(r['null_vector'], 4).tolist()}`")
                st.write(f"- Với `m = 4` (vế phải `b' = b + y`): `{r['info_none']}`")

    else:
        st.subheader("Chương 1 – Hồi quy Tuyến tính (Phương trình chuẩn) & Benchmark Định thức")
        tab_reg, tab_bench = st.tabs(["Hồi quy Phương trình chuẩn & Conditioning", "Benchmark Laplace O(n!) vs Gauss O(n³)"])
        with tab_reg:
            mode = st.radio("Nguồn dữ liệu:", ["Dữ liệu 12 căn nhà (seed=2026)", "Tự nhập bảng (x, y)"], horizontal=True)
            if mode.startswith("Dữ liệu"):
                X_reg, y_reg = ch1.make_house_price_data()
                df_h = pd.DataFrame({"Diện tích (m²)": X_reg[:, 1], "Khoảng cách (km)": X_reg[:, 2], "Giá (tỷ)": y_reg})
                st.dataframe(df_h, hide_index=True)
                c1, c2 = st.columns(2)
                area_new = c1.number_input("Diện tích cần dự đoán (m²):", value=75.0)
                dist_new = c2.number_input("Khoảng cách trung tâm (km):", value=5.0)
                X_new = np.array([[1.0, area_new, dist_new]])
            else:
                raw_reg = matrix_editor("Cột 0..d-1: đặc trưng x, Cột cuối: nhãn y", [[0, 1], [1, 3], [2, 5], [3, 7]], "ch1_reg_custom")
                X_reg = np.hstack([np.ones((raw_reg.shape[0], 1)), raw_reg[:, :-1]])
                y_reg = raw_reg[:, -1]
                x_val = st.number_input("Giá trị đặc trưng x mới:", value=4.0)
                X_new = np.array([[1.0] + [x_val] * (X_reg.shape[1] - 1)])

            if st.button("Huấn luyện Normal Equation & Thí nghiệm Conditioning", type="primary", key="btn_ch1_reg"):
                try:
                    w = ch1.fit_normal_equations(X_reg, y_reg)
                    y_hat = ch1.predict_linear(X_reg, w)
                    y_pred = float(ch1.predict_linear(X_new, w)[0])
                    rmse = float(np.sqrt(np.mean((y_reg - y_hat) ** 2)))
                    r2 = ch1.r_squared(y_reg, y_hat)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Dự đoán ŷ", f"{y_pred:.4f}")
                    m2.metric("RMSE (train)", f"{rmse:.4f}")
                    m3.metric("R²", f"{r2:.4f}")
                    st.write(f"**Trọng số `w = (X^T X)^-1 X^T y`:** `{np.round(w, 6).tolist()}`")
                    if show_oracle:
                        w_ref = np.linalg.lstsq(X_reg, y_reg, rcond=None)[0]
                        oracle_caption(
                            "np.linalg.lstsq",
                            bool(np.allclose(w, w_ref, atol=1e-8)),
                            f"max|w - w_lstsq| = {np.max(np.abs(w - w_ref)):.2e}",
                        )
                    st.markdown("**Thí nghiệm số điều kiện `cond(XᵀX) ≈ cond(X)²` (hồi quy đa thức bậc 1..8):**")
                    cond_rows = ch1.conditioning_experiment(max_degree=8)
                    st.dataframe(pd.DataFrame(cond_rows), hide_index=True)
                except Exception as exc:
                    st.error(str(exc))

        with tab_bench:
            max_lap = st.slider("Kích thước tối đa đo Laplace O(n!):", 4, 8, 7)
            if st.button("Chạy Benchmark Laplace vs Gauss", type="primary", key="btn_ch1_bench"):
                rows = ch1.benchmark_determinant_methods(max_laplace=max_lap, extra_gauss_sizes=(15, 25, 40))
                st.dataframe(pd.DataFrame(rows), hide_index=True)
                fig, ax = plt.subplots(figsize=(7.5, 4.0))
                lap_pts = [(r["n"], r["t_laplace"]) for r in rows if r["t_laplace"] is not None]
                gau_pts = [(r["n"], r["t_gauss"]) for r in rows]
                ax.semilogy(*zip(*lap_pts), "ro-", label="Laplace O(n!)")
                ax.semilogy(*zip(*gau_pts), "bs-", label="Gauss O(n³)")
                ax.set_xlabel("Cỡ ma trận n")
                ax.set_ylabel("Thời gian (giây, thang log)")
                ax.set_title("So sánh thời gian chạy det_laplace vs det_gauss")
                ax.grid(alpha=0.3)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)


# ==============================================================================
# 2. CHƯƠNG 2: KHÔNG GIAN VECTOR & ÁNH XẠ TUYẾN TÍNH
# ==============================================================================
def render_ch2(use_sample: bool, show_oracle: bool) -> None:
    task = st.sidebar.selectbox(
        "Chọn dạng bài Chương 2:",
        [
            "1. Chuẩn Lp/Frobenius, Hệ Vector (ĐLTT/Cơ sở) & Hình cầu Lp",
            "2. Đổi cơ sở P(B → S) & Tọa độ vector [u]_B",
            "3. Trực chuẩn hóa Gram–Schmidt & Kiểm tra cùng Span",
            "4. Tiêu chuẩn Sylvester & Khai triển Cholesky (Thực / Hermitian)",
            "5. Ánh xạ tuyến tính (Im, Ker, A'=P⁻¹AP) & Bài tự đặt P₂[x]",
            "6. Đa thức đặc trưng, Không gian riêng, Chéo hóa Jacobi & A^k",
            "7. Ứng dụng ML: PCA từ đầu đối chiếu sklearn.PCA",
        ],
    )

    if task.startswith("1."):
        st.subheader("Chương 2 – Chuẩn vector/ma trận, Phân tích hệ vector & Hình cầu đơn vị")
        c1, c2 = st.columns(2)
        with c1:
            vec_txt = st.text_input("Vector x (phân tách bằng dấu phẩy):", value="3, -4, 12")
            p_val = st.number_input("Bậc chuẩn p:", min_value=0.5, max_value=20.0, value=3.0)
            V = matrix_editor(
                "Hệ vector cột V (kiểm tra ĐLTT, hạng & trích cơ sở)",
                [[1, 0, 1, 0], [1, 1, 2, 0], [0, 1, 1, 1]] if use_sample else [[1, 0], [0, 1]],
                "ch2_sys_V",
            )
            if st.button("Phân tích Chuẩn & Hệ vector", type="primary", key="btn_ch2_1"):
                try:
                    x = np.array(parse_number_list(vec_txt))
                    n1 = ch2.vector_norm(x, 1)
                    n2 = ch2.vector_norm(x, 2)
                    np_v = ch2.vector_norm(x, p_val)
                    ninf = ch2.vector_norm(x, np.inf)
                    nfrob = ch2.frobenius_norm(V)
                    st.write(f"`||x||_1 = {n1:.4f}` | `||x||_2 = {n2:.4f}` | `||x||_{p_val:g} = {np_v:.4f}` | `||x||_∞ = {ninf:.4f}` | `||V||_F = {nfrob:.4f}`")
                    info = ch2.analyze_vector_system(V)
                    st.success(
                        f"Độc lập tuyến tính: **{info['is_linearly_independent']}** | "
                        f"Hạng = Số chiều Span(V) = **{info['dimension']}** | Cột pivot: `{[i+1 for i in info['pivot_indices']]}`"
                    )
                    show_matrix(info["extracted_basis"], "Cơ sở trích ra từ hệ V (theo cột):")
                    if show_oracle:
                        oracle_caption("np.linalg.norm & matrix_rank", bool(np.isclose(n2, np.linalg.norm(x, 2)) and info["rank"] == np.linalg.matrix_rank(V)))
                except Exception as exc:
                    st.error(str(exc))
        with c2:
            st.markdown("**Hình cầu đơn vị $B_p(0,1)$ trong $\\mathbb{R}^2$**")
            fig = ch2.plot_unit_balls_r2((1, 2, 4, np.inf))
            st.pyplot(fig)
            plt.close(fig)

    elif task.startswith("2."):
        st.subheader("Chương 2 – Đổi cơ sở $P(B \\to S)$ & Tọa độ $[u]_B$")
        c1, c2 = st.columns(2)
        with c1:
            B = matrix_editor("Cơ sở B* (theo cột)", [[1, 1, 0], [0, 1, 1], [1, 0, 1]] if use_sample else [[1, 0], [0, 1]], "ch2_B")
        with c2:
            S = matrix_editor("Cơ sở S* (theo cột)", [[1, 0, 0], [2, 1, 0], [3, 0, 1]] if use_sample else [[1, 1], [0, 1]], "ch2_S")
        u_S = matrix_editor("Tọa độ [u]_S (cột)", [[2], [-3], [5]] if use_sample else [[1], [1]], "ch2_u").ravel()

        if st.button("Tính ma trận chuyển & Tọa độ", type="primary", key="btn_ch2_2"):
            st.latex(r"(B^* \mid S^*) \to (I \mid P_{B \to S}),\qquad [u]_B = P_{B \to S} [u]_S")
            try:
                P = ch2.change_of_basis_matrix(B, S)
                u_B = ch2.transform_coordinates(P, u_S)
                show_matrix(P, "Ma trận chuyển cơ sở P(B → S):")
                st.success(f"Tọa độ $[u]_B$: `{np.round(u_B, 4).tolist()}`")
                if show_oracle:
                    P_ora = np.linalg.inv(B) @ S
                    oracle_caption("inv(B) @ S", bool(np.allclose(P, P_ora, atol=1e-8)))
            except Exception as exc:
                st.error(str(exc))

    elif task.startswith("3."):
        st.subheader("Chương 2 – Trực chuẩn hóa Gram–Schmidt & Kiểm tra cùng Span")
        V = matrix_editor("Hệ vector cột V", [[1, 1, 0], [1, 1, 1], [1, 0, 1]] if use_sample else [[1, 1], [0, 1]], "ch2_gs_V")
        if st.button("Trực chuẩn hóa Gram–Schmidt", type="primary", key="btn_ch2_3"):
            st.latex(r"u'_k = v_k - \sum_{j<k}\langle v_k, u_j\rangle u_j,\qquad u_k = \frac{u'_k}{\|u'_k\|_2}")
            try:
                Q = ch2.gram_schmidt(V)
                same = ch2.verify_same_span(V, Q)
                show_matrix(Q, "Ma trận hệ trực chuẩn Q (theo cột):")
                st.write(f"Kiểm tra $Q^T Q = I$: `{np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-8)}` | Cùng không gian sinh Span(V)=Span(Q): `{same}`")
                if show_oracle:
                    Q_ora, _ = np.linalg.qr(V)
                    oracle_caption("np.linalg.qr (trị tuyệt đối)", bool(np.allclose(np.abs(Q), np.abs(Q_ora), atol=1e-8)))
            except Exception as exc:
                st.error(str(exc))

    elif task.startswith("4."):
        st.subheader("Chương 2 – Tiêu chuẩn Sylvester & Khai triển Cholesky")
        A = matrix_editor("Ma trận vuông đối xứng thực A", [[4, 2, -2], [2, 10, 2], [-2, 2, 5]] if use_sample else [[2, 1], [1, 2]], "ch2_chol_A")
        test_herm = st.checkbox("Chạy thêm ví dụ phức Hermitian A = [[4, 1-1j], [1+1j, 3]]", value=True)
        if st.button("Kiểm tra Sylvester & Cholesky", type="primary", key="btn_ch2_4"):
            st.latex(r"\det(A_k) > 0\ (\forall k=1..n) \iff A \succ 0 \implies A = L L^T")
            try:
                is_pd, minors = ch2.check_sylvester(A)
                st.write(f"Định thức con góc trái: `{[round(m, 4) for m in minors]}` | `trace(A) = {ch2.matrix_trace(A):.4f}`")
                if is_pd:
                    L = ch2.cholesky_decomposition(A)
                    show_matrix(L, "Ma trận Cholesky L (A = L L^T):")
                    if show_oracle:
                        oracle_caption("np.linalg.cholesky", bool(np.allclose(L, np.linalg.cholesky(A), atol=1e-8)))
                else:
                    st.warning("Ma trận không đối xứng hoặc không xác định dương.")
                if test_herm:
                    A_c = np.array([[4.0, 1.0 - 1j], [1.0 + 1j, 3.0]], dtype=complex)
                    L_c = ch2.cholesky_hermitian(A_c)
                    show_matrix(L_c, "Cholesky phức Hermitian L (A = L L^H):")
                    if show_oracle:
                        oracle_caption("np.linalg.cholesky (Hermitian)", bool(np.allclose(L_c, np.linalg.cholesky(A_c), atol=1e-8)))
            except Exception as exc:
                st.error(str(exc))

    elif task.startswith("5."):
        st.subheader("Chương 2 – Ánh xạ tuyến tính (Im, Ker, A'=P⁻¹AP) & Bài tự đặt P₂[x]")
        tab_lm, tab_p2 = st.tabs(["Ánh xạ tuyến tính & Đổi cơ sở", "Bài tự đặt trên P₂[x]"])
        with tab_lm:
            A_lm = matrix_editor("Ma trận chính tắc A (m × n)", [[2, 0, 0], [1, 1, 0], [1, -1, 0], [1, 0, 1]] if use_sample else [[1, 1], [-2, 4]], "ch2_lm_A")
            do_sim = st.checkbox("Tính thêm ma trận đồng dạng A' = P⁻¹AP (chỉ khi A vuông)", value=(A_lm.shape[0] == A_lm.shape[1]))
            P_sim = matrix_editor("Ma trận chuyển cơ sở P", [[1, 1], [1, 2]], "ch2_lm_P") if do_sim else None
            if st.button("Phân tích Ánh xạ tuyến tính", type="primary", key="btn_ch2_5"):
                try:
                    im_b, ker_b = ch2.im_and_ker_basis(A_lm)
                    st.success(f"`dim(Im f) = {im_b.shape[1]}`, `dim(Ker f) = {ker_b.shape[1]}` ⇒ Tổng = `{im_b.shape[1] + ker_b.shape[1]} == n ({A_lm.shape[1]})`")
                    c1, c2 = st.columns(2)
                    with c1:
                        show_matrix(im_b, "Cơ sở Im(f) (theo cột):")
                    with c2:
                        if ker_b.shape[1] == 0:
                            st.info("Ker(f) = {0} (đơn ánh).")
                        else:
                            show_matrix(ker_b, "Cơ sở Ker(f) (theo cột):")
                    if do_sim and P_sim is not None:
                        A_new = ch2.linear_map_change_basis(A_lm, P_sim)
                        show_matrix(A_new, "Ma trận trong cơ sở mới A' = P⁻¹ A P:")
                        if show_oracle:
                            oracle_caption("inv(P) @ A @ P", bool(np.allclose(A_new, np.linalg.inv(P_sim) @ A_lm @ P_sim, atol=1e-8)))
                except Exception as exc:
                    st.error(str(exc))
        with tab_p2:
            st.markdown("Xét $T(p(x)) = p'(x) + 2p(x)$ trong $P_2[x]$ cơ sở $\\{1, x, x^2\\}$ và hệ 4 vector $S$.")
            if st.button("Chạy bài tự đặt P₂[x]", type="primary", key="btn_ch2_p2"):
                res = ch2.solve_custom_basic_p2x()
                show_matrix(res["matrix_T"], "Ma trận của T:")
                st.write(f"**Đa thức đặc trưng (bậc giảm dần):** `{np.round(res['char_poly_desc'], 4).tolist()}`")
                show_matrix(res["eigenspace_lam2"], "Cơ sở không gian riêng N_(λ=2):")
                st.write(f"**Hệ S:** ĐLTT = `{res['system_S_analysis']['is_linearly_independent']}`, dim = `{res['system_S_analysis']['dimension']}`")

    elif task.startswith("6."):
        st.subheader("Chương 2 – Đa thức đặc trưng, Không gian riêng, Chéo hóa Jacobi & $A^k$")
        A = matrix_editor("Ma trận đối xứng thực A", [[3, -2, 0], [-2, 3, 0], [0, 0, 5]] if use_sample else [[2, 1], [1, 2]], "ch2_diag_A")
        k_pow = st.number_input("Số mũ k:", min_value=1, max_value=15, value=4, key="ch2_diag_k")
        if st.button("Chéo hóa trực giao & Tính A^k", type="primary", key="btn_ch2_6"):
            try:
                p_char = ch2.characteristic_polynomial(A)
                eigvals, P = ch2.orthogonal_diagonalization_jacobi(A)
                A_k = ch2.matrix_power_diag(A, int(k_pow))
                st.write(f"**Hệ số đa thức đặc trưng det(A − λI) (Faddeev–LeVerrier):** `{np.round(p_char, 4).tolist()}`")
                st.write(f"**Trị riêng (giảm dần):** `{np.round(eigvals, 4).tolist()}` | Tổng = `{eigvals.sum():.4f}` vs `trace(A) = {ch2.matrix_trace(A):.4f}`")
                c1, c2 = st.columns(2)
                with c1:
                    show_matrix(P, "Ma trận trực giao P (theo cột):")
                with c2:
                    show_matrix(A_k, f"Lũy thừa A^{int(k_pow)} = P D^{int(k_pow)} P^T:")
                uniq_lam = np.unique(np.round(eigvals, 6))
                with st.expander("Không gian riêng N_λ cho từng trị riêng phân biệt"):
                    for lam in uniq_lam:
                        show_matrix(ch2.eigenspace_basis(A, float(lam)), f"Cơ sở N_(λ={lam:g}):")
                if show_oracle:
                    w_ora, _ = np.linalg.eigh(A)
                    ok = bool(np.allclose(eigvals, w_ora[::-1], atol=1e-7) and np.allclose(A_k, np.linalg.matrix_power(A, int(k_pow)), atol=1e-6))
                    oracle_caption("np.linalg.eigh & matrix_power", ok)
            except Exception as exc:
                st.error(str(exc))

    else:
        st.subheader("Chương 2 – Ứng dụng ML: PCA từ đầu (Jacobi trên ma trận hiệp phương sai)")
        c1, c2, c3 = st.columns(3)
        n_pts = c1.slider("Số mẫu dữ liệu n:", 30, 300, 100)
        k_comp = c2.selectbox("Số thành phần chính k:", [1, 2, 3], index=1)
        seed = c3.number_input("Seed ngẫu nhiên:", value=42, step=1)
        if st.button("Chạy PCA từ đầu & Đối chiếu sklearn", type="primary", key="btn_ch2_pca"):
            rng = np.random.default_rng(int(seed))
            t = rng.normal(0, 3, size=int(n_pts))
            X_3d = np.column_stack([t, 2 * t + rng.normal(0, 0.5, int(n_pts)), -0.5 * t + rng.normal(0, 0.2, int(n_pts))])
            pca_out = ch2.pca_from_scratch(X_3d, k=int(k_comp))
            st.write(f"**Trị riêng Σ:** `{np.round(pca_out['eigenvalues'], 4).tolist()}`")
            st.write(f"**Tỷ lệ phương sai giữ lại (%):** `{np.round(pca_out['explained_variance_ratio'] * 100, 2).tolist()}` (Tổng: **{np.sum(pca_out['explained_variance_ratio'])*100:.2f}%**)")
            if show_oracle:
                sk_pca = PCA(n_components=int(k_comp)).fit(X_3d)
                oracle_caption(
                    "sklearn.decomposition.PCA",
                    bool(np.allclose(pca_out["explained_variance_ratio"], sk_pca.explained_variance_ratio_, atol=1e-6)),
                    f"max diff ratio = {np.max(np.abs(pca_out['explained_variance_ratio'] - sk_pca.explained_variance_ratio_)):.2e}",
                )
            if int(k_comp) >= 2:
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                Z = pca_out["X_projected"]
                ax.scatter(Z[:, 0], Z[:, 1], alpha=0.7, edgecolors="k", s=30)
                ax.set_xlabel("PC1")
                ax.set_ylabel("PC2")
                ax.set_title("Dữ liệu chiếu lên 2 thành phần chính đầu tiên (PCA từ đầu)")
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close(fig)


# ==============================================================================
# 3. CHƯƠNG 3: GIẢI TÍCH MA TRẬN
# ==============================================================================
def render_ch3(use_sample: bool, show_oracle: bool) -> None:
    task = st.sidebar.selectbox(
        "Chọn dạng bài Chương 3:",
        [
            "1. Khai triển Taylor / Maclaurin 1 biến & Sai số xấp xỉ",
            "2. Gradient, Hessian & Phân loại cực trị hàm nhiều biến",
            "3. Đạo hàm hàm Véc tơ, Quy tắc Tích & Quy tắc Chuỗi",
            "4. Bảng 11 công thức Đạo hàm Ma trận (3.6) & Numerical Gradient",
        ],
    )

    if task.startswith("1."):
        st.subheader("Chương 3 – Khai triển Taylor / Maclaurin 1 biến & Phần dư Lagrange")
        preset = st.selectbox("Chọn mẫu hàm hoặc tự nhập:", ["sin(x)", "exp(x)", "cos(x)", "log(1 + x)", "Tự nhập..."])
        expr_str = st.text_input("Biểu thức f(x):", value="sin(x)" if preset == "Tự nhập..." else preset)
        c1, c2, c3 = st.columns(3)
        t0 = c1.number_input("Điểm khai triển t₀ (0 = Maclaurin):", value=0.0)
        order = c2.slider("Cấp khai triển n:", 1, 8, 4)
        eval_x = c3.number_input("Điểm đánh giá x:", value=0.5)

        if st.button("Khai triển Taylor & Vẽ đồ thị", type="primary", key="btn_ch3_1"):
            try:
                expr, syms = ch3.parse_sympy_expr(expr_str, ["x"])
                x_sym = syms[0]
                res = ch3.taylor_expansion(expr, x_sym, point=t0, order=int(order), include_remainder=True, eval_at=eval_x)
                st.markdown("**Đa thức Taylor $P_n(x)$:**")
                st.latex(sp.latex(res["polynomial"]))
                st.markdown("**Phần dư Lagrange $R_n(x)$:**")
                st.latex(sp.latex(res["remainder"]))
                m1, m2, m3 = st.columns(3)
                m1.metric(f"Giá trị thực f({eval_x})", f"{res['exact_value']:.8f}")
                m2.metric(f"Xấp xỉ P_{order}({eval_x})", f"{res['approx_value']:.8f}")
                m3.metric("Sai số tuyệt đối", f"{res['abs_error']:.2e}")

                f_num = sp.lambdify(x_sym, expr, "numpy")
                p_num = sp.lambdify(x_sym, res["polynomial"], "numpy")
                xg = np.linspace(t0 - 2.5, t0 + 2.5, 300)
                with np.errstate(all="ignore"):
                    yg_true = np.asarray(f_num(xg), dtype=float)
                    yg_poly = np.asarray(p_num(xg), dtype=float)
                if yg_poly.ndim == 0:
                    yg_poly = np.full_like(xg, float(yg_poly))
                valid = np.isfinite(yg_true) & np.isfinite(yg_poly)
                fig, ax = plt.subplots(figsize=(7.5, 4.0))
                ax.plot(xg[valid], yg_true[valid], "b-", lw=2, label=f"f(x) = {expr_str}")
                ax.plot(xg[valid], yg_poly[valid], "r--", lw=2, label=f"Taylor cấp {order} tại t₀={t0}")
                ax.scatter([eval_x], [res["exact_value"]], color="green", zorder=5, label=f"x = {eval_x}")
                ax.set_ylim(np.nanpercentile(yg_true[valid], 2) - 1.5, np.nanpercentile(yg_true[valid], 98) + 1.5)
                ax.grid(alpha=0.3)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
            except Exception as exc:
                st.error(f"Lỗi biểu thức: {exc}")

    elif task.startswith("2."):
        st.subheader("Chương 3 – Gradient, Ma trận Hessian & Phân loại cực trị hàm nhiều biến")
        preset = st.selectbox(
            "Bài toán mẫu:",
            [
                "VD7: x**2 - 2*x*y + 2*y**2 (biến: x, y)",
                "Bài tập yên ngựa/cực tiểu: x**3 - 3*x*y + y**3 (biến: x, y)",
                "3 biến: x**2 + 2*y**2 + 3*z**2 - 2*x*y + 4*z (biến: x, y, z)",
                "Tự nhập...",
            ],
        )
        defaults = {
            "VD7: x**2 - 2*x*y + 2*y**2 (biến: x, y)": ("x**2 - 2*x*y + 2*y**2", "x, y"),
            "Bài tập yên ngựa/cực tiểu: x**3 - 3*x*y + y**3 (biến: x, y)": ("x**3 - 3*x*y + y**3", "x, y"),
            "3 biến: x**2 + 2*y**2 + 3*z**2 - 2*x*y + 4*z (biến: x, y, z)": ("x**2 + 2*y**2 + 3*z**2 - 2*x*y + 4*z", "x, y, z"),
        }
        d_expr, d_vars = defaults.get(preset, ("x**2 - 2*x*y + 2*y**2", "x, y"))
        c1, c2 = st.columns([3, 1])
        expr_str = c1.text_input("Hàm vô hướng f:", value=d_expr)
        vars_str = c2.text_input("Danh sách biến:", value=d_vars)

        if st.button("Phân tích Gradient, Hessian & Cực trị", type="primary", key="btn_ch3_2"):
            try:
                expr, syms = ch3.parse_sympy_expr(expr_str, vars_str.split(","))
                res = ch3.analyze_scalar_extrema(expr, syms)
                c_g, c_h = st.columns(2)
                with c_g:
                    st.markdown("**Gradient $\\nabla f$:**")
                    st.latex(sp.latex(res["gradient"]))
                with c_h:
                    st.markdown("**Ma trận Hessian $H_f$:**")
                    st.latex(sp.latex(res["hessian"]))

                if not res["stationary_points"]:
                    st.warning("Không tìm thấy điểm dừng thực nào.")
                else:
                    st.markdown("### Kết quả phân loại các điểm dừng thực")
                    for idx, sp_info in enumerate(res["stationary_points"], 1):
                        pt_str = ", ".join(f"{k}={v}" for k, v in sp_info["point"].items())
                        extra = ""
                        if sp_info["discriminant_2d"] is not None:
                            d2 = sp_info["discriminant_2d"]
                            extra = f" | `A={d2['A']}, B={d2['B']}, C={d2['C']}, Δ=AC-B²={d2['Delta']}`"
                        eigs = np.round(sp_info["eigenvalues_num"], 4).tolist() if sp_info["eigenvalues_num"] else sp_info["eigenvalues_sym"]
                        st.info(
                            f"**Điểm dừng #{idx}:** `({pt_str})` | `f = {sp_info['f_value']}` | "
                            f"Trị riêng Hessian: `{eigs}`{extra}\n\n⇒ **{sp_info['classification']}**"
                        )
                if show_oracle:
                    # Kiểm tra gradient giải tích bằng sai phân trung tâm tại điểm thử
                    f_lam = sp.lambdify(syms, expr, "numpy")
                    g_lam = sp.lambdify(syms, res["gradient"], "numpy")
                    test_pt = np.linspace(1.1, 1.1 + 0.3 * (len(syms) - 1), len(syms))
                    g_ana = np.array(g_lam(*test_pt), dtype=float).ravel()
                    g_num = ch3.numerical_gradient_nd(lambda v: float(f_lam(*v)), test_pt)
                    err = float(np.max(np.abs(g_ana - g_num)))
                    oracle_caption("Numerical Gradient (sai phân trung tâm)", err < 1e-5, f"max|g_ana - g_num| = {err:.2e}")
            except Exception as exc:
                st.error(f"Lỗi: {exc}")

    elif task.startswith("3."):
        st.subheader("Chương 3 – Đạo hàm hàm Véc tơ (quy ước $m \\times n$), Quy tắc Tích & Quy tắc Chuỗi")
        tab_p, tab_c = st.tabs(["Quy tắc tích ∇(fᵀg)", "Quy tắc chuỗi ∇ₓ g(f(x))"])
        with tab_p:
            st.latex(r"\nabla\big(f(x)^T g(x)\big) = \nabla f(x)\,g(x) + \nabla g(x)\,f(x)")
            vars_p = st.text_input("Biến x:", value="x, y", key="ch3_p_vars")
            f_p_str = st.text_input("Hàm véc tơ f(x) (phân tách bởi dấu phẩy):", value="x, x + y, y", key="ch3_p_f")
            g_p_str = st.text_input("Hàm véc tơ g(x) (phân tách bởi dấu phẩy):", value="x, x - y, y", key="ch3_p_g")
            if st.button("Tính theo Quy tắc Tích & Đối chiếu", type="primary", key="btn_ch3_prod"):
                try:
                    vnames = [s.strip() for s in vars_p.split(",") if s.strip()]
                    f_parts = [ch3.parse_sympy_expr(s, vnames)[0] for s in f_p_str.split(",")]
                    g_parts = [ch3.parse_sympy_expr(s, vnames)[0] for s in g_p_str.split(",")]
                    syms = [sp.Symbol(v, real=True) for v in vnames]
                    res = ch3.product_rule_vector(sp.Matrix(f_parts), sp.Matrix(g_parts), syms)
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**$\\nabla f(x)$:**")
                        st.latex(sp.latex(res["df"]))
                        st.markdown("**Theo quy tắc tích:**")
                        st.latex(sp.latex(res["grad_by_rule"]))
                    with c2:
                        st.markdown("**$\\nabla g(x)$:**")
                        st.latex(sp.latex(res["dg"]))
                        st.markdown("**Tính trực tiếp từ $f^T g$:**")
                        st.latex(sp.latex(res["grad_direct"]))
                    oracle_caption("Khớp đạo hàm trực tiếp", res["matches_direct"])
                except Exception as exc:
                    st.error(str(exc))

        with tab_c:
            st.latex(r"\nabla_x g(f(x)) = \nabla_x f(x) \cdot \nabla_f g(f)")
            c1, c2 = st.columns(2)
            x_vars_s = c1.text_input("Biến đầu vào x:", value="x, y, z", key="ch3_c_x")
            u_vars_s = c2.text_input("Biến trung gian f:", value="f1, f2, f3", key="ch3_c_u")
            f_c_str = st.text_input("Ánh xạ f(x):", value="y, z, x", key="ch3_c_f")
            g_c_str = st.text_input("Ánh xạ g(f):", value="f1 + f3, f2 - f3", key="ch3_c_g")
            if st.button("Tính theo Quy tắc Chuỗi & Đối chiếu", type="primary", key="btn_ch3_chain"):
                try:
                    xv = [s.strip() for s in x_vars_s.split(",") if s.strip()]
                    uv = [s.strip() for s in u_vars_s.split(",") if s.strip()]
                    f_mat = sp.Matrix([ch3.parse_sympy_expr(s, xv)[0] for s in f_c_str.split(",")])
                    g_mat = sp.Matrix([ch3.parse_sympy_expr(s, uv)[0] for s in g_c_str.split(",")])
                    res = ch3.chain_rule_composition(
                        f_mat, [sp.Symbol(v, real=True) for v in xv], g_mat, [sp.Symbol(v, real=True) for v in uv]
                    )
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Theo quy tắc chuỗi $\\nabla_x f \\cdot \\nabla_f g$:**")
                        st.latex(sp.latex(res["grad_by_chain"]))
                    with c2:
                        st.markdown("**Tính trực tiếp từ $g(f(x))$:**")
                        st.latex(sp.latex(res["grad_direct"]))
                    oracle_caption("Khớp đạo hàm trực tiếp", res["matches_direct"])
                except Exception as exc:
                    st.error(str(exc))

    else:
        st.subheader("Chương 3 – Bảng 11 công thức Đạo hàm Ma trận/Véc tơ (3.6) & Numerical Gradient")
        form = st.selectbox("Chọn dạng hàm mục 3.6:", list(ch3.COMMON_GRADIENT_FORMS))
        kw: dict[str, Any] = {}
        if form in ("a^T x", "a^T x x^T b"):
            kw["a"] = np.array(parse_number_list(st.text_input("Vector a:", value="1.0, 2.0", key="ch3_a")))
            if form == "a^T x x^T b":
                kw["b"] = np.array(parse_number_list(st.text_input("Vector b:", value="-1.0, 3.0", key="ch3_b")))
            kw["x"] = np.array(parse_number_list(st.text_input("Vector x:", value="1.0, -1.0", key="ch3_x")))
        elif form == "A x":
            kw["A"] = matrix_editor("Ma trận A", [[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]], "ch3_Ax")
        elif form == "x^T A x":
            kw["A"] = matrix_editor("Ma trận vuông A", [[2.0, 1.0], [3.0, 4.0]], "ch3_xAx_A")
            kw["x"] = np.array(parse_number_list(st.text_input("Vector x:", value="1.0, -1.0", key="ch3_xAx_x")))
        elif form == "||Ax - b||_2^2":
            kw["A"] = matrix_editor("Ma trận A", [[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]], "ch3_l2_A")
            kw["b"] = np.array(parse_number_list(st.text_input("Vector b:", value="4.0, 1.0, 2.0", key="ch3_l2_b")))
            kw["x"] = np.array(parse_number_list(st.text_input("Vector x:", value="1.0, -1.0", key="ch3_l2_x")))
        elif form in ("trace(A X)", "trace(X^T A X)"):
            kw["A"] = matrix_editor("Ma trận A", [[2.0, 1.0], [3.0, 4.0]], "ch3_tr_A")
            kw["X"] = matrix_editor("Ma trận X", [[3.0, 1.0], [2.0, 4.0]], "ch3_tr_X")
        elif form == "a^T X b":
            kw["a"] = np.array(parse_number_list(st.text_input("Vector a:", value="1.0, 2.0", key="ch3_aXb_a")))
            kw["b"] = np.array(parse_number_list(st.text_input("Vector b:", value="-1.0, 3.0", key="ch3_aXb_b")))
            kw["X"] = matrix_editor("Ma trận X", [[3.0, 1.0], [2.0, 4.0]], "ch3_aXb_X")
        elif form in ("||X||_F^2", "det(X)"):
            kw["X"] = matrix_editor("Ma trận X", [[3.0, 1.0], [2.0, 4.0]], "ch3_mat_X")
        elif form == "||AX - B||_F^2":
            kw["A"] = matrix_editor("Ma trận A", [[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]], "ch3_fro_A")
            kw["B"] = matrix_editor("Ma trận B", [[1.0, 0.0], [2.0, -1.0], [0.0, 3.0]], "ch3_fro_B")
            kw["X"] = matrix_editor("Ma trận X", [[3.0, 1.0], [2.0, 4.0]], "ch3_fro_X")

        if st.button("Tính Gradient giải tích & Kiểm tra Numerical Gradient", type="primary", key="btn_ch3_4"):
            try:
                res = ch3.verify_common_gradient(form, **kw)
                c1, c2 = st.columns(2)
                with c1:
                    show_matrix(res["grad_analytic"], f"Gradient giải tích của {form}:", decimals=6)
                with c2:
                    if res["grad_numeric"] is not None:
                        show_matrix(res["grad_numeric"], "Numerical Gradient (sai phân trung tâm):", decimals=6)
                    else:
                        st.info("Hàm véc tơ đầu ra nhiều chiều (A x) ⇒ đạo hàm là ma trận Aᵀ.")
                if show_oracle and res["max_abs_error"] is not None:
                    oracle_caption("Numerical Gradient O(δ²)", res["max_abs_error"] < 1e-6, f"max error = {res['max_abs_error']:.2e}")
            except Exception as exc:
                st.error(str(exc))


# ==============================================================================
# 4. CHƯƠNG 4: TỔ HỢP & XÁC SUẤT
# ==============================================================================
def render_ch4(use_sample: bool, show_oracle: bool) -> None:
    task = st.sidebar.selectbox(
        "Chọn dạng bài Chương 4:",
        [
            "1. Tổ hợp an toàn số học (Lanczos), Nhị thức & Siêu bội",
            "2. Xác suất đầy đủ, Công thức Bayes & Monte Carlo",
            "3. 5 Phân phối tự cài & Sinh mẫu Biến đổi ngược",
            "4. Đại lượng rời rạc, So sánh rủi ro & Danh mục 2D (s*)",
            "5. Bất đẳng thức Markov, Chebyshev, LLN & CLT",
            "6. Chuẩn nhiều chiều N(μ, Λ) bằng Cholesky & Box–Muller",
            "7. Bài tự đặt: Y khoa Bayes tuần tự & Categorical Naive Bayes",
        ],
    )

    if task.startswith("1."):
        st.subheader("Chương 4 – Tổ hợp an toàn số học (không tràn float64), Nhị thức & Siêu bội")
        c1, c2, c3 = st.columns(3)
        n_val = c1.number_input("n:", min_value=0, max_value=10000, value=20)
        k_val = c2.number_input("k:", min_value=0, max_value=10000, value=7)
        p_val = c3.slider("Xác suất p (Nhị thức):", 0.0, 1.0, 0.35)
        st.markdown("**Tham số Siêu bội Hypergeom(N, K, n, k):**")
        h1, h2, h3, h4 = st.columns(4)
        N_h = h1.number_input("N (tổng thể):", min_value=1, value=20)
        K_h = h2.number_input("K (đặc biệt):", min_value=0, value=5)
        n_h = h3.number_input("n (cỡ mẫu):", min_value=0, value=4)
        k_h = h4.number_input("k (trúng mẫu):", min_value=0, value=2)

        if st.button("Tính Tổ hợp & Xác suất", type="primary", key="btn_ch4_1"):
            try:
                comb_log = float(ch4.combination(int(n_val), int(k_val), use_log=True))
                comb_exact = ch4.combination(int(n_val), int(k_val)) if n_val <= 200 else "(rất lớn — xem ln C)"
                arr_val = ch4.arrangement(int(n_val), int(k_val)) if n_val <= 100 else f"exp({ch4.arrangement(int(n_val), int(k_val), use_log=True):.4f})"
                b_prob = ch4.binomial_prob(int(k_val), int(n_val), float(p_val))
                h_prob = ch4.hypergeometric_prob(int(k_h), int(N_h), int(K_h), int(n_h))

                st.write(f"- **Tổ hợp** `C({n_val}, {k_val}) = {comb_exact}` | `ln C = {comb_log:.8f}`")
                st.write(f"- **Chỉnh hợp** `A({n_val}, {k_val}) = {arr_val}` | `ln P_n = {ch4.permutation(int(n_val), use_log=True):.6f}`")
                m1, m2 = st.columns(2)
                m1.metric(f"Binomial P(X={k_val})", f"{b_prob:.10f}")
                m2.metric(f"Hypergeom P(X={k_h})", f"{h_prob:.10f}")
                if show_oracle:
                    b_ora = float(stats.binom.pmf(int(k_val), int(n_val), float(p_val)))
                    h_ora = float(stats.hypergeom.pmf(int(k_h), int(N_h), int(K_h), int(n_h)))
                    ok = math.isclose(b_prob, b_ora, abs_tol=1e-12) and math.isclose(h_prob, h_ora, abs_tol=1e-12)
                    oracle_caption("scipy.stats.binom & hypergeom", ok, f"err_binom={abs(b_prob-b_ora):.2e}, err_hyper={abs(h_prob-h_ora):.2e}")
            except Exception as exc:
                st.error(str(exc))

    elif task.startswith("2."):
        st.subheader("Chương 4 – Xác suất đầy đủ, Công thức Bayes & Mô phỏng Monte Carlo")
        df_b = matrix_editor(
            "Bảng nhánh (Cột 0: Tiên nghiệm P(A_i), Cột 1: Hợp lý P(B | A_i))",
            [[0.5, 0.02], [0.3, 0.03], [0.2, 0.05]],
            "ch4_bayes_tbl",
            columns=["P(A_i)", "P(B | A_i)"],
        )
        n_mc = st.slider("Số mẫu Monte Carlo N:", 5_000, 200_000, 50_000, step=5_000)
        if st.button("Tính Bayes & Chạy Monte Carlo", type="primary", key="btn_ch4_2"):
            try:
                priors, liks = df_b[:, 0], df_b[:, 1]
                mc = ch4.simulate_bayes_monte_carlo(priors, liks, n_samples=int(n_mc), seed=42)
                c1, c2, c3 = st.columns(3)
                c1.metric("P(B) Lý thuyết", f"{mc['exact_p_b']:.6f}")
                c2.metric("P(B) Monte Carlo", f"{mc['mc_p_b']:.6f}")
                c3.metric("Sai số hậu nghiệm tối đa", f"{mc['max_abs_err_posterior']:.5f}")
                comp = pd.DataFrame(
                    {
                        "Nhánh": [f"A_{i+1}" for i in range(len(priors))],
                        "P(A_i)": priors,
                        "P(B|A_i)": liks,
                        "Hậu nghiệm lý thuyết": np.round(mc["exact_posterior"], 6),
                        "Hậu nghiệm Monte Carlo": np.round(mc["mc_posterior"], 6),
                    }
                )
                st.dataframe(comp, hide_index=True)
            except Exception as exc:
                st.error(str(exc))

    elif task.startswith("3."):
        st.subheader("Chương 4 – 5 Phân phối xác suất tự cài & Bộ sinh mẫu Biến đổi ngược")
        dist_name = st.selectbox("Chọn phân phối:", ["Binomial(n, p)", "Poisson(λ)", "Normal(μ, σ)", "Uniform(a, b)", "Exponential(λ)"])
        if dist_name.startswith("Binomial"):
            c1, c2 = st.columns(2)
            n_b = c1.slider("n:", 5, 50, 20)
            p_b = c2.slider("p:", 0.05, 0.95, 0.35)
            k_g = np.arange(0, n_b + 1)
            pmf_my = ch4.binomial_pmf(k_g, n_b, p_b)
            pmf_ora = stats.binom.pmf(k_g, n_b, p_b)
            fig, ax = plt.subplots(figsize=(7.5, 4.0))
            ax.bar(k_g, pmf_my, alpha=0.5, label="PMF tự cài")
            ax.plot(k_g, pmf_ora, "ro--", ms=4, label="scipy.stats.binom")
            ax.set_title(f"Binomial(n={n_b}, p={p_b})")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
            if show_oracle:
                oracle_caption("scipy.stats.binom.pmf", bool(np.allclose(pmf_my, pmf_ora, atol=1e-12)))
        elif dist_name.startswith("Poisson"):
            lam = st.slider("λ:", 0.5, 15.0, 4.5)
            k_g = np.arange(0, int(lam * 3 + 8))
            pmf_my = ch4.poisson_pmf(k_g, lam)
            pmf_ora = stats.poisson.pmf(k_g, lam)
            fig, ax = plt.subplots(figsize=(7.5, 4.0))
            ax.bar(k_g, pmf_my, alpha=0.5, color="teal", label="PMF tự cài")
            ax.plot(k_g, pmf_ora, "ro--", ms=4, label="scipy.stats.poisson")
            ax.set_title(f"Poisson(λ={lam})")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
            if show_oracle:
                oracle_caption("scipy.stats.poisson.pmf", bool(np.allclose(pmf_my, pmf_ora, atol=1e-12)))
        elif dist_name.startswith("Normal"):
            c1, c2 = st.columns(2)
            mu = c1.number_input("μ:", value=2.0)
            sig = c2.number_input("σ:", min_value=0.1, value=1.5)
            xg = np.linspace(mu - 4 * sig, mu + 4 * sig, 250)
            pdf_my = ch4.normal_pdf(xg, mu, sig)
            cdf_my = ch4.normal_cdf(xg, mu, sig)
            pdf_ora = stats.norm.pdf(xg, mu, sig)
            cdf_ora = stats.norm.cdf(xg, mu, sig)
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
            axes[0].plot(xg, pdf_my, "r-", lw=2, label="PDF tự cài")
            axes[0].plot(xg, pdf_ora, "k--", label="scipy")
            axes[0].set_title("PDF")
            axes[0].legend()
            axes[1].plot(xg, cdf_my, "b-", lw=2, label="CDF tự cài (erf)")
            axes[1].plot(xg, cdf_ora, "k--", label="scipy")
            axes[1].set_title("CDF")
            axes[1].legend()
            st.pyplot(fig)
            plt.close(fig)
            if show_oracle:
                oracle_caption("scipy.stats.norm PDF/CDF", bool(np.allclose(cdf_my, cdf_ora, atol=1e-12)))
        elif dist_name.startswith("Uniform"):
            c1, c2 = st.columns(2)
            a_u = c1.number_input("a:", value=-2.0)
            b_u = c2.number_input("b:", value=3.0)
            if a_u >= b_u:
                st.error("Yêu cầu a < b.")
            else:
                samp = ch4.sample_uniform_inverse(15_000, a=a_u, b=b_u, seed=11)
                xg = np.linspace(a_u - 0.8, b_u + 0.8, 300)
                fig, ax = plt.subplots(figsize=(7.5, 4.0))
                ax.hist(samp, bins=35, density=True, alpha=0.5, color="goldenrod", label="Mẫu biến đổi ngược")
                ax.plot(xg, ch4.uniform_pdf(xg, a_u, b_u), "r-", lw=2, label="PDF tự cài")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
        else:
            lam = st.slider("Tốc độ λ:", 0.2, 5.0, 1.2)
            samp = ch4.sample_exponential_inverse(15_000, lam=lam, seed=19)
            xg = np.linspace(0.0, 6.0 / lam, 300)
            fig, ax = plt.subplots(figsize=(7.5, 4.0))
            ax.hist(samp, bins=45, range=(0, 6.0 / lam), density=True, alpha=0.5, color="seagreen", label="Mẫu -ln(1-U)/λ")
            ax.plot(xg, ch4.exponential_pdf(xg, lam), "r-", lw=2, label="PDF tự cài")
            ax.plot(xg, stats.expon.pdf(xg, scale=1.0 / lam), "k--", label="scipy")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

    elif task.startswith("4."):
        st.subheader("Chương 4 – Đại lượng rời rạc, So sánh rủi ro & Tối ưu danh mục 2D")
        tab_r, tab_biv = st.tabs(["So sánh rủi ro cùng kỳ vọng", "Vector 2D (X, Y) & Tỷ trọng tối ưu s*"])
        with tab_r:
            c1, c2 = st.columns(2)
            with c1:
                tbl_a = matrix_editor("Phương án A (x_i, p_i)", [[-10, 0.2], [10, 0.6], [30, 0.2]], "ch4_risk_a", columns=["x", "p"])
            with c2:
                tbl_b = matrix_editor("Phương án B (x_i, p_i)", [[-30, 0.25], [10, 0.5], [50, 0.25]], "ch4_risk_b", columns=["x", "p"])
            if st.button("So sánh rủi ro A vs B", type="primary", key="btn_ch4_risk"):
                try:
                    rk = ch4.compare_equal_mean_risk(tbl_a[:, 0], tbl_a[:, 1], tbl_b[:, 0], tbl_b[:, 1])
                    st.success(f"Phương án ít rủi ro hơn: **Dự án {rk['safer_option']}**")
                    st.json(rk)
                except Exception as exc:
                    st.error(str(exc))

        with tab_biv:
            c1, c2 = st.columns(2)
            x_txt = c1.text_input("Giá trị X:", value="0, 1")
            y_txt = c2.text_input("Giá trị Y:", value="0, 1, 2")
            P_mat = matrix_editor("Ma trận xác suất đồng thời P(X=x_i, Y=y_j)", [[0.10, 0.20, 0.10], [0.20, 0.30, 0.10]], "ch4_biv_P")
            if st.button("Phân tích Vector 2D & Tìm s*", type="primary", key="btn_ch4_biv"):
                try:
                    xv, yv = parse_number_list(x_txt), parse_number_list(y_txt)
                    biv = ch4.analyze_bivariate_discrete(xv, yv, P_mat)
                    opt = ch4.optimize_portfolio_weight(xv, yv, P_mat)
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Cov(X, Y)", f"{biv['CovXY']:.4f}")
                    m2.metric("Corr(X, Y)", f"{biv['CorrXY']:.4f}")
                    m3.metric("Tỷ lệ tối ưu s*", f"{opt['optimal_s']:.5f}")
                    m4.metric("Var_min", f"{opt['min_variance']:.5f}")
                    st.write(f"**Độc lập?** `{biv['is_independent']}` | **E(Y | X):** `{biv['E_Y_given_X']}`")
                    s_grid = np.linspace(-0.2, 1.2, 200)
                    var_curve = (s_grid**2) * opt["VarX"] + ((1 - s_grid) ** 2) * opt["VarY"] + 2 * s_grid * (1 - s_grid) * opt["CovXY"]
                    fig, ax = plt.subplots(figsize=(7.0, 3.8))
                    ax.plot(s_grid, var_curve, "b-", lw=2, label="Var(sX + (1-s)Y)")
                    ax.axvline(opt["optimal_s"], color="red", ls="--", label=f"s* = {opt['optimal_s']:.4f}")
                    ax.scatter([opt["optimal_s"]], [opt["min_variance"]], color="red", zorder=5)
                    ax.set_xlabel("s")
                    ax.set_ylabel("Phương sai")
                    ax.grid(alpha=0.3)
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)
                except Exception as exc:
                    st.error(str(exc))

    elif task.startswith("5."):
        st.subheader("Chương 4 – Bất đẳng thức Markov, Chebyshev, Luật số lớn (LLN) & CLT")
        c1, c2, c3 = st.columns(3)
        lam = c1.slider("Tham số λ của Exp(λ):", 0.2, 2.0, 0.5)
        n_clt = c2.slider("Cỡ mẫu n cho CLT:", 2, 100, 50)
        n_lln = c3.slider("Số bước n_max cho LLN:", 1_000, 15_000, 8_000, step=1_000)
        if st.button("Chạy mô phỏng LLN, CLT & Markov/Chebyshev", type="primary", key="btn_ch4_5"):
            lln = ch4.simulate_lln(n_max=int(n_lln), lam=lam, n_paths=5, seed=42)
            clt = ch4.simulate_clt_normal_approx(sample_size_n=int(n_clt), n_replications=10_000, lam=lam, seed=42)
            samp = ch4.sample_exponential_inverse(25_000, lam=lam, seed=99)
            mk = ch4.markov_bound_comparison(samp, np.linspace(1.2 / lam, 6.0 / lam, 15), theoretical_mean=1.0 / lam)
            cb = ch4.chebyshev_bound_comparison(samp, np.linspace(1.1 / lam, 5.0 / lam, 15), theoretical_mean=1.0 / lam, theoretical_var=1.0 / (lam**2))

            fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
            for i in range(lln["running_means"].shape[0]):
                axes[0, 0].plot(lln["n_grid"], lln["running_means"][i], lw=1.0, alpha=0.8)
            axes[0, 0].axhline(lln["true_mean"], color="red", ls="--", lw=2, label=f"μ = {lln['true_mean']:.2f}")
            axes[0, 0].set_xscale("log")
            axes[0, 0].set_title("Luật số lớn (LLN)")
            axes[0, 0].legend()

            axes[0, 1].hist(clt["sample_means"], bins=45, density=True, alpha=0.5, label=f"Histogram X̄_{n_clt}")
            axes[0, 1].plot(clt["x_grid"], clt["normal_pdf_grid"], "r-", lw=2, label="Chuẩn CLT")
            axes[0, 1].set_title(f"CLT trên Exp(λ={lam}), n={n_clt}")
            axes[0, 1].legend()

            axes[1, 0].plot(mk["thresholds"], mk["empirical_prob"], "bo-", ms=4, label="Thực nghiệm P(X≥a)")
            axes[1, 0].plot(mk["thresholds"], mk["clipped_markov_bound"], "r--", lw=2, label="Cận Markov")
            axes[1, 0].set_title("Bất đẳng thức Markov")
            axes[1, 0].legend()

            axes[1, 1].plot(cb["epsilons"], cb["empirical_prob"], "go-", ms=4, label="Thực nghiệm P(|X-μ|≥ε)")
            axes[1, 1].plot(cb["epsilons"], cb["clipped_chebyshev_bound"], "r--", lw=2, label="Cận Chebyshev")
            axes[1, 1].set_title("Bất đẳng thức Chebyshev")
            axes[1, 1].legend()

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    elif task.startswith("6."):
        st.subheader("Chương 4 – Sinh mẫu Chuẩn nhiều chiều $\\mathcal{N}(\\mu, \\Lambda)$ bằng Cholesky & Box–Muller")
        mu_txt = st.text_input("Vector kỳ vọng μ:", value="1.5, -1.0")
        cov_mat = matrix_editor("Ma trận hiệp phương sai đối xứng xác định dương Λ", [[4.0, 2.2], [2.2, 2.5]], "ch4_mvn_cov")
        n_samp = st.slider("Số lượng mẫu sinh ra:", 500, 30_000, 5_000, step=500)
        if st.button("Sinh mẫu & Ước lượng lại", type="primary", key="btn_ch4_6"):
            try:
                mu = np.array(parse_number_list(mu_txt))
                L = ch4.cholesky_decomposition(cov_mat)
                samples = ch4.sample_multivariate_normal(mu, cov_mat, n_samples=int(n_samp), seed=42)
                est = ch4.estimate_multivariate_normal(samples)
                c1, c2 = st.columns(2)
                with c1:
                    show_matrix(L, "Ma trận Cholesky L:")
                    st.write(f"`μ̂ = {np.round(est['mean_hat'], 4).tolist()}` (Thật: `{mu.tolist()}`)")
                with c2:
                    show_matrix(est["cov_unbiased"], "Ma trận hiệp phương sai ước lượng Λ̂:")
                if mu.size == 2:
                    fig, ax = plt.subplots(figsize=(6.0, 4.5))
                    ax.scatter(samples[:, 0], samples[:, 1], s=6, alpha=0.25, label="Mẫu sinh qua Cholesky")
                    ax.scatter([mu[0]], [mu[1]], c="red", marker="x", s=120, lw=3, label="μ thật")
                    ax.scatter([est["mean_hat"][0]], [est["mean_hat"][1]], c="gold", edgecolors="black", s=80, label="μ̂")
                    ax.grid(alpha=0.3)
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)
            except Exception as exc:
                st.error(str(exc))

    else:
        st.subheader("Chương 4 – Bài tự đặt: Chẩn đoán Y khoa Bayes & Categorical Naive Bayes")
        tab_med, tab_nb = st.tabs(["4A. Chẩn đoán y khoa nhiều bước Bayes", "4B. Categorical Naive Bayes (Weather Play)"])
        with tab_med:
            c1, c2, c3, c4 = st.columns(4)
            prev = c1.number_input("Tỷ lệ mắc bệnh P(D):", min_value=0.0001, max_value=0.5, value=0.01, format="%.4f")
            sens = c2.slider("Độ nhạy P(+|D):", 0.5, 1.0, 0.99)
            spec = c3.slider("Độ đặc hiệu P(-|~D):", 0.5, 1.0, 0.95)
            n_pos = c4.slider("Số lần xét nghiệm (+):", 1, 5, 2)
            if st.button("Chạy Bayes tuần tự vs Monte Carlo", type="primary", key="btn_ch4_med"):
                med = ch4.sequential_medical_bayes(prev, sens, spec, n_positive_tests=int(n_pos), n_monte_carlo=150_000, seed=42)
                df_m = pd.DataFrame(
                    {
                        "Bước (+)": list(range(1, int(n_pos) + 1)),
                        "Lý thuyết P(D | +...)": np.round(med["analytic_disease_prob_by_step"], 5),
                        "Monte Carlo": np.round(med["mc_disease_prob_by_step"], 5),
                        "Sai số": np.round(med["abs_errors"], 5),
                        "Số ca dương tính MC": med["positive_cohort_sizes"],
                    }
                )
                st.dataframe(df_m, hide_index=True)

        with tab_nb:
            alpha_lap = st.slider("Tham số làm trơn Laplace α:", 0.0, 3.0, 1.0, step=0.25)
            c1, c2, c3, c4 = st.columns(4)
            outlook = c1.selectbox("Outlook:", [(0, "Sunny"), (1, "Overcast"), (2, "Rainy"), (3, "Stormy (chưa gặp khi train!)")], format_func=lambda x: x[1])[0]
            temp = c2.selectbox("Temp:", [(0, "Hot"), (1, "Mild"), (2, "Cool")], format_func=lambda x: x[1])[0]
            hum = c3.selectbox("Humidity:", [(0, "High"), (1, "Normal")], format_func=lambda x: x[1])[0]
            wind = c4.selectbox("Windy:", [(0, "False"), (1, "True")], format_func=lambda x: x[1])[0]
            if st.button("Huấn luyện & Dự đoán Naive Bayes", type="primary", key="btn_ch4_nb"):
                X_tr, y_tr, _, min_cats = ch4.get_weather_play_dataset()
                X_q = np.array([[outlook, temp, hum, wind]], dtype=int)
                clf = ch4.CategoricalNaiveBayes(alpha=float(alpha_lap), min_categories=min_cats).fit(X_tr, y_tr)
                proba = clf.predict_proba(X_q)[0]
                pred = int(clf.predict(X_q)[0])
                m1, m2, m3 = st.columns(3)
                m1.metric("P(Play = No | x)", f"{proba[0]:.4f}")
                m2.metric("P(Play = Yes | x)", f"{proba[1]:.4f}")
                m3.metric("Dự đoán", "Yes" if pred == 1 else "No")
                if show_oracle and alpha_lap > 0:
                    sk = CategoricalNB(alpha=float(alpha_lap), min_categories=list(min_cats)).fit(X_tr, y_tr)
                    sk_p = sk.predict_proba(X_q)[0]
                    oracle_caption("sklearn.CategoricalNB", bool(np.allclose(proba, sk_p, atol=1e-12)), f"max diff = {np.max(np.abs(proba - sk_p)):.2e}")


# ==============================================================================
# 5. CHƯƠNG 5: CÁC BÀI TOÁN TỐI ƯU
# ==============================================================================
def render_ch5(use_sample: bool, show_oracle: bool) -> None:
    solver5 = ch5.Chapter5Solver()
    task = st.sidebar.selectbox(
        "Chọn dạng bài Chương 5:",
        [
            "1. Kiểm tra tập lồi & hàm lồi (Lấy mẫu + Quét Hessian)",
            "2. Quy hoạch tuyến tính (Nhà xuất bản, Vận tải & Cắt vật liệu)",
            "3. Gradient Descent (Fixed / Armijo / Momentum) vs Newton & Quỹ đạo",
            "4. Nhân tử Lagrange (Hệ KKT dạng toàn phương)",
            "5. Quy hoạch toàn phương – Thuyền đến đảo (Đa diện lồi)",
            "6. Ứng dụng ML: Logistic Regression L2 & Hai bài tự đặt",
        ],
    )

    if task.startswith("1."):
        st.subheader("Chương 5 – Kiểm tra tính lồi bằng Định nghĩa lấy mẫu & Quét Hessian (200 điểm)")
        funcs = {
            "f(x,y) = x² + y² (lồi chặt)": lambda z: z[0] ** 2 + z[1] ** 2,
            "f(x,y) = x² + 2y² (lồi chặt)": lambda z: z[0] ** 2 + 2.0 * z[1] ** 2,
            "f(x,y) = x² - y² (yên ngựa, không lồi)": lambda z: z[0] ** 2 - z[1] ** 2,
            "f(x,y) = exp(x) + y² (lồi)": lambda z: np.exp(z[0]) + z[1] ** 2,
            "f(x,y) = x⁴ + y⁴ (lồi)": lambda z: z[0] ** 4 + z[1] ** 4,
            "f(x,y) = sin(x) + y² (không lồi — bẫy kiểm tra 1 điểm!)": lambda z: np.sin(z[0]) + z[1] ** 2,
        }
        choice = st.selectbox("Chọn hàm mẫu kiểm tra trên [-2, 2]²:", list(funcs.keys()), key="ch5_conv_fn")
        f = funcs[choice]
        n_scan = st.slider("Số điểm ngẫu nhiên quét Hessian:", 50, 400, 200, step=50)

        if st.button("Phân tích & Kiểm tra tính lồi", type="primary", key="btn_ch5_1"):
            plan = solver5.analyze({"task": "convexity"})
            st.info(f"**Tag công thức:** `{', '.join(plan['formulas'])}` — {plan['observations'][0]}")
            st.latex(r"f(tx + (1-t)y) \le t f(x) + (1-t)f(y),\qquad \nabla^2 f(x) \succeq 0\ (\forall x \in D)")
            by_def = ch5.is_convex_by_definition(f, 2)
            by_hess, min_eig, worst = ch5.convexity_hessian_scan(f, 2, n_points=int(n_scan))
            c1, c2, c3 = st.columns(3)
            c1.metric("Định nghĩa lấy mẫu (500 cặp)", "Có vẻ lồi" if by_def else "Không lồi")
            c2.metric(f"Quét Hessian ({int(n_scan)} điểm)", "PSD (≥ 0)" if by_hess else "Không PSD")
            c3.metric("Trị riêng nhỏ nhất λ_min", f"{min_eig:.5f}")
            if worst is not None:
                st.write(f"Điểm có trị riêng nhỏ nhất tìm thấy: `{np.round(worst, 4).tolist()}`")
            gx, gy = np.meshgrid(np.linspace(-2, 2, 120), np.linspace(-2, 2, 120))
            gz = np.array([[f(np.array([x, y])) for x in gx[0]] for y in gy[:, 0]])
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            cf = ax.contourf(gx, gy, gz, levels=24, cmap="viridis", alpha=0.85)
            fig.colorbar(cf, ax=ax)
            if worst is not None:
                ax.scatter([worst[0]], [worst[1]], color="red", s=90, marker="X", label="Điểm λ_min")
                ax.legend()
            ax.set_title(f"Đường đồng mức {choice.split(' (')[0]}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            st.pyplot(fig)
            plt.close(fig)

    elif task.startswith("2."):
        st.subheader("Chương 5 – Quy hoạch tuyến tính (LP): Nhà xuất bản, Vận tải & Cắt vật liệu")
        tab_pub, tab_tr, tab_cut = st.tabs(["Nhà xuất bản (Bài giảng)", "Vận tải cân bằng", "Cắt thanh vật liệu"])
        with tab_pub:
            st.latex(r"\min\; 50x_1 + 80x_2 + 100x_3 + 40x_4 \quad \text{s.t.}\quad x_1+x_3=800,\; x_2+x_4=600,\; x_1+x_2\le 1000,\; x_3+x_4\le 800")
            if st.button("Giải bài Nhà xuất bản", type="primary", key="btn_ch5_pub"):
                res = ch5.solve_publisher_transport()
                st.success(f"**Tổng chi phí nhỏ nhất:** `{res['value']:.2f}` nghìn đồng")
                df_p = pd.DataFrame(
                    {"Tuyến vận chuyển": ["Kho C → A", "Kho C → B", "Kho D → A", "Kho D → B"], "Số lượng sách": np.round(res["x"], 4)}
                )
                st.dataframe(df_p, hide_index=True)
                oracle_caption("check_feasibility (độc lập linprog)", res["feasible"], f"max violation = {res['max_violation']:.2e}")

        with tab_tr:
            cost_mat = matrix_editor(
                "Ma trận chi phí c_ij (hàng = Kho phát, cột = Điểm thu)",
                [[4, 6, 8], [5, 3, 7]] if use_sample else [[2, 3], [4, 1]],
                "ch5_tr_cost",
            )
            c1, c2 = st.columns(2)
            sup_txt = c1.text_input("Lượng cung từng kho:", value="30, 40" if use_sample else "20, 30", key="ch5_tr_sup")
            dem_txt = c2.text_input("Lượng cầu từng điểm thu:", value="20, 25, 25" if use_sample else "25, 25", key="ch5_tr_dem")
            if st.button("Giải bài toán Vận tải", type="primary", key="btn_ch5_tr"):
                try:
                    res = ch5.solve_transportation(cost_mat, parse_number_list(sup_txt), parse_number_list(dem_txt))
                    st.success(f"**Tổng chi phí vận tải tối ưu:** `{res['value']:.4f}`")
                    show_matrix(res["shipment"], "Ma trận phương án vận chuyển x_ij:")
                    oracle_caption("check_feasibility", res["feasible"], f"max violation = {res['max_violation']:.2e}")
                except Exception as exc:
                    st.error(str(exc))

        with tab_cut:
            pat_mat = matrix_editor(
                "Ma trận mẫu cắt A (hàng = Loại đoạn, cột = Mẫu cắt)",
                [[2, 1, 0], [0, 1, 2]] if use_sample else [[2, 0], [0, 2]],
                "ch5_cut_A",
            )
            c1, c2 = st.columns(2)
            dem_c = c1.text_input("Nhu cầu mỗi loại đoạn:", value="8, 6", key="ch5_cut_dem")
            wst_c = c2.text_input("Phần dư (waste) mỗi mẫu cắt:", value="1, 2, 1" if use_sample else "1, 1", key="ch5_cut_wst")
            if st.button("Tính phương án Cắt vật liệu", type="primary", key="btn_ch5_cut"):
                try:
                    res = ch5.solve_cutting_stock(pat_mat, parse_number_list(dem_c), parse_number_list(wst_c))
                    st.success(f"**Tổng vật liệu dư nhỏ nhất:** `{res['waste']:.4f}`")
                    st.write(f"**Số thanh theo từng mẫu:** `{np.round(res['cuts'], 4).tolist()}` | **Số đoạn tạo được:** `{np.round(res['produced'], 4).tolist()}`")
                    oracle_caption("check_feasibility", res["feasible"], f"max violation = {res['max_violation']:.2e}")
                except Exception as exc:
                    st.error(str(exc))

    elif task.startswith("3."):
        st.subheader("Chương 5 – So sánh Gradient Descent (Fixed / Armijo / Momentum) & Newton")
        st.latex(r"f(x, y) = (x - 2)^2 + 2(y + 1)^2,\qquad x^* = (2, -1),\quad f(x^*) = 0")
        c1, c2, c3, c4 = st.columns(4)
        x0_1 = c1.number_input("Điểm đầu x₀:", value=-2.0)
        x0_2 = c2.number_input("Điểm đầu y₀:", value=2.0)
        lr_fix = c3.slider("LR (GD cố định):", 0.02, 0.45, 0.10, step=0.02)
        mom = c4.slider("Momentum β:", 0.0, 0.95, 0.80, step=0.05)

        if st.button("Chạy 4 phương pháp & Vẽ quỹ đạo hội tụ", type="primary", key="btn_ch5_3"):
            runs = ch5.compare_gd_and_newton_trajectories(x0=(x0_1, x0_2), lr_fixed=lr_fix, momentum=mom)
            summary_rows = [
                {
                    "Phương pháp": name,
                    "Số vòng lặp": r["iterations"],
                    "Nghiệm (x, y)": str(np.round(r["x"], 5).tolist()),
                    "f(x)": round(r["value"], 8),
                    "||∇f|| cuối": f"{r['grad_norm']:.2e}",
                    "Hội tụ": "Đạt" if r["converged"] else "Chưa",
                }
                for name, r in runs.items()
            ]
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True)

            gx, gy = np.meshgrid(np.linspace(-3.5, 4.5, 220), np.linspace(-3.0, 3.5, 220))
            gz = (gx - 2.0) ** 2 + 2.0 * (gy + 1.0) ** 2
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
            axes[0].contour(gx, gy, gz, levels=20, cmap="Greys")
            for name, r in runs.items():
                p = r["path"]
                axes[0].plot(p[:, 0], p[:, 1], "o-", ms=3, label=f"{name} ({r['iterations']})")
                axes[1].semilogy(np.maximum(r["history"], 1e-16), label=name)
            axes[0].plot(x0_1, x0_2, "ks", ms=7, label="Điểm đầu")
            axes[0].plot(2, -1, "r*", ms=13, label="Nghiệm (2, -1)")
            axes[0].set_title("Đường đồng mức & Quỹ đạo hội tụ")
            axes[0].set_xlabel("x")
            axes[0].set_ylabel("y")
            axes[0].legend(fontsize=8)
            axes[1].set_title("Giá trị hàm mục tiêu f(x_k) (thang log)")
            axes[1].set_xlabel("Vòng lặp")
            axes[1].set_ylabel("f(x_k)")
            axes[1].grid(alpha=0.3)
            axes[1].legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    elif task.startswith("4."):
        st.subheader("Chương 5 – Tối ưu có ràng buộc đẳng thức bằng Nhân tử Lagrange (KKT)")
        st.latex(r"\min_x\; x^T Q x + c^T x \quad \text{s.t.}\quad \sum_{i=1}^n x_i = \text{target}")
        Q_mat = matrix_editor("Ma trận đối xứng xác định dương Q", [[2.0, 0.0], [0.0, 1.0]], "ch5_lag_Q")
        c1, c2 = st.columns(2)
        c_txt = c1.text_input("Vector tuyến tính c:", value="0, 0", key="ch5_lag_c")
        target_val = c2.number_input("Tổng ràng buộc target:", value=1.0, key="ch5_lag_t")
        if st.button("Giải hệ KKT Lagrange", type="primary", key="btn_ch5_4"):
            try:
                res = ch5.solve_lagrange_quadratic(Q_mat, parse_number_list(c_txt), float(target_val))
                m1, m2, m3 = st.columns(3)
                m1.metric("Giá trị tối ưu f(x*)", f"{res['value']:.6f}")
                m2.metric("Nhân tử λ", f"{res['lambda']:.6f}")
                m3.metric("Sai số KKT (stationarity)", f"{res['kkt_stationarity_err']:.2e}")
                st.success(f"**Nghiệm tối ưu x*:** `{np.round(res['x'], 6).tolist()}`")
                if show_oracle:
                    ok = res["kkt_stationarity_err"] < 1e-10 and res["kkt_constraint_err"] < 1e-10
                    oracle_caption("Điều kiện tối ưu KKT giải tích", ok, f"ràng buộc err = {res['kkt_constraint_err']:.2e}")
            except Exception as exc:
                st.error(str(exc))

    elif task.startswith("5."):
        st.subheader("Chương 5 – Quy hoạch toàn phương (QP): Điểm gần nhất trên đa diện lồi (Thuyền đến đảo)")
        st.latex(r"\min_x \frac{1}{2}\|x - a\|_2^2 \quad \text{s.t.}\quad x_{1,\min}\le x_1\le x_{1,\max},\; x_{2,\min}\le x_2\le x_{2,\max}")
        c1, c2, c3, c4 = st.columns(4)
        a1 = c1.number_input("Tọa độ thuyền a₁:", value=6.0)
        a2 = c2.number_input("Tọa độ thuyền a₂:", value=5.0)
        x1_max = c3.number_input("Biên phải đảo x₁_max:", min_value=0.5, value=4.0)
        x2_max = c4.number_input("Biên trên đảo x₂_max:", min_value=0.5, value=3.0)
        if st.button("Tìm điểm cập bờ gần nhất", type="primary", key="btn_ch5_5"):
            try:
                G = [[1, 0], [-1, 0], [0, 1], [0, -1]]
                h = [x1_max, 0.0, x2_max, 0.0]
                res = ch5.nearest_point_on_polytope([a1, a2], G, h, x0=[x1_max / 2, x2_max / 2])
                c_m1, c_m2 = st.columns(2)
                c_m1.metric("Điểm cập bờ tối ưu x*", f"({res['x'][0]:.4f}, {res['x'][1]:.4f})")
                c_m2.metric("Khoảng cách ngắn nhất ||x* - a||₂", f"{res['distance']:.5f}")
                if show_oracle:
                    # Chiếu trực tiếp lên hình hộp [0, x1_max] x [0, x2_max]
                    proj = np.array([np.clip(a1, 0.0, x1_max), np.clip(a2, 0.0, x2_max)])
                    oracle_caption("Phép chiếu giải tích lên hộp lồi", bool(np.allclose(res["x"], proj, atol=1e-5)))

                fig, ax = plt.subplots(figsize=(6.2, 4.4))
                rect = plt.Rectangle((0, 0), x1_max, x2_max, facecolor="#bbf7d0", edgecolor="#15803d", lw=2, label="Đảo (đa diện lồi)")
                ax.add_patch(rect)
                ax.plot([a1, res["x"][0]], [a2, res["x"][1]], "r--", lw=2, label=f"Khoảng cách = {res['distance']:.3f}")
                ax.scatter([a1], [a2], c="blue", s=90, zorder=5, label=f"Thuyền ({a1:g}, {a2:g})")
                ax.scatter([res["x"][0]], [res["x"][1]], c="red", s=90, zorder=5, label="Điểm cập bờ x*")
                ax.set_xlim(-0.5, max(a1, x1_max) + 1.0)
                ax.set_ylim(-0.5, max(a2, x2_max) + 1.0)
                ax.set_aspect("equal", adjustable="box")
                ax.grid(alpha=0.3)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
            except Exception as exc:
                st.error(str(exc))

    else:
        st.subheader("Chương 5 – Ứng dụng ML: Logistic Regression + L2 & Hai bài tự đặt")
        c1, c2 = st.columns(2)
        lr_log = c1.slider("Learning rate:", 0.05, 1.5, 0.5, step=0.05)
        lam_l2 = c2.slider("Hệ số chính quy hóa L2 (λ):", 0.0, 0.2, 0.01, step=0.005)
        if st.button("Huấn luyện Logistic Regression L2 & Chạy Bài cơ bản", type="primary", key="btn_ch5_6"):
            X = np.array([[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [4.5]])
            y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
            res = ch5.logistic_regression_gd(X, y, learning_rate=lr_log, lam=lam_l2)
            pred = res["predict"](X)
            acc = float(np.mean(pred == y)) * 100.0
            m1, m2, m3 = st.columns(3)
            m1.metric("Độ chính xác (train)", f"{acc:.1f}%")
            m2.metric("Số vòng lặp", f"{len(res['history'])}")
            m3.metric("||∇L|| cuối", f"{res['grad_norm']:.2e}")
            st.write(f"**Trọng số `[w₀, w₁]`:** `{np.round(res['weights'], 5).tolist()}` | **Hội tụ:** `{res['converged']}`")

            if show_oracle:
                X1 = np.column_stack([np.ones(len(X)), X])
                def _loss_ref(w: np.ndarray) -> float:
                    p = 1.0 / (1.0 + np.exp(-np.clip(X1 @ w, -30.0, 30.0)))
                    return -float(np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))) + 0.5 * lam_l2 * float(np.sum(w[1:] ** 2))
                opt_ref = optimize.minimize(_loss_ref, np.zeros(2), method="BFGS")
                diff = float(np.max(np.abs(res["weights"] - opt_ref.x)))
                oracle_caption("scipy.optimize.minimize (BFGS)", diff < 1e-2, f"max|w - w_BFGS| = {diff:.2e}")

            fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
            axes[0].plot(res["history"], lw=2)
            axes[0].set_title("Đường cong Loss (Cross-Entropy + L2)")
            axes[0].set_xlabel("Vòng lặp")
            axes[0].set_ylabel("Loss")
            axes[0].grid(alpha=0.3)

            xg = np.linspace(0.0, 5.0, 200)
            axes[1].scatter(X.ravel(), y, c=y, cmap="bwr", edgecolors="k", s=60, zorder=5, label="Dữ liệu mẫu")
            axes[1].plot(xg, res["predict_proba"](xg), "k-", lw=2, label="P(y=1 | x) (Sigmoid)")
            axes[1].axhline(0.5, color="gray", ls="--", lw=1)
            axes[1].set_title("Đường cong xác suất phân loại Sigmoid")
            axes[1].set_xlabel("x")
            axes[1].set_ylabel("P(y=1 | x)")
            axes[1].grid(alpha=0.3)
            axes[1].legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            basic = ch5.solve_custom_basic()
            st.info(
                f"**Bài cơ bản tự đặt `min (x-2)²+2(y+1)²`:** GD = `{np.round(basic['gradient_descent']['x'], 5).tolist()}` "
                f"({basic['gradient_descent']['iterations']} vòng) | Newton = `{np.round(basic['newton']['x'], 5).tolist()}` "
                f"({basic['newton']['iterations']} vòng)."
            )


# ==============================================================================
# 6. CHƯƠNG 6: THỐNG KÊ & ƯỚC LƯỢNG
# ==============================================================================
def render_ch6(use_sample: bool, show_oracle: bool) -> None:
    task = st.sidebar.selectbox(
        "Chọn dạng bài Chương 6:",
        [
            "1. Đặc trưng mẫu & Mô phỏng độ chệch S² vs S'²",
            "2. Phân vị tự cài, Khoảng tin cậy & Mô phỏng Độ phủ",
            "3. Hồi quy OLS (Đóng, PT chuẩn & Gradient Descent)",
            "4. Ước lượng Hợp lý Cực đại (MLE) vs Gradient Ascent",
            "5. Ước lượng MAP (Beta–Bernoulli) & Ảnh hưởng Tiên nghiệm",
            "6. Bài tự đặt: Pin EV, Phân loại Gaussian (Iris) & Ridge–MAP",
        ],
    )

    if task.startswith("1."):
        st.subheader("Chương 6 – Đặc trưng mẫu & Chứng minh độ chệch $E[S^2] = \\frac{n-1}{n}\\sigma^2$")
        data_txt = st.text_input("Mẫu số liệu thô:", value="2, 4, 4, 4, 6")
        c1, c2 = st.columns(2)
        n_bias = c1.slider("Cỡ mẫu n mô phỏng độ chệch:", 2, 30, 5)
        sig2_true = c2.number_input("Phương sai thật σ²:", min_value=0.5, value=10.0)
        if st.button("Tính đặc trưng mẫu & Chạy mô phỏng độ chệch", type="primary", key="btn_ch6_1"):
            try:
                vals = parse_number_list(data_txt)
                s = ch6.raw_sample_stats(vals)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("n", f"{s['n']}")
                m2.metric("Trung bình X̄", f"{s['mean']:.4f}")
                m3.metric("S² (chệch, chia n)", f"{s['s2_biased']:.4f}")
                m4.metric("S'² (không chệch, n-1)", f"{s['s2_unbiased']:.4f}")

                n_grid = np.arange(2, max(16, int(n_bias) + 5))
                e_s2, e_s2u = [], []
                for nv in n_grid:
                    r = ch6.simulate_variance_bias(int(nv), true_sigma2=float(sig2_true), n_simulations=4_000, seed=int(nv))
                    e_s2.append(r["empirical_E_S2"])
                    e_s2u.append(r["empirical_E_S2_unbiased"])
                fig, ax = plt.subplots(figsize=(7.5, 4.0))
                ax.plot(n_grid, e_s2, "ro-", ms=4, label="Thực nghiệm E[S²] (chệch)")
                ax.plot(n_grid, ((n_grid - 1.0) / n_grid) * sig2_true, "k--", label="Lý thuyết (n-1)/n · σ²")
                ax.plot(n_grid, e_s2u, "bs-", ms=4, label="Thực nghiệm E[S'²] (không chệch)")
                ax.axhline(sig2_true, color="green", ls=":", lw=2, label=f"σ² = {sig2_true}")
                ax.set_xlabel("Cỡ mẫu n")
                ax.set_ylabel("Kỳ vọng")
                ax.grid(alpha=0.3)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
            except Exception as exc:
                st.error(str(exc))

    elif task.startswith("2."):
        st.subheader("Chương 6 – Phân vị tự cài ($z, t, \\chi^2$), Khoảng tin cậy & Mô phỏng Độ phủ")
        tab_ci, tab_cov = st.tabs(["Tính khoảng tin cậy cho mẫu", "Mô phỏng độ phủ (≥ 10,000 mẫu)"])
        with tab_ci:
            sample_txt = st.text_input("Dữ liệu mẫu định lượng:", value="472, 488, 495, 465, 481, 479, 490, 476, 484, 470")
            c1, c2, c3 = st.columns(3)
            conf = c1.slider("Mức tin cậy γ:", 0.80, 0.99, 0.95, step=0.01)
            side = c2.selectbox("Loại khoảng:", ["two-sided", "left", "right"])
            known_s2 = c3.number_input("σ² đã biết (nếu xét TH biết σ²):", min_value=0.1, value=225.0)
            p1, p2 = st.columns(2)
            succ = p1.number_input("Số thành công m (tỷ lệ p):", min_value=0, value=70)
            n_prop = p2.number_input("Tổng phép thử n (tỷ lệ p):", min_value=1, value=200)
            if st.button("Tính tất cả Khoảng tin cậy", type="primary", key="btn_ch6_ci"):
                try:
                    x = parse_number_list(sample_txt)
                    ci_mk = ch6.ci_mean_known_var(x, sigma2=float(known_s2), confidence=conf, side=side)
                    ci_mu = ch6.ci_mean_unknown_var(x, confidence=conf, side=side)
                    ci_v = ch6.ci_variance_chi2(x, confidence=conf, side=side)
                    ci_pw = ch6.ci_proportion(int(succ), int(n_prop), confidence=conf, side=side, method="wald")
                    ci_pwi = ch6.ci_proportion(int(succ), int(n_prop), confidence=conf, side=side, method="wilson")
                    df_ci = pd.DataFrame(
                        [
                            {"Tham số": "μ (σ² biết, chuẩn z)", "Cận dưới": ci_mk[0], "Cận trên": ci_mk[1]},
                            {"Tham số": "μ (σ² chưa biết, Student-t)", "Cận dưới": ci_mu[0], "Cận trên": ci_mu[1]},
                            {"Tham số": "σ² (Chi-bình phương χ²)", "Cận dưới": ci_v[0], "Cận trên": ci_v[1]},
                            {"Tham số": "Tỷ lệ p (Wald)", "Cận dưới": ci_pw[0], "Cận trên": ci_pw[1]},
                            {"Tham số": "Tỷ lệ p (Wilson score)", "Cận dưới": ci_pwi[0], "Cận trên": ci_pwi[1]},
                        ]
                    )
                    st.dataframe(df_ci, hide_index=True)
                    if show_oracle:
                        alpha = 1.0 - conf
                        q = 1.0 - 0.5 * alpha if side == "two-sided" else 1.0 - alpha
                        df_val = len(x) - 1
                        err_q = max(
                            abs(ch6.normal_ppf(q) - float(stats.norm.ppf(q))),
                            abs(ch6.student_t_ppf(q, df_val) - float(stats.t.ppf(q, df_val))),
                            abs(ch6.chi2_ppf(q, df_val) - float(stats.chi2.ppf(q, df_val))),
                        )
                        oracle_caption("scipy.stats (norm/t/chi2 ppf)", err_q < 1e-10, f"max quantile err = {err_q:.2e}")
                except Exception as exc:
                    st.error(str(exc))

        with tab_cov:
            n_sim = st.slider("Số lần lặp mô phỏng:", 10_000, 30_000, 15_000, step=5_000)
            conf_c = st.slider("Mức tin cậy γ mục tiêu:", 0.85, 0.99, 0.95, step=0.01, key="ch6_cov_gamma")
            if st.button("Chạy mô phỏng độ phủ", type="primary", key="btn_ch6_cov"):
                cov = ch6.simulate_ci_coverage(confidence=conf_c, n_simulations=int(n_sim), seed=42)
                labels = ["μ (z, 2s)", "μ (t, 2s)", "μ (t, left)", "σ² (χ², 2s)", "p (Wald)", "p (Wilson)"]
                vals = [
                    cov["mean_known_two_sided"],
                    cov["mean_unknown_student_two_sided"],
                    cov["mean_unknown_student_left"],
                    cov["variance_chi2_two_sided"],
                    cov["proportion_wald_two_sided"],
                    cov["proportion_wilson_two_sided"],
                ]
                fig, ax = plt.subplots(figsize=(8.0, 4.0))
                bars = ax.bar(labels, vals, color="steelblue", alpha=0.85)
                ax.axhline(conf_c, color="red", ls="--", lw=2, label=f"γ = {conf_c}")
                ax.set_ylim(max(0.75, conf_c - 0.06), min(1.0, conf_c + 0.04))
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

    elif task.startswith("3."):
        st.subheader("Chương 6 – Ước lượng OLS (Công thức đóng, Phương trình chuẩn Ch.1 & Gradient Descent Ch.3–5)")
        deg = st.slider("Bậc đa thức p:", 1, 5, 3)
        n_pts = st.slider("Số điểm dữ liệu:", 10, 40, 18)
        if st.button("Chạy hồi quy đa thức OLS", type="primary", key="btn_ch6_ols"):
            rng = np.random.default_rng(2026)
            x_obs = np.linspace(-2.5, 2.5, int(n_pts))
            y_true = 1.5 - 0.8 * x_obs + 0.9 * (x_obs**2) - 0.25 * (x_obs**3)
            y_obs = y_true + rng.normal(0.0, 0.65, size=x_obs.size)
            res = ch6.ols_polynomial_fit(x_obs, y_obs, degree=int(deg))
            st.write(f"**Hệ số PT chuẩn (β₀..β_{deg}):** `{np.round(res['coefficients_asc'], 5).tolist()}`")
            st.write(f"**Hệ số Gradient Descent:** `{np.round(res['coefficients_grad_asc'], 5).tolist()}`")
            st.write(f"**MSE:** `{res['mse']:.5f}` | Chênh lệch PT chuẩn vs GD: `{np.max(np.abs(res['coefficients_asc'] - res['coefficients_grad_asc'])):.2e}`")
            if show_oracle:
                np_poly = np.polyfit(x_obs, y_obs, deg=int(deg))
                oracle_caption("np.polyfit", bool(np.allclose(res["coefficients_desc"], np_poly, atol=1e-7)))
            xg = np.linspace(-2.6, 2.6, 250)
            yg = sum(c * (xg**k) for k, c in enumerate(res["coefficients_asc"]))
            fig, ax = plt.subplots(figsize=(7.5, 4.0))
            ax.scatter(x_obs, y_obs, c="black", label="Dữ liệu nhiễu")
            ax.plot(xg, 1.5 - 0.8 * xg + 0.9 * (xg**2) - 0.25 * (xg**3), "g--", label="Hàm bậc 3 gốc")
            ax.plot(xg, yg, "r-", lw=2, label=f"OLS bậc {deg}")
            ax.grid(alpha=0.3)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

    elif task.startswith("4."):
        st.subheader("Chương 6 – Ước lượng Hợp lý Cực đại (MLE): Công thức đóng đối chiếu Gradient Ascent")
        dist = st.selectbox("Chọn mô hình phân phối:", ["Chuẩn 1D N(μ, σ²)", "Categorical(K=3)", "Binomial(m, p)", "Poisson(λ)", "Exponential(λ)"])
        n_obs = st.slider("Cỡ mẫu n:", 50, 1000, 300, step=50)
        if st.button("Chạy MLE Giải tích vs Gradient Ascent", type="primary", key="btn_ch6_mle"):
            rng = np.random.default_rng(42)
            if dist.startswith("Chuẩn"):
                d = rng.normal(3.5, 2.0, size=int(n_obs))
                r = ch6.mle_normal_1d(d, verify_numeric=True)
                st.json(r)
                oracle_caption("Đóng vs Gradient Ascent", abs(r["mu_mle"] - r["mu_numeric"]) < 1e-4 and abs(r["sigma2_mle"] - r["sigma2_numeric"]) < 1e-3)
            elif dist.startswith("Categorical"):
                d = rng.choice([0, 1, 2], size=int(n_obs), p=[0.2, 0.5, 0.3])
                r = ch6.mle_categorical(d, n_categories=3, verify_numeric=True)
                st.write(f"**MLE giải tích:** `{np.round(r['probs_mle'], 6).tolist()}`")
                st.write(f"**Gradient Ascent:** `{np.round(r['probs_numeric'], 6).tolist()}`")
                oracle_caption("Đóng vs Gradient Ascent", bool(np.allclose(r["probs_mle"], r["probs_numeric"], atol=1e-5)))
            elif dist.startswith("Binomial"):
                d = rng.binomial(12, 0.65, size=int(n_obs))
                r = ch6.mle_binomial(d, n_trials_m=12, verify_numeric=True)
                st.json(r)
                oracle_caption("Đóng vs Gradient Ascent", abs(r["p_mle"] - r["p_numeric"]) < 1e-5)
            elif dist.startswith("Poisson"):
                d = rng.poisson(4.2, size=int(n_obs))
                r = ch6.mle_poisson(d, verify_numeric=True)
                st.json(r)
                oracle_caption("Đóng vs Gradient Ascent", abs(r["lam_mle"] - r["lam_numeric"]) < 1e-4)
            else:
                d = rng.exponential(scale=0.4, size=int(n_obs))
                r = ch6.mle_exponential(d, verify_numeric=True)
                st.json(r)
                oracle_caption("Đóng vs Gradient Ascent", abs(r["lam_mle"] - r["lam_numeric"]) < 1e-4)

            rate = ch6.simulate_mle_error_rate(true_lam=2.0, sample_sizes=(50, 200, 800, 3200), n_trials=150, seed=42)
            fig, ax = plt.subplots(figsize=(7.0, 3.6))
            ax.loglog(rate["sample_sizes"], rate["rmse"], "bo-", label="RMSE thực nghiệm λ̂_MLE")
            ax.loglog(rate["sample_sizes"], rate["theoretical_se"], "r--", label="Cận Cramér–Rao λ/√n")
            ax.set_xlabel("Cỡ mẫu n")
            ax.set_ylabel("RMSE")
            ax.set_title("Tốc độ hội tụ MLE theo quy luật 1/√n")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

    elif task.startswith("5."):
        st.subheader("Chương 6 – Ước lượng MAP (Beta–Bernoulli) & Ảnh hưởng của Tiên nghiệm")
        c1, c2, c3, c4 = st.columns(4)
        n_tr = c1.number_input("Tổng phép thử n:", min_value=1, value=20)
        m_sc = c2.number_input("Số lần thành công m:", min_value=0, max_value=int(n_tr), value=min(15, int(n_tr)))
        a_pr = c3.number_input("Tiên nghiệm α:", min_value=1.0, value=4.0)
        b_pr = c4.number_input("Tiên nghiệm β:", min_value=1.0, value=4.0)

        if st.button("Tính MAP vs MLE & Vẽ mật độ Beta", type="primary", key="btn_ch6_map"):
            try:
                est = ch6.map_beta_bernoulli(int(m_sc), int(n_tr), alpha=float(a_pr), beta=float(b_pr))
                m1, m2, m3 = st.columns(3)
                m1.metric("θ_MLE = m/n", f"{est['theta_mle']:.4f}")
                m2.metric("θ_MAP", f"{est['theta_map']:.4f}")
                m3.metric("Kỳ vọng hậu nghiệm", f"{est['posterior_mean']:.4f}")
                th_grid = np.linspace(0.001, 0.999, 400)
                fig, ax = plt.subplots(figsize=(7.5, 4.0))
                ax.plot(th_grid, ch6.beta_pdf(th_grid, a_pr, b_pr), "k--", label=f"Tiên nghiệm Beta({a_pr:g}, {b_pr:g})")
                ax.plot(th_grid, ch6.beta_pdf(th_grid, est["alpha_post"], est["beta_post"]), "b-", lw=2, label=f"Hậu nghiệm Beta({est['alpha_post']:g}, {est['beta_post']:g})")
                ax.axvline(est["theta_mle"], color="red", ls=":", label=f"MLE={est['theta_mle']:.3f}")
                ax.axvline(est["theta_map"], color="green", ls="-.", label=f"MAP={est['theta_map']:.3f}")
                ax.grid(alpha=0.3)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

                study = ch6.study_prior_influence(true_theta=0.7, sample_sizes=(5, 20, 100, 1000), seed=42)
                st.markdown("**Hội tụ MAP → MLE khi cỡ mẫu n tăng (θ thật = 0.7):**")
                st.dataframe(pd.DataFrame(study["records"]), hide_index=True)
            except Exception as exc:
                st.error(str(exc))

    else:
        st.subheader("Chương 6 – Bài tự đặt: Pin EV, Phân loại sinh Gaussian (Iris) & Ridge–MAP")
        tab_ev, tab_ggc, tab_ridge = st.tabs(["6A. Pin EV & Sai lầm z thay t", "6B-1. Phân loại sinh Gaussian (Iris)", "6B-2. Hồi quy MLE vs MAP (Ridge)"])
        with tab_ev:
            if st.button("Chạy thí nghiệm Pin EV (15,000 mẫu lặp)", type="primary", key="btn_ch6_ev"):
                ev = ch6.ev_battery_ci_and_coverage_experiment(n_simulations=15_000, seed=2026)
                c1, c2, c3 = st.columns(3)
                c1.metric("Độ phủ n=25 (Student-t)", f"{ev['coverage_student_n25']:.4f}")
                c2.metric("Độ phủ n=6 (Đúng Student-t)", f"{ev['coverage_small_n_student']:.4f}")
                c3.metric("Độ phủ n=6 (Dùng nhầm z)", f"{ev['coverage_small_n_naive_z']:.4f}")
                st.write(f"Mẫu n=25: `CI 95% μ = [{ev['ci_mean_95'][0]:.2f}, {ev['ci_mean_95'][1]:.2f}]`, `CI 95% σ² = [{ev['ci_var_95'][0]:.2f}, {ev['ci_var_95'][1]:.2f}]`")

        with tab_ggc:
            if st.button("Huấn luyện GaussianGenerativeClassifier trên Iris & Đối chiếu QDA", type="primary", key="btn_ch6_ggc"):
                iris = load_iris()
                ggc4 = ch6.GaussianGenerativeClassifier(unbiased_cov=False, reg_eps=0.0).fit(iris.data, iris.target)
                acc = float(np.mean(ggc4.predict(iris.data) == iris.target))
                st.metric("Độ chính xác phân loại (4 đặc trưng Iris)", f"{acc*100:.2f}%")
                if show_oracle:
                    qda = QuadraticDiscriminantAnalysis().fit(iris.data, iris.target)
                    diff = float(np.max(np.abs(ggc4.predict_proba(iris.data) - qda.predict_proba(iris.data))))
                    oracle_caption("sklearn.QuadraticDiscriminantAnalysis", diff < 1e-10, f"max proba diff = {diff:.2e}")

                X2 = iris.data[:, :2]
                ggc2 = ch6.GaussianGenerativeClassifier(unbiased_cov=False).fit(X2, iris.target)
                xx, yy = np.meshgrid(np.linspace(X2[:, 0].min() - 0.5, X2[:, 0].max() + 0.5, 160), np.linspace(X2[:, 1].min() - 0.5, X2[:, 1].max() + 0.5, 160))
                preds = ggc2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
                fig, ax = plt.subplots(figsize=(6.8, 4.6))
                ax.contourf(xx, yy, preds, alpha=0.28, cmap="viridis")
                ax.scatter(X2[:, 0], X2[:, 1], c=iris.target, cmap="viridis", edgecolors="k", s=30)
                ax.set_xlabel("Sepal length (cm)")
                ax.set_ylabel("Sepal width (cm)")
                ax.set_title("Biên quyết định phân loại sinh Gaussian (MLE + Bayes)")
                st.pyplot(fig)
                plt.close(fig)

        with tab_ridge:
            c1, c2 = st.columns(2)
            sig2 = c1.slider("Phương sai nhiễu σ²:", 0.1, 3.0, 0.5, step=0.1)
            tau2 = c2.slider("Phương sai tiên nghiệm τ²:", 0.05, 2.0, 0.25, step=0.05)
            if st.button("So sánh MLE (OLS bậc 9) vs MAP (Ridge)", type="primary", key="btn_ch6_ridge"):
                rng = np.random.default_rng(2026)
                x_obs = np.linspace(-2.5, 2.5, 18)
                y_fn = lambda t: 1.5 - 0.8 * t + 0.9 * (t**2) - 0.25 * (t**3)
                y_obs = y_fn(x_obs) + rng.normal(0.0, 0.65, size=x_obs.size)
                X_deg9 = np.column_stack([x_obs**k for k in range(1, 10)])
                rr = ch6.linear_regression_mle_map_ridge(X_deg9, y_obs, noise_sigma2=sig2, prior_tau2=tau2, fit_intercept=True)
                st.write(f"**Hệ số điều chuẩn tương đương $\\lambda = \\sigma^2 / \\tau^2 = {rr['lambda_ridge']:.3f}$**")
                if show_oracle:
                    sk_r = Ridge(alpha=rr["lambda_ridge"], fit_intercept=True, solver="cholesky").fit(X_deg9, y_obs)
                    ref = np.concatenate([[sk_r.intercept_], sk_r.coef_])
                    oracle_caption("sklearn.linear_model.Ridge", bool(np.allclose(rr["beta_map"], ref, atol=1e-7)))
                xg = np.linspace(-2.55, 2.55, 220)
                Xg_aug = np.column_stack([np.ones_like(xg)] + [xg**k for k in range(1, 10)])
                fig, ax = plt.subplots(figsize=(7.5, 4.2))
                ax.scatter(x_obs, y_obs, c="black", zorder=4, label="Mẫu nhiễu (n=18)")
                ax.plot(xg, y_fn(xg), "g--", lw=1.8, label="Hàm gốc")
                ax.plot(xg, Xg_aug @ rr["beta_mle"], "r:", lw=1.8, label="MLE / OLS bậc 9 (overfitting)")
                ax.plot(xg, Xg_aug @ rr["beta_map"], "b-", lw=2.2, label=f"MAP / Ridge (λ={rr['lambda_ridge']:.2f})")
                ax.set_ylim(-6.0, 12.0)
                ax.grid(alpha=0.3)
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)


# ==============================================================================
# ĐIỀU HƯỚNG CHÍNH
# ==============================================================================
st.title("Hệ thống Phân tích, Giải Toán & Kiểm chứng ML (Chương 1, 2, 3, 4, 5, 6)")
st.caption("Cụm module hợp nhất `solvers/` • Giải tự cài từ đầu & Đối chiếu Oracle (NumPy / SciPy / SymPy / scikit-learn)")

with st.sidebar:
    st.header("Điều hướng")
    section = st.radio(
        "Chọn khu vực:",
        [
            "Tổng quan & Kiểm chứng Source",
            "Chương 1: Ma trận – Định thức",
            "Chương 2: Không gian Vector & Ánh xạ",
            "Chương 3: Giải tích Ma trận",
            "Chương 4: Tổ hợp & Xác suất",
            "Chương 5: Các bài toán Tối ưu",
            "Chương 6: Thống kê & Ước lượng",
        ],
    )
    use_sample = st.checkbox("Nạp đề mẫu từ bài giảng", value=True)
    show_oracle = st.checkbox("Bật đối chiếu Oracle", value=True)
    st.divider()

if section == "Tổng quan & Kiểm chứng Source":
    render_overview()
elif section == "Chương 1: Ma trận – Định thức":
    render_ch1(use_sample, show_oracle)
elif section == "Chương 2: Không gian Vector & Ánh xạ":
    render_ch2(use_sample, show_oracle)
elif section == "Chương 3: Giải tích Ma trận":
    render_ch3(use_sample, show_oracle)
elif section == "Chương 4: Tổ hợp & Xác suất":
    render_ch4(use_sample, show_oracle)
elif section == "Chương 5: Các bài toán Tối ưu":
    render_ch5(use_sample, show_oracle)
else:
    render_ch6(use_sample, show_oracle)