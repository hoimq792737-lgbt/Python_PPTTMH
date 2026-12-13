import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from mlmath.code1 import (
    is_convex_by_definition, convexity_hessian_scan,
    gradient_descent, newton_method, solve_lagrange_quadratic
)
from mlmath.code2 import (
    solve_publisher_transport, solve_transportation, solve_cutting_stock,
    nearest_point_on_polytope, logistic_regression_gd, check_feasibility
)
from mlmath.code3 import Chapter5Solver, solve_custom_basic, solve_custom_ml

st.set_page_config(page_title="Hệ thống Giải Toán ML – Chương 5", layout="wide")
st.title("Hệ thống Phân tích & Giải Toán ML – Chương 5")
st.caption("Quy trình: Nhập dữ liệu -> Phân tích điều kiện -> Đề xuất công thức -> Giải & kiểm chứng")

with st.sidebar:
    st.header("Cấu hình bài toán")
    task = st.selectbox("Chọn dạng bài toán Chương 5:", [
        "1. Bài toán tối ưu tổng quát",
        "2. Kiểm tra tập lồi và hàm lồi",
        "3. Quy hoạch tuyến tính – Nhà xuất bản",
        "4. Bài toán vận tải",
        "5. Bài toán cắt vật liệu",
        "6. Gradient Descent và Newton",
        "7. Nhân tử Lagrange",
        "8. Quy hoạch toàn phương – Thuyền đến đảo",
        "9. Ứng dụng ML – Logistic Regression",
        "10. Hai bài tự đặt",
    ])
    show_oracle = st.checkbox("Bật đối chiếu kết quả", value=True)

solver = Chapter5Solver()

if task == "1. Bài toán tối ưu tổng quát":
    st.subheader("Dạng 1: Bài toán tối ưu tổng quát")
    st.latex(r"x^* = \arg\min_{x \in D} f(x)")
    st.write("Hàm mục tiêu là hàm cần min/max; D là miền các phương án thỏa mãn ràng buộc.")
    st.info("Các dạng: không ràng buộc, có ràng buộc, quy hoạch tuyến tính, phi tuyến, rời rạc, động và đa mục tiêu.")
    st.markdown("**Quy trình mô hình hóa:** xác định biến -> viết hàm mục tiêu -> viết ràng buộc -> chọn phương pháp -> kiểm tra nghiệm.")

elif task == "2. Kiểm tra tập lồi và hàm lồi":
    st.subheader("Dạng 2: Kiểm tra tính lồi")
    choice = st.selectbox("Chọn hàm mẫu:", [
        "f(x,y) = x^2 + y^2",
        "f(x,y) = x^2 + 2y^2",
        "f(x,y) = x^2 - y^2",
        "f(x,y) = exp(x) + y^2",
        "f(x,y) = x^4 + y^4",
        "f(x,y) = sin(x) + y^2",
    ])
    funcs = {
        "f(x,y) = x^2 + y^2": lambda z: z[0]**2 + z[1]**2,
        "f(x,y) = x^2 + 2y^2": lambda z: z[0]**2 + 2*z[1]**2,
        "f(x,y) = x^2 - y^2": lambda z: z[0]**2 - z[1]**2,
        "f(x,y) = exp(x) + y^2": lambda z: np.exp(z[0]) + z[1]**2,
        "f(x,y) = x^4 + y^4": lambda z: z[0]**4 + z[1]**4,
        "f(x,y) = sin(x) + y^2": lambda z: np.sin(z[0]) + z[1]**2,
    }
    f = funcs[choice]
    if st.button("Phân tích & kiểm tra", type="primary"):
        plan = solver.analyze({"task": "convexity"})
        st.markdown("### [1] Phân tích đầu vào")
        st.write(plan["observations"])
        st.markdown("### [2] Công thức phù hợp được chọn")
        st.info("Tag: `CH5_F03_CONVEX_FUNCTION` và `CH5_F04_HESSIAN`")
        st.latex(r"f(tx+(1-t)y) \leq tf(x)+(1-t)f(y),\quad \nabla^2 f(x) \succeq 0")
        by_def = is_convex_by_definition(f, 2)
        by_hess, min_eig, worst = convexity_hessian_scan(f, 2)
        st.markdown("### [3] Kết quả kiểm tra")
        c1, c2 = st.columns(2)
        c1.metric("Kiểm tra theo định nghĩa (lấy mẫu)", "Có vẻ lồi" if by_def else "Không lồi")
        c2.metric("Hessian trên 200 điểm ngẫu nhiên", "Bán xác định dương" if by_hess else "Không bán xác định dương")
        st.write("Trị riêng nhỏ nhất tìm được:", round(min_eig, 5))
        if worst is not None:
            st.write("Tại điểm:", np.round(worst, 3).tolist())
        st.caption("Lưu ý: quét Hessian trên miền [-2, 2]² chỉ là kiểm tra bằng lấy mẫu, không phải chứng minh.")

elif task == "3. Quy hoạch tuyến tính – Nhà xuất bản":
    st.subheader("Dạng 3: Bài toán nhà xuất bản trong bài giảng")
    st.write("Chuyển 800 cuốn tới A và 600 cuốn tới B từ hai kho C (1000 cuốn) và D (800 cuốn).")
    st.latex(r"\min 50x_1+80x_2+100x_3+40x_4")
    st.latex(r"x_1+x_3=800,\quad x_2+x_4=600")
    st.latex(r"x_1+x_2\leq1000,\quad x_3+x_4\leq800,\quad x_i\geq0")
    if st.button("Phân tích & Giải bài toán", type="primary"):
        plan = solver.analyze({"task": "linear_programming"})
        st.markdown("### [1] Phân tích đầu vào")
        st.write(plan["observations"])
        st.markdown("### [2] Công thức phù hợp được chọn")
        st.info("Tag: `CH5_F01_GENERAL_OPT` & `CH5_F05_LINEAR_PROGRAMMING`")
        st.markdown("### [3] Kết quả giải")
        res = solve_publisher_transport()
        st.write("Các biến [C→A, C→B, D→A, D→B]:", np.round(res["x"], 4).tolist())
        st.success(f"Chi phí nhỏ nhất: {res['value']:.2f} nghìn đồng")
        chk = check_feasibility(res["x"], A_ub=[[1, 1, 0, 0], [0, 0, 1, 1]], b_ub=[1000, 800],
                                A_eq=[[1, 0, 1, 0], [0, 1, 0, 1]], b_eq=[800, 600])
        st.write("Kiểm tra độc lập các ràng buộc cung, cầu, x ≥ 0:",
                 "đạt" if chk["feasible"] else "KHÔNG đạt", f"(vi phạm lớn nhất = {chk['max_violation']:.1e})")

elif task == "4. Bài toán vận tải":
    st.subheader("Dạng 4: Bài toán vận tải cân bằng")
    cost = np.array([[4, 6, 8], [5, 3, 7]], dtype=float)
    st.write("Ma trận chi phí mẫu:")
    st.dataframe(pd.DataFrame(cost, index=["Kho 1", "Kho 2"], columns=["Điểm thu 1", "Điểm thu 2", "Điểm thu 3"]))
    supply = [30, 40]
    demand = [20, 25, 25]
    if st.button("Giải bài toán vận tải", type="primary"):
        res = solve_transportation(cost, supply, demand)
        st.write("Lượng hàng vận chuyển:")
        st.dataframe(pd.DataFrame(np.round(res["shipment"], 3)))
        st.success(f"Tổng chi phí nhỏ nhất: {res['value']:.3f}")

elif task == "5. Bài toán cắt vật liệu":
    st.subheader("Dạng 5: Bài toán cắt thanh vật liệu")
    st.write("Ví dụ minh họa: 2 loại đoạn cần cắt; mỗi cột là một mẫu cắt có sẵn.")
    patterns = np.array([[2, 1, 0], [0, 1, 2]], dtype=float)
    demand = [8, 6]
    waste = [1, 2, 1]
    st.write("Ma trận số đoạn thu được từ các mẫu:")
    st.dataframe(pd.DataFrame(patterns, index=["Đoạn loại 1", "Đoạn loại 2"],
                              columns=["Mẫu 1", "Mẫu 2", "Mẫu 3"]))
    if st.button("Tính phương án cắt", type="primary"):
        res = solve_cutting_stock(patterns, demand, waste)
        st.write("Số thanh theo từng mẫu:", np.round(res["cuts"], 3).tolist())
        st.write("Số đoạn tạo được:", np.round(res["produced"], 3).tolist())
        st.success(f"Tổng vật liệu dư nhỏ nhất theo mô hình: {res['waste']:.3f}")

elif task == "6. Gradient Descent và Newton":
    st.subheader("Dạng 6: So sánh Gradient Descent và Newton")
    st.latex(r"f(x,y)=(x-2)^2+2(y+1)^2")
    f = lambda z: (z[0]-2)**2 + 2*(z[1]+1)**2
    grad = lambda z: np.array([2*(z[0]-2), 4*(z[1]+1)])
    hess = lambda z: np.array([[2., 0.], [0., 4.]])
    rate = st.slider("Learning rate", 0.01, 0.5, 0.2)
    if st.button("Chạy hai phương pháp", type="primary"):
        gd = gradient_descent(f, grad, [0, 0], learning_rate=rate,
                              max_iter=1000, momentum=0.2, backtracking=True)
        nt = newton_method(f, grad, hess, [0, 0])
        c1, c2 = st.columns(2)
        c1.metric("GD – số vòng lặp", gd["iterations"])
        c2.metric("Newton – số vòng lặp", nt["iterations"])
        if not gd["converged"]:
            st.warning(f"GD chưa hội tụ sau {gd['iterations']} vòng (chuẩn gradient = {gd['grad_norm']:.2e}). "
                       "Thử giảm learning rate.")
        st.write("Nghiệm GD:", np.round(gd["x"], 5).tolist())
        st.write("Nghiệm Newton:", np.round(nt["x"], 5).tolist())
        fig, ax = plt.subplots()
        ax.plot(gd["history"], label="Gradient Descent")
        ax.plot(nt["history"], label="Newton")
        ax.set_xlabel("Lần lặp")
        ax.set_ylabel("Giá trị hàm mục tiêu")
        ax.legend()
        st.pyplot(fig)

elif task == "7. Nhân tử Lagrange":
    st.subheader("Dạng 7: Tối ưu có ràng buộc đẳng thức")
    st.write("Tìm min xᵀQx với điều kiện tổng các thành phần của x bằng 1.")
    Q = np.array([[2., 0.], [0., 1.]])
    c = np.array([0., 0.])
    if st.button("Giải bằng Lagrange", type="primary"):
        res = solve_lagrange_quadratic(Q, c, 1.0)
        st.write("Nghiệm x:", np.round(res["x"], 5).tolist())
        st.write("Nhân tử lambda:", round(res["lambda"], 5))
        st.success(f"Giá trị nhỏ nhất: {res['value']:.5f}")

elif task == "8. Quy hoạch toàn phương – Thuyền đến đảo":
    st.subheader("Dạng 8: Tìm điểm gần nhất trên đa diện lồi")
    st.write("Vị trí thuyền a=(6,5); đảo là hình chữ nhật 0≤x₁≤4, 0≤x₂≤3.")
    st.latex(r"\min_x \frac12\|x-a\|_2^2,\quad 0\leq x_1\leq4,\;0\leq x_2\leq3")
    a = [6, 5]
    G = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    h = [4, 0, 3, 0]
    if st.button("Tìm điểm cập bờ gần nhất", type="primary"):
        res = nearest_point_on_polytope(a, G, h, x0=[2, 2])
        st.write("Điểm cập bờ:", np.round(res["x"], 5).tolist())
        st.success(f"Khoảng cách ngắn nhất: {res['distance']:.5f}")

elif task == "9. Ứng dụng ML – Logistic Regression":
    st.subheader("Dạng 9: Huấn luyện Logistic Regression có L2")
    X = np.array([[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [4.5]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    if st.button("Huấn luyện mô hình", type="primary"):
        res = logistic_regression_gd(X, y, learning_rate=0.5, lam=0.01)
        pred = res["predict"](X)
        st.write("Trọng số:", np.round(res["weights"], 4).tolist())
        st.write("Nhãn dự đoán:", pred.tolist())
        st.success(f"Độ chính xác trên dữ liệu minh họa: {np.mean(pred == y)*100:.1f}%")
        st.write(f"Hội tụ: {res['converged']} – chuẩn gradient cuối = {res['grad_norm']:.2e} – "
                 f"số vòng lặp = {len(res['history'])}")
        fig, ax = plt.subplots()
        ax.plot(res["history"])
        ax.set_xlabel("Vòng lặp")
        ax.set_ylabel("Loss")
        st.pyplot(fig)

else:
    st.subheader("Dạng 10: Hai bài tự đặt")
    st.markdown("**Bài cơ bản:** Tìm min (x−2)² + 2(y+1)².")
    st.markdown("**Bài ứng dụng ML:** Phân loại nhị phân bằng Logistic Regression có L2.")
    if st.button("Chạy hai bài tự đặt", type="primary"):
        basic = solve_custom_basic()
        ml = solve_custom_ml()
        st.write("Nghiệm GD:", np.round(basic["gradient_descent"]["x"], 4).tolist())
        st.write("Nghiệm Newton:", np.round(basic["newton"]["x"], 4).tolist())
        st.write("Trọng số Logistic Regression:", np.round(ml["weights"], 4).tolist())
        st.write("Loss cuối:", float(ml["history"][-1]), "– hội tụ:", ml["converged"])
