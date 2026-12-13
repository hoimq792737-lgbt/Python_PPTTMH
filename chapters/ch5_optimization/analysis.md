# Phân tích – Chương 5: Các Bài Toán Tối Ưu Hóa

*(Mọi số liệu dưới đây được đo trực tiếp từ lần chạy thật trên Python 3.12.16, NumPy 2.5.5, SciPy, pytest 9.2.0.)*

---

## 1. Nội dung đã cài đặt

Chương 5 triển khai đầy đủ 5 nhóm bài toán tối ưu trọng tâm của học phần trong `src/mlmath/` (`code1.py`, `code2.py`, `code3.py`) kèm kho công thức `CH5_F01`–`CH5_F10`, trực quan hóa quỹ đạo (`examples/ve_quydao.py`) và giao diện Streamlit (`examples/app_ch5.py`):

1. **Kiểm tra tính lồi:** Theo định nghĩa trên các cặp điểm ngẫu nhiên (`is_convex_by_definition`) và qua ma trận Hessian (`is_convex_by_hessian`, `convexity_hessian_scan` quét 200 điểm, báo trị riêng nhỏ nhất) trên nhiều hàm lồi, lồi chặt và không lồi (gồm phản ví dụ `sin(x) + y²`).
2. **Tối ưu không ràng buộc:** Gradient Descent (bước cố định, bước giảm dần, Armijo backtracking, kết hợp momentum có reset vận tốc khi hướng lệch khỏi hướng giảm) và phương pháp Newton có điều chỉnh Levenberg $H + \mu I$ khi Hessian bất định.
3. **Tối ưu có ràng buộc đẳng thức (Nhân tử Lagrange):** Giải hệ tuyến tính KKT đóng cho bài toàn phương có ràng buộc $Ax = b$ (`solve_lagrange_quadratic`).
4. **Quy hoạch tuyến tính (LP) & Quy hoạch toàn phương (QP):** Bài Nhà xuất bản (4 biến), bài Vận tải cân bằng & **vận tải mở** (`allow_unbalanced=True` tự thêm điểm phát/thu giả chi phí 0), bài Cắt thanh vật liệu (`scipy.optimize.linprog` HiGHS kèm hàm kiểm tra độc lập `check_feasibility`), và bài Thuyền tới đảo trên đa diện lồi (`nearest_point_on_polytope`).
5. **Hai bài toán tự đặt:** Bài cơ bản `min (x - 2)² + 2(y + 1)²` so sánh các biến thể GD với Newton, và bài ứng dụng ML huấn luyện **Hồi quy Logistic + điều chuẩn L2** đối chiếu `scipy.optimize.minimize`.

---

## 2. Kết quả chính & Kiểm chứng độc lập (`28 / 28 PASSED`)

Lệnh chạy: `pytest -v chapters/ch5_optimization/tests/test_ch5.py` → **28 / 28 PASSED**:

| Bài toán | Nghiệm tự cài đặt | Oracle đối chiếu độc lập | Trạng thái |
|---|---|---|---|
| **Nhà xuất bản (LP 4 biến)** | $x = (800, 0, 0, 600)$, tổng chi phí $= \mathbf{64\,000}$ | Giải tay + `check_feasibility` (vi phạm `0.0`) | PASS |
| **Vận tải cân bằng** (`[30,40]` vs `[20,25,25]`) | $x = [[20,0,10], [0,25,15]]$, tổng chi phí $= \mathbf{340}$ | Tính tay $80 + 80 + 75 + 105 = 340$ | PASS |
| **Vận tải mở** (thừa cung `[30,60]` & thiếu cung `[30,40]`) | Tự thêm điểm thu/phát giả lượng `10` (cước `0`), chi phí $= \mathbf{235}$ | Tính tay & tổng hàng/cột khớp tuyệt đối | PASS |
| **Cắt thanh vật liệu** | 4 mẫu 1 + 3 mẫu 3, tổng phần dư $= \mathbf{7}$ | Tính tay + `check_feasibility` | PASS |
| **Thuyền đến đảo (QP trên đa diện lồi)** | Điểm gần nhất $(4, 3)$, khoảng cách $= 2\sqrt{2} \approx \mathbf{2.8284}$ | Hình học giải tích trên biên đa diện | PASS |
| **Nhân tử Lagrange ($Ax = b$)** | $x = (1/3, 2/3)$, $\lambda = -4/3$; cả ca $c \ne 0$ | Điều kiện KKT giải tích (phần dư `0.00e+00`) | PASS |
| **Logistic Regression + L2** | $w \approx (-8.20, 3.28)$, `converged = True` | `scipy.optimize.minimize` (sai số `< 3e-4`) | PASS |

---

## 3. So sánh định lượng Gradient Descent và Newton

Thí nghiệm chạy thật từ `src/mlmath/code1.py` trên hàm lồi chặt $f(x, y) = (x - 2)^2 + 2(y + 1)^2$ (hằng số Lipschitz $L = \lambda_{\max}(H) = 4$, nghiệm đúng $(2, -1)$, $f^* = 0$) từ điểm khởi đầu $x_0 = (-2, 2)$ với ngưỡng dừng $\|\nabla f(x_k)\|_2 < 10^{-7}$:

| Phương pháp & Cấu hình | Số vòng lặp | $f(x_k)$ cuối | $\|\nabla f(x_k)\|_2$ | Hội tụ | Nhận xét |
|---|---:|---:|---:|:---:|---|
| **GD cố định (`lr = 0.1`)** | `82` | $2.05 \times 10^{-15}$ | $9.05 \times 10^{-8}$ | ✅ | Ổn định, hội tụ tuyến tính đều |
| **GD cố định (`lr = 0.2`)** | `36` | $1.70 \times 10^{-15}$ | $8.25 \times 10^{-8}$ | ✅ | Nhanh hơn ~2.3× vì gần bước tối ưu $2/(m+L) = 1/3$ |
| **GD cố định (`lr = 0.5 = 2/L`)** | `100` *(max)* | $1.80 \times 10^{1}$ | $1.20 \times 10^{1}$ | ❌ | Dao động qua lại biên $2/L$, không giảm được $y$ |
| **GD bước giảm dần (`lr0 = 0.4`)** | `111` | $2.23 \times 10^{-15}$ | $9.44 \times 10^{-8}$ | ✅ | Chậm dần ở cuối do $\eta_k \propto 1/\sqrt{k}$ |
| **GD Momentum (`lr = 0.05, β = 0.8`)** | `55` | $3.24 \times 10^{-16}$ | $4.47 \times 10^{-8}$ | ✅ | Quán tính giảm dao động theo trục có độ cong lớn |
| **GD Armijo + Momentum (`lr0 = 0.2, β = 0.9`)** | `59` | $5.11 \times 10^{-17}$ | $2.02 \times 10^{-8}$ | ✅ | Reset vận tốc khi $g\cdot v \le 0$ sửa triệt để lỗi dừng sớm cũ |
| **GD Armijo backtracking (`lr0 = 1.0`)** | `2` | $0.00$ | $0.00$ | ✅ | Tự co bước đúng về $0.5$ và $0.25$ cho hàm toàn phương trục chính |
| **Newton (Hessian chính xác)** | **`1`** | **`0.00`** | **`0.00`** | ✅ | **Nhảy thẳng tới nghiệm tối ưu sau đúng 1 bước!** |

*(Ghi chú thêm trên bài toán phi toàn phương Logistic Regression + L2 trong Mini-pipeline C1: Newton giải bằng Gauss–Jordan Ch.1 chỉ cần **7 vòng** so với **236 vòng** của GD Armijo — nhanh hơn ~34 lần.)*

---

## 4. Trả lời 3 Câu hỏi Phản biện Chương 5 (Đề bài Mục 4)

### (a) Vì sao với hàm lồi mọi cực tiểu địa phương đều là cực tiểu toàn cục?
**Chứng minh phản chứng trực tiếp từ định nghĩa hàm lồi:**  
Giả sử $f: C \to \mathbb{R}$ là hàm lồi trên tập lồi $C$ và $x^*$ là một **cực tiểu địa phương** của $f$ (tồn tại bán kính $r > 0$ sao cho $f(x^*) \le f(z)$ với mọi $z \in C \cap B(x^*, r)$).  
Giả sử phản chứng $x^*$ **không phải** cực tiểu toàn cục: khi đó tồn tại $y \in C$ sao cho $f(y) < f(x^*)$. Xét điểm trên đoạn thẳng nối $x^*$ và $y$:
$$z_t = (1 - t)x^* + t y \in C \quad \text{với } t \in (0, 1).$$
Chọn $t \in (0, 1)$ đủ nhỏ sao cho $\|z_t - x^*\|_2 = t\|y - x^*\|_2 < r$ (tức $z_t \in B(x^*, r)$). Vì $f$ là hàm lồi và $f(y) < f(x^*)$:
$$f(z_t) \le (1 - t)f(x^*) + t f(y) < (1 - t)f(x^*) + t f(x^*) = f(x^*).$$
Điều này **mâu thuẫn** với giả thiết $x^*$ là cực tiểu địa phương trên $B(x^*, r)$. Do đó mọi cực tiểu địa phương của hàm lồi bắt buộc là **cực tiểu toàn cục** (và nếu $f$ lồi chặt thì cực tiểu toàn cục là **duy nhất**).

### (b) Phương pháp Newton hội tụ nhanh hơn Gradient Descent nhưng đắt ở đâu?
Newton đạt **tốc độ hội tụ bậc hai** ($\|x_{k+1} - x^*\| \le C\|x_k - x^*\|^2$) gần nghiệm — chỉ mất 1 bước trên hàm toàn phương và ~5–10 bước trên Logistic Regression, so với hội tụ tuyến tính của GD. Tuy nhiên với số chiều tham số $d$ lớn (hàng chục nghìn đến hàng tỷ tham số trong học sâu), Newton trở nên cực kỳ đắt ở **3 điểm**:
1. **Chi phí tính & lưu trữ ma trận Hessian:** Phải tính $O(d^2)$ đạo hàm bậc hai và cấp phát bộ nhớ **$O(d^2)$** cho $H(x_k) \in \mathbb{R}^{d \times d}$ (so với chỉ $O(d)$ của GD).
2. **Chi phí giải hệ tuyến tính ở mỗi vòng lặp:** Mỗi bước phải giải $H(x_k) \Delta x_k = -\nabla f(x_k)$ (bằng khử Gauss/Cholesky) tốn **$O(d^3)$** phép tính (so với chỉ $O(d)$ ở mỗi bước GD).
3. **Độ nhạy khi $H(x_k)$ không xác định dương hoặc suy biến:** Ở các hàm không lồi, $H(x_k)$ có thể có trị riêng âm (hướng Newton đi về cực đại hoặc điểm yên ngựa) nên phải cộng thêm số hạng điều chỉnh Levenberg $H + \mu I$ và kết hợp line search. Trong thực tế ML cỡ lớn người ta thường dùng các phương pháp trung gian như **Quasi-Newton (BFGS / L-BFGS)** hoặc **SGD / Adam**.

### (c) Bài vận tải mở khác bài vận tải cân bằng ở điểm nào và AI có xử lý đúng không?
- **Khác biệt bản chất:**
  - **Vận tải cân bằng:** Tổng lượng cung bằng đúng tổng lượng cầu ($\sum_{i=1}^m a_i = \sum_{j=1}^n b_j$), nên mọi ràng buộc cung và cầu đều là **đẳng thức** ($\sum_j x_{ij} = a_i$ và $\sum_i x_{ij} = b_j$).
  - **Vận tải mở:** Tổng cung $\ne$ tổng cầu ($\sum a_i \ne \sum b_j$). Để quy về dạng cân bằng chuẩn, phải **bổ sung điểm giả có đơn giá vận chuyển bằng 0**:
    - Nếu **thừa cung** ($\sum a_i > \sum b_j$): thêm **1 điểm thu giả** (cột mới chi phí $0$) với nhu cầu $b_{n+1} = \sum a_i - \sum b_j$ (lượng hàng gửi tới cột giả là lượng tồn kho không chuyển đi).
    - Nếu **thiếu cung** ($\sum a_i < \sum b_j$): thêm **1 điểm phát giả** (hàng mới chi phí $0$) với lượng cung $a_{m+1} = \sum b_j - \sum a_i$ (lượng hàng từ hàng giả là phần cầu chưa được đáp ứng).
- **Đánh giá AI có xử lý đúng không?**  
  - **Ở bản mã gốc do AI sinh ban đầu:** **CHƯA ĐẦY ĐỦ.** AI chỉ cài `solve_transportation` cho ca cân bằng và ném `ValueError("Bài toán chưa cân bằng. Cần thêm điểm giả trước khi giải.")` mà chưa tự động xử lý bài vận tải mở (đã ghi nhận rõ ở `docs/risks.md` mục 6).
  - **Sau khi rà soát & bổ sung:** Đã mở rộng `solve_transportation(..., allow_unbalanced=True)` tự động thêm cột thu giả hoặc hàng phát giả với chi phí $0$ (vẫn giữ mặc định `allow_unbalanced=False` để bảo toàn hành vi báo lỗi khi người dùng yêu cầu bài cân bằng), kèm kiểm thử `test_open_transportation_adds_dummy_and_solves` đối chiếu nghiệm tính tay ($235.0$) cho cả hai trường hợp thừa cung và thiếu cung.

---

## 5. Hạn chế & Hướng cải tiến

- **Kiểm tra tính lồi bằng lấy mẫu (`is_convex_by_definition`, `convexity_hessian_scan`):** Chỉ có giá trị bác bỏ chính xác (tìm ra phản ví dụ) chứ không thay thế được chứng minh giải tích trên toàn miền $\mathbb{R}^d$.
- **Quy hoạch toàn phương (`nearest_point_on_polytope`):** Hiện dùng `scipy.optimize.minimize(..., method="SLSQP")`; có thể mở rộng thêm bản tự cài **Projected Gradient** hoặc **Frank–Wolfe** (phần nâng cao) để giảm phụ thuộc bộ giải ngoài.
- **Lớp `Chapter5Solver`:** Hiện hỗ trợ các dạng bài cơ bản đã đặt trước; có thể mở rộng thêm bài toán tối ưu có cả ràng buộc đẳng thức lẫn bất đẳng thức tổng quát (điều kiện KKT bổ sung bù).
