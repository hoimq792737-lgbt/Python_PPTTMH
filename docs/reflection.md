# Báo Cáo Phản Tư Vibe Coding (Phần C2 — `reflection.pdf`)

> **Học phần:** Phương pháp Toán cho Máy học (Python với Vibe Coding)  
> **Kho mã nguồn:** `hoimq792737-lgbt/Python_PPTTMH`  
> **Phạm vi phản tư:** Toàn bộ Phần A (`flow/` + Pilot), Phần B (6 chương Ch.1–Ch.6) và Phần C1 (`integration/` + `solvers/` + `app.py`).

---

## 1. Thống kê tổng hợp quá trình Vibe Coding

Toàn bộ kho mã sau khi chuẩn hóa theo cây nộp bài Mục 6 đạt **346 / 346 kiểm thử tự động (`pytest`) PASS bằng 1 lệnh duy nhất** (`30.84s`), **12 / 12 nhóm Oracle** trong `solvers/runner.py` PASS và **34 / 34 dạng bài** trên giao diện `app.py` PASS.

| Phạm vi | Số mục Prompt / Phiên ghi nhận | Số lỗi thực tế phát hiện | Phân loại lỗi chính | Bước của Flow phát hiện lỗi | Kết quả `pytest` cuối |
|---|---:|---:|---|---|---|
| **Phần A — Pilot (`flow/`)** | 2 | 1 | Lỗi số học (`catastrophic cancellation` phương sai) | Bước 5 (Đọc mã) & Bước 6 (Oracle bất biến tịnh tiến) | **4 passed** |
| **Chương 1 (`ch1_linear_algebra`)** | 5 | 4 | Kỳ vọng test sai `tol`, ma trận $A(m)$ triệt tiêu $m$, ngoại lệ bậc 8, `--quick` `IndexError` | Bước 6 (Chạy `pytest` & ví dụ trên môi trường sạch) | **263 passed** |
| **Chương 2 (`ch2_vector_spaces`)** | 6* | 3 | Lỗi API Matplotlib 3.10+, thiếu kiểm đối xứng `cholesky_decomposition`, thiếu `conftest.py` | Bước 5 (Rà soát biên) & Bước 6 (Test đồ thị & biên) | **16 passed** |
| **Chương 3 (`ch3_matrix_calculus`)** | 4* | 2 | File bản sao trùng lặp, hướng thử $h=(a,a)$ rơi vào nón đẳng hướng của Hessian điều hòa | Bước 6 (`pytest` Taylor 2D) & Bước 8 (Chuẩn hóa repo) | **6 passed** |
| **Chương 4 (`ch4_probability`)** | 8 | 4 | Lỗi số học `erf(z)` tại $|z|>3.5$, biên `0*(-inf)`/`ln(0)`, `bool` là `int`, suy biến `Var(X-Y)=0` | Bước 6 (Đối chiếu `scipy.special/stats` & test biên) | **13 passed** |
| **Chương 5 (`ch5_optimization`)** | 7 | 5 | Hội tụ giả GD+momentum, Hessian 1 điểm, thiếu `check_feasibility`, Logistic chưa hội tụ, **Oracle SLSQP sai** | Bước 5 (Review thuật toán) & Bước 6 (Kiểm KKT & `scipy`) | **27 passed** |
| **Chương 6 (`ch6_estimation`)** | 7 | 3 | Thiếu hệ số $1/\sqrt{2}$ trong `std_normal_cdf`, tràn bước Armijo log-likelihood, nhầm `ddof=1` vs `ddof=0` | Bước 6 (Đối chiếu `scipy.stats`, `sklearn` QDA, CI 20k mẫu) | **8 passed** |
| **Tích hợp (`integration/`, `solvers/`)** | 4 | 3 | Xung đột gói `mlmath` giữa Ch.1 & Ch.5, `runpy` warning, đoán nhầm tên hàm/khóa khi nối pipeline | Bước 6 (Chạy 1 lệnh `pytest`) & Bước 8 (Tích hợp C1) | **9 passed** (`1 + 8`) |
| **TỔNG CỘNG** | **43 mục** | **25 lỗi** | **Toán/Logic: 7 · Số học/Biên: 9 · API/Cấu trúc: 7 · Oracle/Test: 2** | **Đa số phát hiện ở Bước 5–6 (Cổng QG2 & QG3)** | **346 / 346 PASS** |

*(Ghi chú: Dấu `*` ở Ch.2 và Ch.3 gồm cả đặc tả tái lập từ mã nguồn gốc do nhóm chưa lưu log hội thoại ban đầu và các phiên sửa lỗi thực tế có log 8 trường. Tỷ lệ mã AI sinh đúng tuyệt đối ngay lần chạy đầu không cần chỉnh sửa ở các phiên có log trực tiếp ước đạt khoảng **55%–60%**; gần **40%–45%** còn lại cần ít nhất 1 vòng lặp gỡ lỗi ở Bước 7 để đạt chuẩn số học, biên và tích hợp.)*

---

## 2. Năm (05) lỗi đáng nhớ nhất của AI — Phân tích & Bài học

### Lỗi 1 (Số học — Chương 4): Triệt tiêu chữ số có nghĩa của chuỗi Maclaurin `erf(z)` khi $|z| > 3.5$
- **Mô tả:** Khi tự cài hàm sai số $\operatorname{erf}(z)$ (không dùng `math.erf`) để tính CDF chuẩn $\Phi(z)$, AI viết một vòng lặp khai triển Maclaurin đan dấu dùng chung cho mọi $z \in \mathbb{R}$.
- **Nguyên nhân:** Với $|z| > 3.5$, các số hạng trung gian của chuỗi Maclaurin đan dấu phình lên hàng chục bậc trước khi triệt tiêu nhau, làm `float64` mất sạch chữ số có nghĩa (catastrophic cancellation).
- **Cách phát hiện:** Bước 6 — đối chiếu `erf_approx(z)` với `scipy.special.erf` trên toàn đoạn $[-6, 6]$ và kiểm định phân vị đuôi xa ở Chương 6.
- **Cách sửa:** Chia miền tính: giữ chuỗi lũy thừa khi $|z| \le 3.5$ và chuyển sang **phân số liên tục Legendre** cho $\operatorname{erfc}(|z|)$ khi $|z| > 3.5$ → sai số giảm xuống $< 10^{-14}$ trên toàn trục thực.

### Lỗi 2 (Thuật toán & Oracle — Chương 5): "Hội tụ giả" ở GD + Momentum và Oracle `SLSQP` tự sai trên Lagrange
- **Mô tả:** (a) Gradient Descent với backtracking + momentum dừng ngay sau 3 vòng tại $x = (2, -1.68)$, $f = 0.92$ (nghiệm thật $(2, -1)$, $f = 0$); (b) Khi kiểm tra bài toán nhân tử Lagrange có $c \ne 0$, đối chiếu `scipy.optimize.minimize(..., method="SLSQP")` mặc định lại ra `(-0.5, 1.5)` khác mã tự cài `(-0.25, 1.25)`.
- **Nguyên nhân:** (a) Điều kiện dừng đặt theo độ dài bước $\|x_{\text{new}} - x\| < \text{tol}$ nên khi backtracking co bước về $10^{-10}$, vòng lặp tưởng đã hội tụ; (b) `SLSQP` với dung sai mặc định dừng sớm trước khi thỏa KKT.
- **Cách phát hiện:** Bước 6 — đối chiếu nghiệm giải tay và kiểm tra trực tiếp hệ **điều kiện tối ưu KKT**.
- **Cách sửa:** Đổi tiêu chí dừng sang $\|\nabla f\| < \text{tol}$, áp dụng Armijo chuẩn, reset vận tốc khi $g \cdot v \le 0$, luôn báo cờ `converged`; với Lagrange, xác nhận bằng KKT giải tích (phần dư $0.00$) thay vì tin mù Oracle số.

### Lỗi 3 (Công thức & Quy ước — Chương 6): Quên hệ số $1/\sqrt{2}$ trong `std_normal_cdf` & nhầm `ddof=0` vs `ddof=1`
- **Mô tả:** (a) AI viết `erf_approx(abs(z))` thay vì `erf_approx(abs(z) / sqrt(2))`, làm `normal_ppf` sai lệch hoàn toàn; (b) Khi đối chiếu `GaussianGenerativeClassifier` với `sklearn` QDA trên tập Iris, xác suất hậu nghiệm lệch `7.49e-03`.
- **Nguyên nhân:** (a) Sơ suất hằng số chuẩn hóa của phân phối chuẩn tắc; (b) `sklearn` QDA dùng hiệp phương sai MLE chia $N_k$ (`ddof=0`), trong khi lệnh gọi thử ban đầu truyền `unbiased_cov=True` (`ddof=1`).
- **Cách phát hiện:** Bước 6 — đối chiếu `scipy.stats.norm.ppf` và `sklearn` QDA trong `solvers/runner.py`.
- **Cách sửa:** Bổ sung `/ math.sqrt(2.0)` (sai số `normal_ppf` còn $< 10^{-15}$) và thống nhất `unbiased_cov=False` (sai số `|GGC vs QDA|` tụt từ `7.49e-03` xuống **`2.78e-15`**).

### Lỗi 4 (Kiểm thử & Toán học — Chương 1): Test AI tự viết sai kỳ vọng `tol` & ma trận $A(m)$ triệt tiêu tham số $m$
- **Mô tả:** (a) AI viết test chứng minh `first_nonzero` pivot sai trên `[[1e-20, 1], [1, 1]]`, nhưng chạy thật lại ra đúng `[1, 1]`; (b) Hai ma trận 4×4 đầu tiên AI đề xuất cho bài tham số $m$ đều có $\det A(m) \equiv -4$ không đổi theo $m$.
- **Nguyên nhân:** (a) AI suy diễn bằng lời mà chưa chạy code nên quên ngưỡng tương đối `tol = 1e-12 * max|a|` tự bỏ qua `1e-20`; (b) Ô đặt $m$ có phần bù đại số bằng $0$.
- **Cách phát hiện:** Bước 6 — chạy `pytest` thực tế và thử số với $m \in \{0, 1, 2\}$.
- **Cách sửa:** Truyền tường minh `tol=0.0` cho test minh họa pivot xấu, và chọn ma trận mới có $\det A(m) = 2m - 8$ (phân loại đủ 3 trường hợp nghiệm).

### Lỗi 5 (API, Tiền điều kiện & Ổn định số — Chương 2): Lỗi Matplotlib 3.10+, Cholesky thiếu kiểm đối xứng & CGS mất trực giao
- **Mô tả:** (a) Hàm `plot_unit_balls_r2` dùng `cs.collections[0].set_label` gây `AttributeError` trên Matplotlib `3.11.2`; (b) `cholesky_decomposition` không kiểm tra `_is_symmetric(A)` khi gọi rời; (c) Classical Gram–Schmidt mất hoàn toàn trực giao trên ma trận Hilbert $H_8$ ($\|Q^TQ - I\|_F = 1.44$).
- **Nguyên nhân:** AI sinh mã theo API cũ, đặt kiểm tra đối xứng ở lớp bao ngoài thay vì hàm lõi, và không cảnh báo ngưỡng điều kiện của CGS.
- **Cách sửa:** Thay bằng `Line2D` proxy kèm test xuất PNG qua backend `Agg`; thêm `_is_symmetric(A)` ngay đầu `cholesky_decomposition`; bổ sung `gram_schmidt_modified` (giảm sai số $H_8$ từ $1.44$ xuống $7.64 \times 10^{-7}$).

---

## 3. Những Prompt hiệu quả nhất & Các điều chỉnh đối với Flow Phần A

### 3.1. Đặc điểm của các Prompt hiệu quả nhất
1. **Khóa chặt quy ước toán học & cấm hàm tắt ngay từ đầu:** Các prompt có danh sách cấm tường minh (như AST test ở Ch.1 hay cấm `math.erf`/`scipy.stats` ở Ch.4) và khóa quy ước xếp cột ($P(B\to S) = (B^*)^{-1}S^*$ ở Ch.2, Jacobian $m \times n$ ở Ch.3) giảm hẳn lỗi nhầm chiều và ảo giác API.
2. **Yêu cầu "Nêu công thức & giả định TRƯỚC khi viết mã, chỉ báo PASS sau khi chạy":** Buộc AI tự kiểm tra logic trước khi đổ code và loại bỏ tình trạng báo cáo kết quả tưởng tượng.
3. **Prompt gỡ lỗi tối thiểu (MRE + Traceback + Kỳ vọng Oracle):** Khi gửi đúng đầu vào nhỏ nhất gây lỗi (như $x = 10^9 + [1..5]$ hay `lr=0.2, momentum=0.9`), AI chẩn đoán trúng nguyên nhân gốc ngay trong 1 lượt thay vì sửa lan man.

### 3.2. Bốn điều chỉnh thực tế đối với Flow Phần A sau khi triển khai 6 chương
1. **Bổ sung kiểm chéo Oracle bằng điều kiện tối ưu giải tích (KKT / bất biến):** Từ sự cố `[Ch5-R5]` (Oracle `SLSQP` tự chưa hội tụ), nhóm bổ sung nguyên tắc ở Cổng QG3: *không coi 1 thư viện số là chân lý tuyệt đối; luôn kiểm kèm bất biến toán học ($AA^{-1}=I$, $LL^T=A$, KKT $=0$).*
2. **Đưa test hàm vẽ đồ thị (`Agg`) và test biên số học vào bắt buộc ở Bước 6:** Tránh lặp lại lỗi API `cs.collections[0]` (Ch.2) và lỗi `--quick` `IndexError` (Ch.1).
3. **Thống nhất namespace package & cấu hình `pytest.ini` ở gốc ngay từ Phần A:** Khi ghép Ch.1 và Ch.5 (cùng đặt tên `mlmath`), nhóm gặp xung đột `ImportError` và đã giải quyết bằng `pkgutil.extend_path` + `pytest.ini` chung, giúp 1 lệnh `pytest` chạy sạch toàn bộ **346 tests**.
4. **Thêm lớp tích hợp `solvers/` & kiểm tra chống rò rỉ dữ liệu (`integration/`):** Ràng buộc `fit` chuẩn hóa và PCA **chỉ trên tập train** trước khi `transform` tập test (như đã kiểm chứng trong Mini-pipeline C1 trên dữ liệu `breast_cancer`: PCA khớp `sklearn` `1.25e-10`, Newton giải bằng Gauss–Jordan Ch.1 hội tụ sau **7 vòng** so với **236 vòng** của GD, đạt test accuracy **96.46%** với CI 95% Wilson `[91.25%, 98.61%]`).

---

## 4. Ranh giới: Việc gì nên tự làm vs Việc gì nên giao cho AI trong học Toán cho ML?

| Nhóm công việc | Con người (Sinh viên) PHẢI tự làm & chịu trách nhiệm | Có thể giao cho AI hỗ trợ (có kiểm soát) |
|---|---|---|
| **Hiểu bản chất toán học** | Nắm định nghĩa, chứng minh cốt lõi (định lý phổ, tính tuyến tính, độ chệch $S^2$, KKT), tự giải tay các đề mẫu nhỏ. | Giải thích lại từng bước đại số theo nhiều góc nhìn, đặt câu hỏi tự kiểm tra (vai trò gia sư tự học Ch.4). |
| **Đặc tả & Quy ước** | Chốt `spec.md`, quy ước hàng/cột, bố trí đạo hàm $(m\times n)$, chọn dữ liệu & đáp án cho 2 bài tự đặt. | Kiểm tra sót trường hợp biên, chuyển đặc tả thành bộ khung docstring & type hints nhất quán. |
| **Lập trình & Trực quan hóa** | Đọc hiểu 100% từng dòng mã lõi, quyết định cấu trúc thuật toán và xử lý ổn định số học. | Sinh mã khung (boilerplate), viết mã vẽ đồ thị Matplotlib/Streamlit, tái cấu trúc lặp mã sau khi test đã xanh. |
| **Kiểm chứng & Phản tư** | Chốt Oracle độc lập, nghi ngờ cả code AI lẫn Oracle số khi có sai lệch, tự rút bài học & trả lời vấn đáp. | Chạy tự động ma trận tham số (`parametrize`), đề xuất thêm test phản ví dụ (red-team) sau khi con người rà soát. |

**Kết luận cốt lõi:** AI tăng tốc rất mạnh ở khâu cài đặt, trực quan hóa và tạo bộ kiểm thử đa chiều, nhưng **năng lực toán học của con người mới là bộ lọc quyết định** — mọi lỗi nguy hiểm nhất trong dự án (triệt tiêu số học, hội tụ giả, quên hệ số $1/\sqrt{2}$, nhầm `ddof`, Oracle chưa hội tụ) đều chỉ bị phát hiện khi người học hiểu toán đủ sâu để đặt đúng câu hỏi phản biện và thiết kế đúng Oracle kiểm chứng.
