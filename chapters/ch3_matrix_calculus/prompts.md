# Prompts – Chương 3: Giải tích Ma trận

- **Công cụ AI & phiên bản đã sử dụng:**
  - Giai đoạn sinh các script SymPy ban đầu (`src/ch3.py`, `src/bt.py`, `src/cthuc.py`, `src/ch3_formulas_sympy.py`, `src/sympy_extrema_demo.py`): Trợ lý AI tạo sinh (nhóm chưa lưu bản ghi hội thoại thô ban đầu).
  - Giai đoạn chuẩn hóa cấu trúc `src/` & `tests/`, bổ sung `matrix_calculus.py` và kiểm chứng tự động (2026-12-08 → 2026-12-13): **Google Antigravity Agent** (Python 3.12.16, NumPy 2.5.5, SymPy, pytest 9.2.0).

---

## 1. Prompt đặc tả tái lập (`[ĐẶC TẢ TÁI LẬP TỪ MÃ NGUỒN]`)

### Prompt 3.1 — Giải tích ký hiệu SymPy & Bảng đạo hàm (3.1–3.7)
> **Vai trò:** Trợ giảng lập trình Toán cho ML.  
> **Ngữ cảnh:** Xây dựng bộ công cụ SymPy cho Chương 3: khai triển Taylor/Maclaurin kèm phần dư Lagrange, tính Gradient/Hessian và phân loại cực trị qua trị riêng & $\Delta = AC - B^2$, quy tắc tích/chuỗi và bảng đạo hàm ma trận theo quy ước bố trí $(m \times n)$ (hàng = biến đầu vào, cột = thành phần đầu ra).

### Prompt 3.2 — Bộ kiểm tra đạo hàm số, Taylor 2D & 2 bài tự đặt (`src/matrix_calculus.py`)
> **Ngữ cảnh:** Bổ sung module số thuần NumPy theo `flow/RULES.md` gồm `numerical_gradient_forward`, `numerical_gradient_central`, `numerical_gradient_matrix`, `numerical_jacobian`, `numerical_hessian`, bảng 10 công thức đạo hàm có test tự động (`rel_err < 1e-6`), khai triển Taylor 2D bậc 1 & 2, và 2 bài tự đặt (hàm ma trận 3×3 $\operatorname{tr}(X^TAX)+\ln\det X$ và hàm mất mát Ridge/Logistic + kiểm tra Hessian xác định dương).

---

## 2. Nhật ký phát hiện & sửa lỗi thực tế (Chuẩn 8 trường – Phụ lục 9.1)

### [Ch3-R1] File trùng tên, tên có dấu cách & thiếu bộ kiểm thử tự động chuẩn
- **Mục tiêu:** Dọn dẹp thư mục Chương 3 và đưa vào hệ thống chạy 1 lệnh `pytest`.
- **Prompt:** *"Check lại toàn bộ từ đầu đến cuối xem còn thiếu file nào trong bức hình yêu cầu nộp các file và chuẩn hóa theo đúng yêu cầu đề bài."*
- **Kết quả AI (ban đầu):** Thư mục gốc chứa 2 file trùng lặp y hệt từng byte (`ch3 - Sao chép.py` trùng `ch3.py`; `import numpy as np.py` trùng `cthuc.py`), file đặt tên `test.py` nhưng thực chất là script demo không có hàm `test_*`, và thiếu `spec.md`, `prompts.md`, `analysis.md`, `src/`, `tests/`.
- **Kiểm chứng:** Dùng `cmp` xác nhận trùng 100% và kiểm tra thiếu cấu trúc Mục 6 → **SAI chuẩn nộp bài**.
- **Nguyên nhân:** Thành viên lưu nhiều bản nháp rời rạc chưa đưa qua Bước 8 (Tái cấu trúc & Tài liệu hóa) và Cổng QG4.
- **Prompt sửa lỗi:** *"Xóa 2 bản sao trùng byte, đưa 5 file gốc sạch vào `src/`, bổ sung `src/matrix_calculus.py` phủ đủ yêu cầu Chương 3 cùng bộ `tests/test_ch3_matrix_calculus.py`, `spec.md`, `prompts.md`, `analysis.md`."*
- **Kết quả cuối:** ĐÚNG — cấu trúc sạch, `pytest` thu thập và chạy tự động thành công.
- **Bài học:** Không để nhiều bản copy file rời có dấu cách; luôn tách `src/` và `tests/` ngay từ đầu.

### [Ch3-R2] Hướng thử đối xứng $h = (a, a)$ trên hàm điều hòa làm Taylor bậc 1 và bậc 2 cho sai số trùng nhau
- **Mục tiêu:** Viết unit test kiểm chứng xấp xỉ Taylor bậc 2 ($O(h^3)$) chính xác hơn hẳn bậc 1 ($O(h^2)$) cho hàm $f(x, y) = e^x \cos(y)$ quanh $x_0 = (0, 0)$.
- **Prompt:** *"Viết `test_taylor_2d_order1_and_order2_decay` kiểm chứng sai số bậc 1 giảm $O(h^2)$, bậc 2 giảm $O(h^3)$ và `err_order2 < err_order1`."*
- **Kết quả AI (lần 1):** Chọn hướng dịch $h = (0.02, 0.02)$ tại $x_0 = (0, 0)$ và `assert err_order2 < err_order1`.
- **Kiểm chứng:** Chạy `pytest` → **SAI (`1 failed`)**: `assert 2.6934e-06 < 2.6934e-06`!
- **Nguyên nhân:** Vì $f(x, y) = e^x \cos(y)$ là hàm điều hòa có $H(0, 0) = \operatorname{diag}(1, -1)$, nên dọc theo đường chéo $h = (a, a)$ số hạng bậc hai $\frac{1}{2} h^T H(0,0) h = \frac{1}{2}(a^2 - a^2) \equiv 0$, khiến đa thức Taylor bậc 1 và bậc 2 trùng khít nhau dọc phương đó!
- **Prompt sửa lỗi:** *"Đổi hướng dịch sang phương bất đối xứng $h = (0.2, 0.1)$ và $(0.02, 0.01)$ để $h^T H h \ne 0$, chạy lại kiểm chứng tỷ lệ giảm $O(h^2)$ vs $O(h^3)$."*
- **Kết quả cuối:** ĐÚNG — **6/6 tests PASS** trong `0.71s`.
- **Bài học:** Khi kiểm thử xấp xỉ Taylor bậc 2, tránh chọn hướng rơi vào nón đẳng hướng ($h^T H h = 0$) của ma trận Hessian bất định.
