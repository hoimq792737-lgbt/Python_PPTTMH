# Chạy Thử Quy Trình Vibe Coding (Pilot Run — Phần A – A7)

Mục tiêu của Pilot A7 là chạy trọn vẹn **cả 9 bước của quy trình Vibe Coding** (kể cả vòng lặp gỡ lỗi ở Bước 7) trên một bài toán rất nhỏ — **tính trung bình/phương sai mẫu và nhân ma trận từ đầu** — trước khi triển khai 6 chương ở Phần B.

- Mã nguồn Pilot: [`pilot_demo.py`](pilot_demo.py)
- Kiểm thử Pilot: [`test_pilot.py`](test_pilot.py)

---

## Nhật ký thực thi trọn vẹn 9 bước

### Bước 1 – Đặc tả bài toán (`spec`)
- **Hàm 1:** `mean_variance_welford(x, ddof=1) -> (mean, var)` cho mảng 1D số thực $x \in \mathbb{R}^n$, không dùng `np.mean`/`np.var`.
  - Trường hợp biên: $n \le \text{ddof}$ (ném `ValueError`), chứa `NaN`/`Inf` (ném `ValueError`), $n = 1$ với `ddof = 0` (trả `var = 0.0`), và **dữ liệu có độ dịch lớn** $x = 10^9 + [1, 2, 3, 4, 5]$ (bất biến tịnh tiến: $\operatorname{Var}(x + c) = \operatorname{Var}(x)$).
- **Hàm 2:** `matmul_pilot(A, B) -> C` tính $c_{ij} = \sum_{k=1}^p a_{ik} b_{kj}$ không dùng `@`, `np.dot`, `np.matmul`; ném `ValueError` nếu không phải 2D hoặc sai chiều.

### Bước 2 – Xác lập Oracle trước khi sinh mã *(Cổng QG1)*
1. **Tính tay:** Với $x = [2, 4, 4, 4, 5, 5, 7, 9]$, $\bar{x} = 5.0$, $S^2\ (\text{ddof}=0) = 4.0$, $S'^2\ (\text{ddof}=1) = 32/7 \approx 4.57142857$.
2. **Bất biến toán học:** $\operatorname{Var}(10^9 + [1, 2, 3, 4, 5]) = \operatorname{Var}([1, 2, 3, 4, 5]) = 2.5$.
3. **Thư viện đối chiếu:** `np.mean`, `np.var(..., ddof=...)`, và phép nhân `A @ B`.

### Bước 3 – Thiết kế Prompt có ngữ cảnh (dùng Mẫu 1 trong `prompt_templates.md`)
> *"Cài đặt hàm tính trung bình và phương sai mẫu từ mảng NumPy 1D không dùng `np.mean`/`np.var`, kèm hàm nhân ma trận 2D không dùng `@`/`np.dot`/`np.matmul`. Tuân thủ `RULES.md`: đầy đủ type hint, docstring công thức, kiểm tra `n <= ddof` và `NaN/Inf`, viết 4 test case độc lập gồm cả dữ liệu tịnh tiến hằng số lớn $10^9$."*

### Bước 4 – Sinh mã lần đầu (bản ngây thơ)
- Ở phiên bản thử đầu tiên, công thức 1-pass phổ biến hay được sinh ra là:
  $$\operatorname{Var}(x) = \frac{\sum x_i^2 - n\bar{x}^2}{n - \text{ddof}}$$
  (lưu lại trong `mean_variance_naive_two_sum` để minh chứng trực tiếp).

### Bước 5 – Đọc – Hiểu – Giải thích *(Cổng QG2)*
- Khi đối chiếu với máy tính dấu chấm động `float64` (53 bit phần định trị $\approx 15$–$17$ chữ số thập phân):
  - Với $x_i = 10^9 + i$, giá trị $x_i^2 \approx 10^{18}$ đã vượt ngưỡng chính xác nguyên của `float64` ($2^{53} \approx 9 \times 10^{15}$), nên hiệu $\sum x_i^2 - n\bar{x}^2$ bị **triệt tiêu chữ số có nghĩa (catastrophic cancellation)**!

### Bước 6 – Kiểm chứng độc lập *(Cổng QG3 — lần 1 FAIL)*
- Chạy trên $x_{\text{shifted}} = 10^9 + [1, 2, 3, 4, 5]$ (đáp án đúng $= 2.5$):
  - `mean_variance_naive_two_sum` trả kết quả **sai hoàn toàn** (lệch $> 1.0$, thậm chí có thể ra $0.0$ hoặc số âm tùy máy) → **FAIL QG3**.

### Bước 7 – Gỡ lỗi & Lặp về Bước 3
- **Nguyên nhân gốc:** Công thức $\sum x_i^2 - n\bar{x}^2$ trừ hai số rất lớn gần bằng nhau ($\sim 5 \times 10^{18}$).
- **Prompt sửa lỗi (Mẫu 3):** Yêu cầu đổi sang **thuật toán Welford 1-pass** chỉ tích lũy hiệu nhỏ $\delta = x_k - \bar{x}_{k-1}$:
  $$\delta = x_k - \bar{x}_{k-1},\quad \bar{x}_k = \bar{x}_{k-1} + \frac{\delta}{k},\quad M_{2,k} = M_{2,k-1} + \delta(x_k - \bar{x}_k)$$
- **Kiểm chứng lại (Bước 6 lần 2):** `mean_variance_welford(x_shifted, ddof=1)` trả đúng **`2.5000000000`** (sai số $< 10^{-10}$), toàn bộ `pytest flow/test_pilot.py` → **4/4 PASSED**!

### Bước 8 – Tái cấu trúc & Tài liệu hóa *(Cổng QG4)*
- Tách sạch mã nguồn (`pilot_demo.py`) và test (`test_pilot.py`), thêm kiểm tra `np.isfinite`, đưa `flow/` vào `pytest.ini` để chạy chung bằng 1 lệnh `pytest`.

### Bước 9 – Phản tư sau Pilot
- **Bài học xác nhận flow hoạt động:** Chỉ một bài toán đơn giản như phương sai mẫu cũng đã chứng minh rõ giá trị của **Bước 2 (Oracle bất biến tịnh tiến)** và **Bước 5–6 (kiểm thử biên số học)** — nếu chỉ test trên mảng nhỏ `[2, 4, 4, 4, 5, 5, 7, 9]`, công thức ngây thơ vẫn "PASS giả" và lọt lỗi nghiêm trọng sang các chương sau (đặc biệt Ch.4 và Ch.6).
