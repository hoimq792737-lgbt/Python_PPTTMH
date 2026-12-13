# Phân tích – Chương 3: Giải tích Ma trận

*(Số liệu đo trực tiếp trên Python 3.12.16, NumPy 2.5.5, SymPy, pytest 9.2.0.)*

---

## 1. Kết quả đối chiếu Bảng 10 công thức đạo hàm & Kiểm thử (`6/6 PASSED`)

Lệnh chạy: `pytest -v chapters/ch3_matrix_calculus/tests/` → **6 / 6 PASSED** (`0.71s`).

| # | Hàm số | Đạo hàm giải tích | Sai số tương đối vs sai phân trung tâm ($\delta = 10^{-5}$) |
|---|---|---|---|
| 1 | $a^T x$ | $a$ | $9.16 \times 10^{-12}$ |
| 2 | $Ax$ (Jacobian $m \times n$) | $A^T$ | $7.68 \times 10^{-12}$ |
| 3 | $x^T A x$ | $(A + A^T)x$ | $2.42 \times 10^{-12}$ |
| 4 | $\|Ax - b\|_2^2$ | $2A^T(Ax - b)$ | $8.34 \times 10^{-12}$ |
| 5 | $\operatorname{tr}(AX)$ | $A^T$ | $2.01 \times 10^{-11}$ |
| 6 | $\operatorname{tr}(X^T A X)$ | $(A + A^T)X$ | $3.07 \times 10^{-11}$ |
| 7 | $a^T X b$ | $ab^T$ | $1.10 \times 10^{-11}$ |
| 8 | $\|X\|_F^2$ | $2X$ | $7.90 \times 10^{-11}$ |
| 9 | $\det(X)$ | $\det(X) X^{-T}$ | $8.28 \times 10^{-11}$ |
| 10 | $\|AX - B\|_F^2$ | $2A^T(AX - B)$ | $3.38 \times 10^{-11}$ |

Tất cả 10 công thức đều đạt sai số tương đối $< 10^{-10}$ (tốt hơn 4 bậc so với ngưỡng $10^{-6}$ của đề bài). Hai bài tự đặt (`solve_custom_basic_matrix_fn` và `solve_custom_ml_ridge_and_logistic`) đều đạt sai số $< 10^{-7}$ và xác nhận Hessian của hồi quy Ridge xác định dương qua tiêu chuẩn định thức con góc trái của Chương 2.

---

## 2. Khảo sát bậc sai số $O(\delta)$ vs $O(\delta^2)$ và hiện tượng tăng sai số khi $\delta$ quá nhỏ

Kết quả đo trực tiếp từ `benchmark_delta_errors` trên $f(x_1, x_2) = \sin(x_1)e^{x_2} + x_1^3$ tại $(0.7, -0.4)$:

| Bước $\delta$ | Sai phân tiến $O(\delta)$ | Sai phân trung tâm $O(\delta^2)$ | Nhận xét |
|---|---|---|---|
| $10^{-1}$ | $8.93 \times 10^{-2}$ | $4.50 \times 10^{-3}$ | Sai số chặt cụt (truncation) chi phối |
| $10^{-2}$ | $9.30 \times 10^{-3}$ | $4.52 \times 10^{-5}$ | Giảm $\delta$ 10× ⇒ tiến giảm 10×, trung tâm giảm 100× |
| $10^{-3}$ | $9.34 \times 10^{-4}$ | $4.52 \times 10^{-7}$ | Đúng quy luật $O(\delta)$ vs $O(\delta^2)$ |
| $10^{-4}$ | $9.35 \times 10^{-5}$ | $4.52 \times 10^{-9}$ | Sai phân trung tâm vượt trội ~20,000 lần |
| $10^{-5}$ | $9.35 \times 10^{-6}$ | $3.80 \times 10^{-11}$ | Gần điểm tối ưu cho sai phân trung tâm |
| $10^{-6}$ | $9.35 \times 10^{-7}$ | **$1.65 \times 10^{-11}$** | **Cực tiểu sai số** ($\delta^* \approx \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$) |
| $10^{-8}$ | $2.01 \times 10^{-8}$ | $6.59 \times 10^{-9}$ | Sai số làm tròn bắt đầu tăng ngược trở lại |
| $10^{-10}$ | $4.66 \times 10^{-7}$ | $1.18 \times 10^{-7}$ | Mất chữ số có nghĩa ở tử số $f(x+\delta) - f(x-\delta)$ |
| $10^{-12}$ | $4.18 \times 10^{-5}$ | **$2.65 \times 10^{-5}$** | Tăng xấu đi hơn **1.6 triệu lần** so với $\delta = 10^{-6}$! |

---

## 3. Trả lời 3 Câu hỏi Phản biện Chương 3 (Đề bài Mục 4)

### Câu 1: Vì sao quy tắc tích cho hàm ma trận không giao hoán được các thừa số?
Phép nhân ma trận không có tính giao hoán ($AB \ne BA$, thậm chí đổi thứ tự có thể không tương thích kích thước). Khi lấy vi phân $d(A(x)B(x)) = dA(x)\cdot B(x) + A(x)\cdot dB(x)$, vị trí trái/phải của từng ma trận phải được giữ nguyên. Tương tự với hàm vector $f, g: \mathbb{R}^m \to \mathbb{R}^n$, công thức $\nabla_x (f^T g) = (\nabla_x f) g + (\nabla_x g) f$ có kích thước $(m \times n)(n \times 1) = (m \times 1)$; nếu đảo ngược thành $g \cdot \nabla_x f$ sẽ lỗi chiều ngay lập tức khi $m \ne n$.

### Câu 2: AI có nhầm giữa gradient dạng cột và dạng hàng (quy ước bố trí đạo hàm) không?
**Rất thường xuyên.** Trong tài liệu ML tồn tại song song hai quy ước đối nghịch:
- **Denominator layout (quy ước giáo trình 3.10):** $\nabla_x f(x) \in \mathbb{R}^{m \times n}$ cho $f: \mathbb{R}^m \to \mathbb{R}^n$, nên quy tắc chuỗi viết thuận chiều $\nabla_x g(f(x)) = \nabla_x f \cdot \nabla_f g$ và $\nabla_x (Ax) = A^T$.
- **Numerator layout (quy ước Jacobian cổ điển / SciPy):** $J_f(x) \in \mathbb{R}^{n \times m}$, quy tắc chuỗi ngược thứ tự $J_g(f(x)) J_f(x)$ và $J(Ax) = A$.

Nếu prompt không khóa rõ quy ước (3.10), AI rất hay trộn hai quy ước trong cùng một bài (đặc biệt ở quy tắc chuỗi và $\nabla_x(Ax)$). Trong mã Chương 3, ta khóa cứng quy ước $(m \times n)$ trong docstring và kiểm chứng bằng ví dụ không vuông $f: \mathbb{R}^3 \to \mathbb{R}^3$, $g: \mathbb{R}^3 \to \mathbb{R}^2$ (kết quả $3 \times 2$).

### Câu 3: Vì sao $\delta$ quá nhỏ làm sai số số học tăng trở lại?
Tổng sai số của sai phân trung tâm gồm 2 thành phần đối nghịch nhau:
$$E(\delta) \approx \underbrace{C_1 \delta^2}_{\text{sai số chặt cụt (Taylor)}} + \underbrace{\frac{C_2 \varepsilon_{\text{mach}}}{\delta}}_{\text{sai số làm tròn (float64)}}$$
Khi $\delta$ nhỏ hơn $\delta^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$ (với $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), hai giá trị $f(x + \delta e_i)$ và $f(x - \delta e_i)$ gần như trùng khít các chữ số đầu, gây **triệt tiêu chữ số có nghĩa (catastrophic cancellation)** ở tử số, sau đó lại chia cho $2\delta$ cực nhỏ làm khuếch đại nhiễu làm tròn theo tỷ lệ $1/\delta$ (như bảng đo ở Mục 2: sai số nhảy vọt từ $1.65 \times 10^{-11}$ ở $\delta = 10^{-6}$ lên $2.65 \times 10^{-5}$ ở $\delta = 10^{-12}$).
