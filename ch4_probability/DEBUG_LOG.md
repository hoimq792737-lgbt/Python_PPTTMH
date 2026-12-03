# Nhật ký Gỡ lỗi & Xử lý Sai số Số học — Chương 4 (`DEBUG_LOG.md`)

Thực hiện **Bước 7 (Gỡ lỗi và lặp)**: ghi nhận các tình huống lỗi biên, mất ổn định số học phát hiện trong quá trình thiết kế – kiểm chứng và cách khắc phục tận gốc.

---

## Lỗi 1: Khử số có nghĩa (Catastrophic Cancellation) trong chuỗi Taylor của `erf(z)` khi $|z|$ lớn
- **Hiện tượng tái hiện**: Khi cài đặt `erf(z)` thuần bằng chuỗi Maclaurin $\sum (-1)^m \frac{z^{2m+1}}{m!(2m+1)}$ cho $z = 5.0$, các số hạng trung gian tăng lên cỡ $z^{50} / 25! \approx 10^9$ rồi triệt tiêu lẫn nhau về giá trị sát $1.0$, làm sai số vọt lên $> 10^{-4}$ hoặc vượt quá `[0, 1]` trong `normal_cdf`.
- **Nguyên nhân gốc**: Chuỗi lũy thừa đan dấu có số hạng cực đại $e^{z^2}$ lớn hơn kết quả cuối hàng chục bậc độ lớn khi $|z| > 3.5$, đánh mất các bit mantissa của `float64`.
- **Khắc phục**: Chia miền giải tích tại $|z| = 3.5$: miền $|z| \le 3.5$ dùng chuỗi Maclaurin (số hạng lớn nhất nhỏ, đạt sai số $10^{-15}$); miền $|z| > 3.5$ dùng **phân số liên tục Legendre** toàn các số hạng dương cho $\text{erfc}(|z|)$. Kết quả đối chiếu `scipy.special.erf` đạt sai số $< 10^{-14}$ trên toàn trục thực.

## Lỗi 2: Lỗi $\ln(0)$ tiềm ẩn ở biên $p = 0, p = 1$ của phân phối Nhị thức và bộ sinh mẫu Mũ
- **Hiện tượng tái hiện**: Công thức $k\ln p + (n-k)\ln(1-p)$ tại $p = 0, k = 0$ sinh biểu thức $0 \times (-\infty) = \text{NaN}$ trong dấu chấm động IEEE-754. Tương tự, trong biến đổi ngược phân phối Mũ, nếu viết $-\frac{1}{\lambda}\ln(U)$ với $U \in [0, 1)$ từ `rng.random()`, trường hợp hiếm $U = 0.0$ gây chia $\ln(0) = -\infty$.
- **Nguyên nhân gốc**: Không tách riêng biên suy biến của miền tham số và miền nửa mở $[0, 1)$ của bộ sinh số giả ngẫu nhiên.
- **Khắc phục**:
  - Xử lý tường minh $p = 0.0$ và $p = 1.0$ trước khi gọi `math.log` trong `binomial_prob`.
  - Dùng đúng $1.0 - U \in (0, 1]$ trong `sample_exponential_inverse` và `sample_standard_normal_box_muller`.

## Lỗi 3: Kiểu `bool` là lớp con của `int` trong Python
- **Hiện tượng tái hiện**: Trong Python, `isinstance(True, int)` trả về `True`, khiến lời gọi sai kiểu như `combination(True, 1)` lọt qua bước kiểm tra số nguyên và âm thầm trả về `1`.
- **Nguyên nhân gốc**: Trong hệ phân cấp kiểu của Python, `bool` kế thừa trực tiếp từ `int`.
- **Khắc phục**: Kiểm tra `if isinstance(value, bool) or not isinstance(value, (int, np.integer)): raise TypeError(...)` trong `_check_non_negative_int`.

## Lỗi 4: Suy biến mẫu số khi cực tiểu hóa $\text{Var}(sX + (1-s)Y)$ với hai biến giống hệt nhau
- **Hiện tượng tái hiện**: Nếu $X = Y$ hầu chắc chắn (hoặc $X - Y = c$), mẫu số $\text{Var}(X) + \text{Var}(Y) - 2\text{Cov}(X, Y) = \text{Var}(X - Y) = 0$, phép chia trực tiếp sinh `ZeroDivisionError` hoặc `NaN`.
- **Nguyên nhân gốc**: Hàm mục tiêu bậc hai suy biến thành hàm hằng $g(s) \equiv \text{Var}(Y)$ với mọi $s \in \mathbb{R}$.
- **Khắc phục**: Kiểm tra `denom <= 1e-14` và trả về tỷ trọng cân bằng mặc định `s_opt = 0.5` mà không chia cho `0`.
