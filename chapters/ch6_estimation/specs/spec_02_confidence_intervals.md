## Bài 6.2. Khoảng tin cậy & Mô phỏng độ phủ $\ge 10,000$ mẫu (`confidence_intervals.py`)

### 1. Công thức toán học (Hai phía `two-sided` & Một phía `left` / `right`)
Với mức tin cậy $\gamma = 1 - \alpha \in (0, 1)$:
1. **Trung bình $\mu$ khi $\sigma^2$ đã biết**:
   - Hai phía: $\left[\bar{X} - z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}, \ \bar{X} + z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}\right]$
   - Một phía trái (cận dưới): $\left[\bar{X} - z_{1-\alpha}\frac{\sigma}{\sqrt{n}}, \ +\infty\right)$; Một phía phải (cận trên): $\left(-\infty, \ \bar{X} + z_{1-\alpha}\frac{\sigma}{\sqrt{n}}\right]$.
2. **Trung bình $\mu$ khi $\sigma^2$ chưa biết** (tổng thể chuẩn, dùng phân phối Student $t_{n-1}$ và $S'$):
   - Thay $\sigma$ bởi $S'$ và $z$ bởi phân vị $t_{n-1, 1-\alpha/2}$ (hoặc $t_{n-1, 1-\alpha}$).
3. **Tỷ lệ $p$** ($\hat{p} = m/n$, xấp xỉ chuẩn Wald & tuỳ chọn Wilson):
   - Hai phía Wald: $\hat{p} \pm z_{1-\alpha/2}\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$ (cắt về $[0, 1]$).
4. **Phương sai $\sigma^2$** (dùng $\frac{(n-1)S'^2}{\sigma^2} \sim \chi^2_{n-1}$):
   - Hai phía: $\left[\frac{(n-1)S'^2}{\chi^2_{n-1, 1-\alpha/2}}, \ \frac{(n-1)S'^2}{\chi^2_{n-1, \alpha/2}}\right]$
   - Một phía trái: $\left[\frac{(n-1)S'^2}{\chi^2_{n-1, 1-\alpha}}, \ +\infty\right)$; Một phía phải: $\left(0, \ \frac{(n-1)S'^2}{\chi^2_{n-1, \alpha}}\right]$.

### 2. Tự cài đặt hàm phân vị (`quantiles.py`)
Tự cài đặt từ đầu (không gọi `scipy.stats`):
- `normal_ppf(q)`: xấp xỉ hữu tỷ Acklam + tinh chỉnh Newton–Raphson đạt độ chính xác $10^{-15}$.
- `chi2_ppf(q, df)` & `student_t_ppf(q, df)`: tự cài hàm Gamma bất toàn chuẩn hóa $P(a, x)$ và hàm Beta bất toàn chuẩn hóa $I_x(a, b)$ bằng phân số liên tục Lentz, kết hợp chia đôi + Newton tìm phân vị chính xác tới $10^{-11}$.

### 3. Mô phỏng độ phủ (Coverage Simulation)
Lặp $M \ge 10,000$ mẫu độc lập (mặc định $M = 20,000$), kiểm tra tỷ lệ khoảng tin cậy chứa tham số thật phải nằm sát mức tin cậy danh nghĩa $\gamma$ (sai số lấy mẫu cỡ $\pm 3\sqrt{\gamma(1-\gamma)/M} \approx \pm 0.005$).
