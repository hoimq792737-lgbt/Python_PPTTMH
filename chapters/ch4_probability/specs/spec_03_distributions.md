## Bài 4.3. Các phân phối xác suất & Bộ sinh mẫu biến đổi ngược (`distributions.py`)

### 1. Ký hiệu & Công thức toán học
Tự cài PMF/PDF và CDF (chấp nhận cả vô hướng lẫn mảng NumPy) cho 5 phân phối:
1. **Nhị thức** $B(n, p)$: PMF dùng log-combination; CDF $F(x) = \sum_{k=0}^{\lfloor x \rfloor} P(X=k)$.
2. **Poisson** $\text{Pois}(\lambda)$ ($\lambda > 0$): $P(X=k) = \exp(-\lambda + k\ln\lambda - \ln\Gamma(k+1))$; CDF cộng dồn từ $0$ đến $\lfloor x \rfloor$.
3. **Chuẩn** $\mathcal{N}(\mu, \sigma^2)$ ($\sigma > 0$):
   $$f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right), \quad F(x) = \frac{1}{2}\left[1 + \text{erf}\left(\frac{x-\mu}{\sigma\sqrt{2}}\right)\right]$$
   với $\text{erf}(z)$ tự cài đặt bằng xấp xỉ hữu tỷ Abramowitz & Stegun (7.1.26, sai số tối đa $\le 1.5 \times 10^{-7}$).
4. **Đều liên tục** $U(a, b)$ ($a < b$): $f(x) = \frac{1}{b-a}$ trên $[a, b]$; $F(x) = \text{clip}\left(\frac{x-a}{b-a}, 0, 1\right)$.
   - **Biến đổi ngược**: $F^{-1}(u) = a + (b - a)u$ với $u \sim U(0, 1)$.
5. **Mũ** $\text{Exp}(\lambda)$ ($\lambda > 0$, tham số tốc độ `rate`): $f(x) = \lambda e^{-\lambda x} \mathbb{I}(x \ge 0)$; $F(x) = (1 - e^{-\lambda x})\mathbb{I}(x \ge 0)$.
   - **Biến đổi ngược**: $F^{-1}(u) = -\frac{1}{\lambda}\ln(1 - u)$ với $u \sim U(0, 1)$.

### 2. Ràng buộc & Điều kiện biên
- Tham số sai miền ($\sigma \le 0$, $\lambda \le 0$, $a \ge b$, $p \notin [0, 1]$, $n < 0$) đều ném `ValueError`.
- Với $x < 0$ ở Nhị thức, Poisson, Mũ: PMF/PDF = `0.0`, CDF = `0.0`.
- Sinh mẫu biến đổi ngược chỉ dùng nguồn chuẩn $U \sim \text{Uniform}(0, 1)$ từ `np.random.Generator.random`, đảm bảo $1 - U \in (0, 1]$ không gây $\ln(0)$.
