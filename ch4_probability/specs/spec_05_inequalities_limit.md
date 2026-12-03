## Bài 4.5. Bất đẳng thức Markov, Chebyshev, Luật số lớn & Xấp xỉ chuẩn (`inequalities_limit.py`)

### 1. Công thức toán học
- **Markov** ($X \ge 0, a > 0$): $P(X \ge a) \le \min\left(1, \frac{E[X]}{a}\right)$ (cận không tầm thường $\frac{E[X]}{a}$).
- **Chebyshev** ($\varepsilon > 0$): $P(|X - \mu| \ge \varepsilon) \le \frac{\sigma^2}{\varepsilon^2}$.
- **Luật số lớn (LLN)**: Trung bình mẫu tích lũy $\bar{X}_k = \frac{1}{k}\sum_{i=1}^k X_i \to \mu$ khi $k \to \infty$.
- **Xấp xỉ chuẩn (CLT)**: Với $m$ mẫu lặp, mỗi mẫu cỡ $n$, phân phối của $\bar{X}_n$ xấp xỉ $\mathcal{N}(\mu, \sigma^2 / n)$, hoặc thống kê chuẩn hóa $Z_n = \frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1)$.

### 2. Điều kiện biên
- Markov kiểm tra nghiêm ngặt $a > 0$ và toàn bộ mẫu không âm ($X \ge 0$); nếu có giá trị âm $\rightarrow$ `ValueError`.
- Chebyshev kiểm tra $\varepsilon > 0$.
