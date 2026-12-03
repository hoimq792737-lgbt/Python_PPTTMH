# Xác lập Oracle kiểm chứng & Bài giải tay Chương 4 (`ORACLE_AND_HAND_SOLUTIONS.md`)

Thực hiện **Bước 2 (Xác lập "oracle" kiểm chứng trước khi sinh mã)** theo Khung quy trình tham chiếu. Mọi hàm tự cài đều được kiểm chứng qua 3 tầng: **(1) Bài tập giải tay tường minh**, **(2) Hàm chuẩn thư viện (`scipy.stats`, `sympy`, `sklearn`)**, và **(3) Tính chất toán học bất biến (property-based)**.

---

## 1. Bài tập giải tay (Ground-Truth Oracles)

### 1.1. Tổ hợp, Nhị thức & Siêu bội
- **Tổ hợp nhỏ**: $P_5 = 5! = 120$; $A_5^3 = 5 \times 4 \times 3 = 60$; $C_5^2 = \frac{5 \times 4}{1 \times 2} = 10$.
- **Tổ hợp lớn tránh tràn số**: $\binom{1000}{500}$ vượt giới hạn `float64` ($\approx 1.797 \times 10^{308}$ vì $\binom{1000}{500} \approx 2.70288 \times 10^{299}$, còn $\binom{2000}{1000} \approx 2.048 \times 10^{600}$ gây `OverflowError` nếu ép `float`). Ở không gian log: $\ln \binom{2000}{1000} \approx 1382.267994$.
- **Nhị thức** $X \sim B(n=10, p=0.3)$ tại $k=3$:
  $$P(X=3) = \binom{10}{3} (0.3)^3 (0.7)^7 = 120 \times 0.027 \times 0.0823543 = 0.266827932$$
- **Siêu bội**: Lô hàng $N=20$ sản phẩm có $K=5$ phế phẩm, lấy ngẫu nhiên $n=4$ sản phẩm. Xác suất có đúng $k=2$ phế phẩm:
  $$P(X=2) = \frac{\binom{5}{2}\binom{15}{2}}{\binom{20}{4}} = \frac{10 \times 105}{4845} = \frac{1050}{4845} = \frac{70}{323} \approx 0.216718266$$

### 1.2. Công thức Xác suất đầy đủ & Bayes (3 nhà máy)
Ba dây chuyền $A_1, A_2, A_3$ chiếm tỷ trọng sản lượng: $P(A_1)=0.5, P(A_2)=0.3, P(A_3)=0.2$. Tỷ lệ phế phẩm tương ứng: $P(B \mid A_1)=0.02, P(B \mid A_2)=0.03, P(B \mid A_3)=0.05$.
- Xác suất đầy đủ gặp phế phẩm:
  $$P(B) = 0.5(0.02) + 0.3(0.03) + 0.2(0.05) = 0.010 + 0.009 + 0.010 = 0.029$$
- Xác suất hậu nghiệm Bayes:
  $$P(A_1 \mid B) = \frac{10}{29} \approx 0.344828, \quad P(A_2 \mid B) = \frac{9}{29} \approx 0.310345, \quad P(A_3 \mid B) = \frac{10}{29} \approx 0.344828$$

### 1.3. Bảng phân phối rời rạc & So sánh rủi ro
Hai dự án đầu tư A và B (đơn vị lợi nhuận: triệu đồng):
- **Dự án A**: $x_A = [-10, 10, 30]$, $p_A = [0.2, 0.6, 0.2]$
  - $E[A] = -10(0.2) + 10(0.6) + 30(0.2) = 10.0$
  - $D[A] = (-20)^2(0.2) + 0^2(0.6) + 20^2(0.2) = 80 + 0 + 80 = 160.0$
  - $\text{Mod}(A) = [10]$, $\text{Med}(A) = 10.0$.
- **Dự án B**: $x_B = [-30, 10, 50]$, $p_B = [0.25, 0.50, 0.25]$
  - $E[B] = -30(0.25) + 10(0.50) + 50(0.25) = 10.0$
  - $D[B] = (-40)^2(0.25) + 0 + 40^2(0.25) = 400 + 400 = 800.0$
- **Kết luận chuẩn**: $E[A] = E[B] = 10$, nhưng $D[A] = 160 < D[B] = 800$, nên **Dự án A an toàn hơn** (ít rủi ro hơn).

### 1.4. Vector ngẫu nhiên 2 chiều rời rạc & Tối ưu $s$ cho $\text{Var}(sX + (1-s)Y)$
Cho $X \in \{0, 1\}, Y \in \{0, 1, 2\}$ với bảng phân phối đồng thời:
| $X \backslash Y$ | $0$ | $1$ | $2$ | $P_X$ |
|---|---|---|---|---|
| $0$ | $0.10$ | $0.20$ | $0.10$ | $0.40$ |
| $1$ | $0.20$ | $0.30$ | $0.10$ | $0.60$ |
| **$P_Y$** | $0.30$ | $0.50$ | $0.20$ | $1.00$ |

- $E[X] = 0(0.4) + 1(0.6) = 0.6$; $\text{Var}(X) = 0.6 - 0.36 = 0.24$.
- $E[Y] = 0(0.3) + 1(0.5) + 2(0.2) = 0.9$; $E[Y^2] = 0 + 1(0.5) + 4(0.2) = 1.3 \implies \text{Var}(Y) = 1.3 - 0.81 = 0.49$.
- $E[XY] = 1\cdot 1(0.30) + 1\cdot 2(0.10) = 0.50 \implies \text{Cov}(X, Y) = 0.50 - (0.6)(0.9) = -0.04$.
- $\rho_{XY} = \frac{-0.04}{\sqrt{0.24 \times 0.49}} = \frac{-0.04}{\sqrt{0.1176}} \approx -0.1166423687$.
- Kỳ vọng có điều kiện:
  - $E[Y \mid X=0] = \frac{0(0.10) + 1(0.20) + 2(0.10)}{0.40} = \frac{0.40}{0.40} = 1.0$.
  - $E[Y \mid X=1] = \frac{0(0.20) + 1(0.30) + 2(0.10)}{0.60} = \frac{0.50}{0.60} = \frac{5}{6} \approx 0.833333$.
  - Kiểm tra công thức kỳ vọng lặp: $E[E[Y \mid X]] = 0.4(1.0) + 0.6(5/6) = 0.4 + 0.5 = 0.9 = E[Y]$ (khớp tuyệt đối!).
- Tỷ trọng $s^*$ cực tiểu hóa $\text{Var}(sX + (1-s)Y)$:
  $$s^* = \frac{\text{Var}(Y) - \text{Cov}(X, Y)}{\text{Var}(X) + \text{Var}(Y) - 2\text{Cov}(X, Y)} = \frac{0.49 - (-0.04)}{0.24 + 0.49 - 2(-0.04)} = \frac{0.53}{0.81} \approx 0.6543209877$$
  Phương sai tối thiểu:
  $$\text{Var}_{\min} = (0.53/0.81)^2(0.24) + (0.28/0.81)^2(0.49) + 2(0.53)(0.28)/0.81^2 (-0.04) = \frac{0.1160}{0.81} \approx 0.1432098765$$

### 1.5. Khai triển Cholesky $2 \times 2$
Cho $\Lambda = \begin{pmatrix} 4 & 2 \\ 2 & 5 \end{pmatrix}$:
- $L_{00} = \sqrt{4} = 2.0$
- $L_{10} = 2 / 2 = 1.0$
- $L_{11} = \sqrt{5 - 1^2} = 2.0$
$\implies L = \begin{pmatrix} 2 & 0 \\ 1 & 2 \end{pmatrix}$, kiểm tra $L L^\top = \begin{pmatrix} 4 & 2 \\ 2 & 5 \end{pmatrix} = \Lambda$.

### 1.6. Hai bài tự đặt (Oracle giải tay)
- **Bài 4A (Xét nghiệm y khoa Bayes)**:
  - Lần 1 dương tính: $P(D \mid +_1) = \frac{0.01 \times 0.99}{0.01 \times 0.99 + 0.99 \times 0.05} = \frac{0.0099}{0.0594} = \frac{1}{6} \approx 0.166667$.
  - Lần 2 dương tính (lấy hậu nghiệm lần 1 làm tiên nghiệm lần 2):
    $$P(D \mid +_1, +_2) = \frac{(1/6)(0.99)}{(1/6)(0.99) + (5/6)(0.05)} = \frac{0.99}{0.99 + 0.25} = \frac{99}{124} \approx 0.798387$$
- **Bài 4B (Categorical Naive Bayes với Laplace $\alpha = 1$)**:
  - Đối chiếu trực tiếp log-likelihood, log-prior và `predict_proba` với `sklearn.naive_bayes.CategoricalNB(alpha=1.0)` (sai số tuyệt đối $< 10^{-12}$).

---

## 2. Danh sách Tính chất Toán học & Oracle Thư viện cho Pytest

| Nhóm hàm | Oracle thư viện | Tính chất toán học bất biến (Property Tests) |
|---|---|---|
| Tổ hợp & Siêu bội | `scipy.special.gammaln`, `scipy.stats.binom.pmf`, `scipy.stats.hypergeom.pmf`, `sympy.binomial` | $\binom{n}{k} = \binom{n}{n-k}$; $\sum_{k=0}^n P(X=k) = 1$; Siêu bội tổng xác suất $= 1$ |
| Bayes & Monte Carlo | Công thức đóng & `sympy.Rational` | $\sum_k P(A_k \mid B) = 1$; sai số Monte Carlo giảm tỉ lệ $1/\sqrt{N}$ khi $N: 10^3 \to 10^5$ |
| 5 Phân phối & Inverse Transform | `scipy.stats.{binom, poisson, norm, uniform, expon}` + kiểm định KS (`kstest`) | PMF/PDF $\ge 0$; CDF đơn điệu không giảm, $\lim_{x\to-\infty}F(x)=0, \lim_{x\to+\infty}F(x)=1$ |
| Bất đẳng thức & LLN/CLT | `scipy.stats.norm.pdf` | Thực nghiệm $\le$ cận Markov/Chebyshev với mọi ngưỡng hợp lệ; phương sai của $\bar{X}_n \approx \sigma^2/n$ |
| Vector 2D rời rạc | `sympy.diff` cực trị $g(s)$ | $|\rho_{XY}| \le 1$; $E[E[Y \mid X]] = E[Y]$; $\text{Var}(s^* X + (1-s^*)Y) \le \text{Var}(s X + (1-s)Y)$ mọi $s$ |
| Chuẩn nhiều chiều | `np.linalg.cholesky` (chỉ trong test) | $\|L L^\top - \Lambda\|_F < 10^{-12}$; $\|\hat{\mu} - \mu\|_\infty, \|\hat{\Lambda} - \Lambda\|_F \to 0$ theo $1/\sqrt{N}$ |
| Naive Bayes (ML) | `sklearn.naive_bayes.CategoricalNB` | Hàng xác suất `predict_proba` tổng bằng $1$, không bị `0` hay `NaN` khi gặp giá trị hiếm |
