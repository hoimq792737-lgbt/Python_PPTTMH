# Đặc tả bài toán Chương 4: Tổ hợp và Xác suất (`spec.md`)

Tài liệu này tuân thủ **Bước 1 (Đặc tả bài toán)** trong Khung quy trình tham chiếu (Mục 3.1). Mỗi bài toán xác định rõ: **Đầu vào (Input)**, **Đầu ra (Output)**, **Ký hiệu & Công thức toán học**, **Ràng buộc (Constraints)** và **Điều kiện biên (Edge cases)**.

Danh mục các đặc tả chi tiết theo từng module:
- [Specs chi tiết từng phần](./specs/) (tổng hợp đầy đủ bên dưới để tiện tra cứu).

---

## Bài 4.1. Tổ hợp an toàn số học, Nhị thức & Siêu bội (`combinatorics.py`)

### 1. Ký hiệu & Công thức toán học
- **Hoán vị**: $P_n = n!$, với $\ln(n!) = \ln \Gamma(n + 1) = \sum_{i=1}^{n} \ln i$.
- **Chỉnh hợp**: $A_n^k = \frac{n!}{(n-k)!} = \prod_{i=0}^{k-1} (n - i)$.
- **Tổ hợp** (truy hồi nhân tích tránh tràn số trung gian & phiên bản log-gamma):
  $$C_n^k = \binom{n}{k} = \prod_{i=1}^{\min(k, n-k)} \frac{n - m + i}{i}, \quad m = \min(k, n-k)$$
  $$\ln \binom{n}{k} = \ln \Gamma(n+1) - \ln \Gamma(k+1) - \ln \Gamma(n-k+1)$$
  trong đó $\ln \Gamma(z)$ được cài đặt từ đầu bằng **xấp xỉ Lanczos** ($g=7, n=9$) không phụ thuộc `scipy.special`.
- **Xác suất Nhị thức**: $P(X = k) = \exp\big(\ln \binom{n}{k} + k \ln p + (n-k)\ln(1-p)\big)$.
- **Xác suất Siêu bội**: $P(X = k) = \exp\big(\ln \binom{K}{k} + \ln \binom{N-K}{n-k} - \ln \binom{N}{n}\big)$.

### 2. Đầu vào & Đầu ra
- `log_gamma(z: float) -> float`: $z > 0 \mapsto \ln \Gamma(z)$.
- `permutation(n: int, use_log: bool = False) -> int | float`: trả về $n!$ (kiểu `int` chính xác hoặc $\ln(n!)$ nếu `use_log=True`).
- `arrangement(n: int, k: int, use_log: bool = False) -> int | float`: trả về $A_n^k$ hoặc $\ln A_n^k$.
- `combination(n: int, k: int, use_log: bool = False) -> int | float`: trả về $\binom{n}{k}$ (truy hồi tỉ số nguyên) hoặc $\ln \binom{n}{k}$ (dùng `log_gamma` an toàn với $n = 10^6$).
- `binomial_prob(k: int, n: int, p: float) -> float`: xác suất $P(X=k)$ với $X \sim \text{Binomial}(n, p)$.
- `hypergeometric_prob(k: int, N: int, K: int, n: int) -> float`: xác suất $P(X=k)$ với $X \sim \text{Hypergeom}(N, K, n)$.

### 3. Ràng buộc & Điều kiện biên
- $n, k, N, K$ phải là số nguyên (`isinstance(..., (int, np.integer))` và không phải `bool`). Nếu âm $\rightarrow$ ném `ValueError`.
- Nếu $k > n$ trong $A_n^k$ hoặc $C_n^k$: trả về `0` (hoặc `-inf` ở chế độ log).
- Với Nhị thức: $p \in [0, 1]$. Xử lý biên $p = 0$ ($P(X=0)=1$, còn lại $0$) và $p = 1$ ($P(X=n)=1$, còn lại $0$) mà không gây lỗi $\ln(0)$.
- Với Siêu bội: $0 \le K \le N$, $0 \le n \le N$. Nếu $k < \max(0, n - (N - K))$ hoặc $k > \min(n, K)$, trả về `0.0`.

---

## Bài 4.2. Công thức Xác suất đầy đủ, Bayes & Mô phỏng Monte Carlo (`bayes.py`)

### 1. Ký hiệu & Công thức toán học
- Hệ đầy đủ các biến cố xung khắc đôi một $\{A_1, \dots, A_m\}$ với $P(A_i) > 0, \sum_{i=1}^m P(A_i) = 1$.
- **Xác suất đầy đủ**: $P(B) = \sum_{i=1}^m P(A_i) P(B \mid A_i)$.
- **Công thức Bayes**: $P(A_k \mid B) = \frac{P(A_k) P(B \mid A_k)}{\sum_{i=1}^m P(A_i) P(B \mid A_i)}$.

### 2. Đầu vào & Đầu ra
- `total_probability(priors: ArrayLike, likelihoods: ArrayLike) -> float`
- `bayes_posterior(priors: ArrayLike, likelihoods: ArrayLike) -> np.ndarray`: trả về vector hậu nghiệm $[P(A_1 \mid B), \dots, P(A_m \mid B)]$.
- `simulate_bayes_monte_carlo(priors: ArrayLike, likelihoods: ArrayLike, n_samples: int, seed: int = 42) -> dict`: sinh `n_samples` mẫu $(A, B)$ độc lập, ước lượng $\hat{P}(B)$ và $\hat{P}(A_k \mid B)$, tính sai số tuyệt đối so với lý thuyết.

### 3. Ràng buộc & Điều kiện biên
- `priors` và `likelihoods` cùng kích thước $m \ge 1$, `priors[i] >= 0`, `sum(priors) == 1` (dung sai `1e-9`), `likelihoods[i] in [0, 1]`.
- Nếu $P(B) = 0$ (biến cố $B$ không thể xảy ra): `bayes_posterior` ném `ValueError("P(B) = 0, xác suất hậu nghiệm không xác định")`.
- Trong Monte Carlo, nếu số mẫu rơi vào $B$ bằng $0$, ném `RuntimeError` yêu cầu tăng `n_samples`.

---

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

---

## Bài 4.4. Bảng phân phối rời rạc & So sánh rủi ro (`discrete_rv.py`)

### 1. Công thức toán học
Cho biến ngẫu nhiên rời rạc $X$ nhận giá trị $x_1 < x_2 < \dots < x_m$ với xác suất $p_i$:
- $E[X] = \sum_{i=1}^m x_i p_i$
- $D[X] = \text{Var}(X) = \sum_{i=1}^m (x_i - E[X])^2 p_i$
- $\text{Mod}(X) = \{x_i : p_i = \max_j p_j\}$
- $\text{Med}(X)$: nếu tồn tại $k$ sao cho $\sum_{i=1}^k p_i = 0.5$ thì lấy trung bình $\frac{x_k + x_{k+1}}{2}$ (quy ước chuẩn đối xứng), ngược lại lấy $x_k$ nhỏ nhất thỏa $F(x_k) \ge 0.5$.
- **So sánh rủi ro**: Hai phương án $A, B$ có $E[A] = E[B]$; phương án có $\text{Var}$ (và độ lệch chuẩn $\sigma$, hệ số biến thiên $CV = \sigma / |E[X]|$) nhỏ hơn được đánh giá ít rủi ro hơn đối với nhà đầu tư ngại rủi ro (risk-averse theo bất đẳng thức Jensen với hàm hữu dụng lõm).

### 2. Điều kiện biên
- Mảng rỗng, độ dài lệch nhau, $p_i < 0$, hoặc $|\sum p_i - 1| > 10^{-8}$ $\rightarrow$ `ValueError`.
- Nếu các giá trị $x_i$ chưa sắp xếp hoặc trùng lặp: tự động gộp xác suất các giá trị trùng và sắp xếp tăng dần trước khi tính trung vị.

---

## Bài 4.5. Bất đẳng thức Markov, Chebyshev, Luật số lớn & Xấp xỉ chuẩn (`inequalities_limit.py`)

### 1. Công thức toán học
- **Markov** ($X \ge 0, a > 0$): $P(X \ge a) \le \min\left(1, \frac{E[X]}{a}\right)$ (cận không tầm thường $\frac{E[X]}{a}$).
- **Chebyshev** ($\varepsilon > 0$): $P(|X - \mu| \ge \varepsilon) \le \frac{\sigma^2}{\varepsilon^2}$.
- **Luật số lớn (LLN)**: Trung bình mẫu tích lũy $\bar{X}_k = \frac{1}{k}\sum_{i=1}^k X_i \to \mu$ khi $k \to \infty$.
- **Xấp xỉ chuẩn (CLT)**: Với $m$ mẫu lặp, mỗi mẫu cỡ $n$, phân phối của $\bar{X}_n$ xấp xỉ $\mathcal{N}(\mu, \sigma^2 / n)$, hoặc thống kê chuẩn hóa $Z_n = \frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1)$.

### 2. Điều kiện biên
- Markov kiểm tra nghiêm ngặt $a > 0$ và toàn bộ mẫu không âm ($X \ge 0$); nếu có giá trị âm $\rightarrow$ `ValueError`.
- Chebyshev kiểm tra $\varepsilon > 0$.

---

## Bài 4.6. Vector ngẫu nhiên 2 chiều rời rạc & Tối ưu phương sai danh mục (`bivariate_discrete.py`)

### 1. Công thức toán học
Cho bảng phân phối đồng thời $P_{ij} = P(X = x_i, Y = y_j)$ ($i=1\dots r, j=1\dots c$):
- Phân phối biên: $p_{X, i} = \sum_{j=1}^c P_{ij}$, $p_{Y, j} = \sum_{i=1}^r P_{ij}$.
- Hiệp phương sai: $\text{Cov}(X, Y) = \sum_{i, j} (x_i - E[X])(y_j - E[Y]) P_{ij}$.
- Hệ số tương quan: $\rho_{XY} = \frac{\text{Cov}(X, Y)}{\sqrt{\text{Var}(X)\text{Var}(Y)}}$.
- Kỳ vọng có điều kiện: $E[Y \mid X = x_i] = \sum_{j=1}^c y_j \frac{P_{ij}}{p_{X, i}}$ (với $p_{X, i} > 0$).
- Tối ưu hóa tỷ trọng $s$ cho $Z(s) = sX + (1-s)Y$:
  $$g(s) = \text{Var}(sX + (1-s)Y) = s^2 \text{Var}(X) + (1-s)^2 \text{Var}(Y) + 2s(1-s)\text{Cov}(X, Y)$$
  Đạo hàm $g'(s) = 0 \implies s^* = \frac{\text{Var}(Y) - \text{Cov}(X, Y)}{\text{Var}(X) + \text{Var}(Y) - 2\text{Cov}(X, Y)}$.

### 2. Điều kiện biên
- Nếu $\text{Var}(X) = 0$ hoặc $\text{Var}(Y) = 0$: $\rho_{XY}$ ném `ValueError` (hoặc trả về `np.nan` nếu suy biến, ở đây kiểm tra tường minh).
- Nếu $p_{X, i} = 0$: $E[Y \mid X = x_i]$ ném `ValueError`.
- Nếu mẫu số $\text{Var}(X - Y) = \text{Var}(X) + \text{Var}(Y) - 2\text{Cov}(X, Y) = 0$ (tức $X - Y$ hằng hầu chắc chắn): mọi $s$ đều cho cùng phương sai, trả về $s^* = 0.5$.

---

## Bài 4.7. Khai triển Cholesky (Chương 2) & Phân phối chuẩn nhiều chiều (`multivariate_normal.py`)

### 1. Công thức toán học
- **Khai triển Cholesky tự cài** cho ma trận đối xứng xác định dương $\Lambda \in \mathbb{R}^{d \times d}$: tìm ma trận tam giác dưới $L$ sao cho $\Lambda = L L^\top$:
  $$L_{ii} = \sqrt{\Lambda_{ii} - \sum_{k=0}^{i-1} L_{ik}^2}, \quad L_{ji} = \frac{1}{L_{ii}}\left(\Lambda_{ji} - \sum_{k=0}^{i-1} L_{jk} L_{ik}\right) \ (j > i)$$
- **Sinh mẫu chuẩn tắc bằng Box-Muller**: từ $U_1, U_2 \sim U(0, 1)$ độc lập, $Z_1 = \sqrt{-2\ln U_1}\cos(2\pi U_2), Z_2 = \sqrt{-2\ln U_1}\sin(2\pi U_2) \sim \mathcal{N}(0, 1)$.
- **Biến đổi affine**: $X = \mu + Z L^\top$ (với $Z \in \mathbb{R}^{n \times d}$), suy ra $X \sim \mathcal{N}_d(\mu, \Lambda)$.
- **Ước lượng lại từ mẫu**: $\hat{\mu} = \frac{1}{n}\sum_{i=1}^n X_i$, $\hat{\Lambda}_{\text{MLE}} = \frac{1}{n}(X - \hat{\mu})^\top(X - \hat{\mu})$ và $\hat{\Lambda}_{\text{unbiased}} = \frac{1}{n-1}(X - \hat{\mu})^\top(X - \hat{\mu})$.

### 2. Điều kiện biên
- Nếu $\Lambda$ không vuông hoặc không đối xứng ($|\Lambda - \Lambda^\top|_\infty > 10^{-8}$) $\rightarrow$ `ValueError`.
- Nếu phần tử dưới căn $\Lambda_{ii} - \sum L_{ik}^2 \le 0$ (không xác định dương / suy biến) $\rightarrow$ `ValueError("Ma trận không xác định dương")`.

---

## Bài 4.8. Hai bài toán tự đặt (`custom_problems.py`)

### Bài tự đặt 4A (Cơ bản): Chẩn đoán y khoa nhiều bước bằng Bayes & Mô phỏng Monte Carlo
- **Đề bài**: Một căn bệnh hiếm có tỷ lệ lưu hành trong cộng đồng $P(D) = 0.01$. Xét nghiệm có độ nhạy $P(+ \mid D) = 0.99$ và độ đặc hiệu $P(- \mid \bar{D}) = 0.95$ (suy ra dương tính giả $P(+ \mid \bar{D}) = 0.05$).
  1. Tính xác suất người đó thực sự mắc bệnh nếu xét nghiệm lần 1 dương tính $P(D \mid +_1)$.
  2. Nếu người đó làm tiếp xét nghiệm lần 2 độc lập có điều kiện và vẫn dương tính, tính $P(D \mid +_1, +_2)$ bằng cập nhật Bayes tuần tự.
  3. Kiểm chứng cả hai kết quả bằng mô phỏng Monte Carlo trên $N = 200,000$ cá thể.
- **Đáp án giải tích**: $P(D \mid +_1) = \frac{1}{6} \approx 0.166667$; $P(D \mid +_1, +_2) = \frac{0.009801}{0.012276} = \frac{396}{496} = \frac{99}{124} \approx 0.798387$.

### Bài tự đặt 4B (Ứng dụng ML): Bộ phân loại Categorical Naive Bayes có làm trơn Laplace
- **Đề bài**: Cài đặt từ đầu bộ phân loại `CategoricalNaiveBayes(alpha=1.0)` cho dữ liệu đặc trưng phân loại rời rạc $\mathbf{x} = (x_1, \dots, x_d)$:
  $$\hat{P}(Y = c) = \frac{N_c + \alpha}{N + \alpha C} \quad (\text{hoặc } \frac{N_c}{N}), \qquad \hat{P}(X_j = v \mid Y = c) = \frac{N_{c, j, v} + \alpha}{N_c + \alpha K_j}$$
  Dự đoán nhãn bằng $\arg\max_c \left[\ln \hat{P}(Y=c) + \sum_{j=1}^d \ln \hat{P}(X_j = x_j \mid Y=c)\right]$ và tính xác suất hậu nghiệm chuẩn hóa bằng thủ thuật `log-sum-exp`.
- **Dữ liệu cụ thể & Oracle đối chiếu**: Tập dữ liệu phân loại quyết định hoạt động ngoài trời 14 mẫu kinh điển (4 đặc trưng categorical mã hóa số nguyên `0..K_j-1`) kèm một mẫu kiểm thử chứa giá trị hiếm để kiểm chứng tác dụng chống xác suất `0` của làm trơn Laplace $\alpha = 1.0$; đối chiếu sai số `< 1e-12` với `sklearn.naive_bayes.CategoricalNB`.
