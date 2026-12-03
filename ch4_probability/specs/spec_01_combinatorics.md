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
