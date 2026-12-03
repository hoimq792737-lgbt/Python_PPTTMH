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
