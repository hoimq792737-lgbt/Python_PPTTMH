## Bài 6.5. Ước lượng Hậu nghiệm Cực đại — MAP (`map_estimation.py`)

### 1. Công thức toán học
Mô hình **Beta–Bernoulli**: quan sát $m$ lần thành công trong $n$ phép thử Bernoulli với tiên nghiệm liên hợp $\theta \sim \text{Beta}(\alpha, \beta)$:
- Hậu nghiệm liên hợp: $\theta \mid D \sim \text{Beta}(m + \alpha, \ n - m + \beta)$.
- Ước lượng MAP (mốt của hậu nghiệm khi $m + \alpha \ge 1, n - m + \beta \ge 1, n + \alpha + \beta > 2$):
  $$\hat{\theta}_{\text{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2}$$
- So sánh trực tiếp với $\hat{\theta}_{\text{MLE}} = \frac{m}{n}$ khi $n$ nhỏ (tiên nghiệm điều tiết mạnh, tránh quá khớp $0$ hoặc $1$) và khi $n \to \infty$ ($\hat{\theta}_{\text{MAP}} - \hat{\theta}_{\text{MLE}} = O(1/n) \to 0$).
