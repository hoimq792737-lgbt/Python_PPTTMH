# Xác lập Oracle kiểm chứng & Bài giải tay Chương 6 (`ORACLE_AND_HAND_SOLUTIONS.md`)

Thực hiện **Bước 2 (Xác lập "oracle" kiểm chứng trước khi sinh mã)** cho Chương 6.

---

## 1. Bài tập giải tay tường minh (Ground-Truth Oracles)

### 1.1. Đặc trưng mẫu từ dữ liệu thô & Bảng tần số
Cho mẫu $n = 5$ quan sát: $x = [2, 4, 4, 4, 6]$ (tương đương bảng tần số: giá trị $[2, 4, 6]$ với tần số $[1, 3, 1]$):
- Trung bình mẫu: $\bar{X} = \frac{2 + 3(4) + 6}{5} = \frac{20}{5} = 4.0$.
- Tổng bình phương độ lệch: $\sum (x_i - \bar{X})^2 = (2-4)^2 + 3(4-4)^2 + (6-4)^2 = 4 + 0 + 4 = 8.0$.
- Phương sai mẫu (chệch, `ddof=0`): $S^2 = \frac{8}{5} = 1.6$.
- Phương sai mẫu hiệu chỉnh (không chệch, `ddof=1`): $S'^2 = \frac{8}{4} = 2.0$.
- Với mẫu cỡ $n = 5$ rút từ tổng thể có $\sigma^2 = 10.0$:
  $$E[S^2] = \frac{5 - 1}{5} \times 10.0 = 8.0, \qquad E[S'^2] = 10.0$$

### 1.2. Nghịch đảo Gauss–Jordan (Chương 1) & Hồi quy OLS
Cho 4 điểm dữ liệu $(x, y)$: $(1, 3), (2, 5), (3, 6), (4, 10)$:
- $\bar{x} = 2.5$, $\bar{y} = 6.0$.
- $\sum (x_i - \bar{x})^2 = (-1.5)^2 + (-0.5)^2 + 0.5^2 + 1.5^2 = 2.25 + 0.25 + 0.25 + 2.25 = 5.0$.
- $\sum (x_i - \bar{x})(y_i - \bar{y}) = (-1.5)(-3) + (-0.5)(-1) + (0.5)(0) + (1.5)(4) = 4.5 + 0.5 + 0 + 6.0 = 11.0$.
- Hệ số góc: $b = \frac{11.0}{5.0} = 2.2$; Hệ số chặn: $a = 6.0 - 2.2(2.5) = 0.5 \implies \hat{f}(x) = 0.5 + 2.2x$.
- Đối chiếu bằng phương trình chuẩn:
  $$X^\top X = \begin{pmatrix} 4 & 10 \\ 10 & 30 \end{pmatrix}, \quad (X^\top X)^{-1} = \frac{1}{20}\begin{pmatrix} 30 & -10 \\ -10 & 4 \end{pmatrix} = \begin{pmatrix} 1.5 & -0.5 \\ -0.5 & 0.2 \end{pmatrix}$$
  $$X^\top y = \begin{pmatrix} 24 \\ 71 \end{pmatrix} \implies \hat{\beta} = (X^\top X)^{-1} X^\top y = \begin{pmatrix} 1.5(24) - 0.5(71) \\ -0.5(24) + 0.2(71) \end{pmatrix} = \begin{pmatrix} 0.5 \\ 2.2 \end{pmatrix}$$

### 1.3. Biến đổi công thức MLE giải tích
1. **Chuẩn 1 chiều $\mathcal{N}(\mu, \sigma^2)$**:
   $$\ell(\mu, \sigma^2) = -\frac{n}{2}\ln(2\pi) - \frac{n}{2}\ln(\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^n (x_i - \mu)^2$$
   - $\frac{\partial \ell}{\partial \mu} = \frac{1}{\sigma^2}\sum_{i=1}^n (x_i - \mu) = 0 \implies \hat{\mu} = \bar{X}$.
   - $\frac{\partial \ell}{\partial (\sigma^2)} = -\frac{n}{2\sigma^2} + \frac{1}{2(\sigma^2)^2}\sum_{i=1}^n (x_i - \hat{\mu})^2 = 0 \implies \hat{\sigma}^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{X})^2 = S^2$.
2. **Categorical $(\lambda_1, \dots, \lambda_K)$ với số đếm $(N_1, \dots, N_K), \sum_k N_k = n$**:
   Hàm Lagrange $\mathcal{L}(\lambda, \nu) = \sum_{k=1}^K N_k \ln \lambda_k - \nu\left(\sum_{k=1}^K \lambda_k - 1\right)$:
   $$\frac{\partial \mathcal{L}}{\partial \lambda_k} = \frac{N_k}{\lambda_k} - \nu = 0 \implies \lambda_k = \frac{N_k}{\nu}, \quad \sum_{k=1}^K \lambda_k = 1 \implies \nu = n \implies \hat{\lambda}_k = \frac{N_k}{n}$$
3. **Mũ $\text{Exp}(\lambda)$**:
   $$\ell(\lambda) = n \ln\lambda - \lambda \sum_{i=1}^n x_i \implies \frac{d\ell}{d\lambda} = \frac{n}{\lambda} - \sum_{i=1}^n x_i = 0 \implies \hat{\lambda} = \frac{1}{\bar{X}}$$

### 1.4. MAP cho mô hình Beta–Bernoulli
Với $n = 10$ lần thử có $m = 8$ thành công:
- **MLE**: $\hat{\theta}_{\text{MLE}} = \frac{8}{10} = 0.80$.
- **MAP với tiên nghiệm đều $\text{Beta}(1, 1)$**: $\hat{\theta}_{\text{MAP}} = \frac{8 + 1 - 1}{10 + 1 + 1 - 2} = \frac{8}{10} = 0.80 \equiv \hat{\theta}_{\text{MLE}}$.
- **MAP với tiên nghiệm thiên cân bằng $\text{Beta}(3, 3)$**: $\hat{\theta}_{\text{MAP}} = \frac{8 + 3 - 1}{10 + 3 + 3 - 2} = \frac{10}{14} = \frac{5}{7} \approx 0.714286$.

---

## 2. Danh sách Oracle Thư viện & Tính chất Toán học cho Pytest

| Nhóm hàm | Oracle thư viện | Tính chất toán học kiểm chứng |
|---|---|---|
| Đặc trưng mẫu & Ma trận hiệp phương sai | `np.mean`, `np.var(..., ddof=0/1)`, `np.cov(..., bias=True/False)` | $S^2 = \frac{n-1}{n}S'^2$; mô phỏng $E[S^2] \approx \frac{n-1}{n}\sigma^2$, $E[S'^2] \approx \sigma^2$ |
| Phân vị & Khoảng tin cậy | `scipy.stats.norm.interval`, `scipy.stats.t.interval`, `scipy.stats.chi2.ppf` | Độ phủ 20,000 mẫu của mọi CI (2 phía & 1 phía) khớp $\gamma \pm 0.008$ |
| OLS (đóng, phương trình chuẩn, gradient) | `np.polyfit`, `np.linalg.lstsq`, `sympy.Matrix.inv` | Nghiệm 3 phương pháp (công thức đóng, Gauss–Jordan, Gradient Descent) trùng nhau $< 10^{-7}$ |
| MLE (đóng vs Gradient Ascent) | `scipy.stats.norm.fit`, `scipy.stats.expon.fit`, `numerical_gradient` | Nghiệm tối ưu số Gradient Ascent khớp nghiệm đóng $< 10^{-6}$; sai số giảm theo $1/\sqrt{n}$ |
| MAP Beta–Bernoulli | `scipy.optimize.minimize_scalar` trên $-\ln p(\theta \mid D)$ | Trùng MLE khi $\alpha = \beta = 1$; $|\hat{\theta}_{\text{MAP}} - \hat{\theta}_{\text{MLE}}| \to 0$ khi $n \to \infty$ |
| Bài tự đặt ML (Gaussian Classifier & Ridge MAP) | `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis`, `sklearn.linear_model.Ridge` | Xác suất hậu nghiệm `predict_proba` trùng khít QDA `< 1e-10`; $\hat{\beta}_{\text{MAP}} \equiv \hat{\beta}_{\text{Ridge}}$ |
