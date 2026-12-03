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
