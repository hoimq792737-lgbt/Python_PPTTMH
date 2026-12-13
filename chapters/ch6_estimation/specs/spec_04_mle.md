## Bài 6.4. Ước lượng Hợp lý Cực đại — MLE (`mle.py`)

### 1. Công thức đóng & Đối chiếu Gradient Ascent (Chương 5)
Cài đặt công thức đóng VÀ hàm cực đại hóa log-hợp lý bằng số (`gradient_ascent` + `numerical_gradient`) cho:
1. **Chuẩn 1 chiều**: $\hat{\mu} = \bar{X}$, $\hat{\sigma}^2 = S^2 = \frac{1}{n}\sum (X_i - \bar{X})^2$.
2. **Chuẩn nhiều chiều**: $\hat{\mu} = \bar{\mathbf{X}}$, $\hat{\Lambda} = \frac{1}{n}(X - \mathbf{1}\bar{\mathbf{X}}^\top)^\top(X - \mathbf{1}\bar{\mathbf{X}}^\top)$.
3. **Phân phối Categorical**: $\hat{\lambda}_k = \frac{N_k}{n}$ ($k = 1\dots K$, $\sum_k N_k = n$).
4. **Nhị thức $B(m, p)$, Poisson $\text{Pois}(\lambda)$ và Mũ $\text{Exp}(\lambda)$**:
   - Nhị thức ($m$ đã biết): $\hat{p} = \frac{\bar{X}}{m}$.
   - Poisson: $\hat{\lambda} = \bar{X}$.
   - Mũ: $\hat{\lambda} = \frac{1}{\bar{X}}$.
