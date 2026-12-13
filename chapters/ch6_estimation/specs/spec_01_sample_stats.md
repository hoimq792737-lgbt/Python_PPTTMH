## Bài 6.1. Các đặc trưng mẫu, Bảng tần số/Bảng khoảng & Tính chệch của $S^2$ (`sample_stats.py`)

### 1. Công thức toán học
- **Từ dữ liệu thô** $x_1, \dots, x_n$:
  $$\bar{X} = \frac{1}{n}\sum_{i=1}^n x_i, \quad S^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{X})^2, \quad S'^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{X})^2, \quad \hat{p} = \frac{m}{n}$$
- **Từ bảng tần số $(v_k, n_k)$ và bảng phân tổ theo khoảng $([a_k, b_k), n_k)$**:
  Với điểm giữa đại diện $c_k = \frac{a_k + b_k}{2}$ và $n = \sum_k n_k$:
  $$\bar{X}_{\text{grp}} = \frac{1}{n}\sum_k n_k c_k, \quad S^2_{\text{grp}} = \frac{1}{n}\sum_k n_k (c_k - \bar{X}_{\text{grp}})^2, \quad S'^2_{\text{grp}} = \frac{1}{n-1}\sum_k n_k (c_k - \bar{X}_{\text{grp}})^2$$
- **Mô phỏng độ chệch phương sai mẫu**:
  Chứng minh thực nghiệm $E[S^2] = \frac{n-1}{n}\sigma^2$ (chệch âm $-\frac{1}{n}\sigma^2$) và $E[S'^2] = \sigma^2$ (không chệch).
- **Vector mẫu $X \in \mathbb{R}^{n \times d}$**:
  $$\bar{\mathbf{X}} = \frac{1}{n}\sum_{i=1}^n X_i, \quad \mathbf{S}_{\text{biased}} = \frac{1}{n}(X - \mathbf{1}\bar{\mathbf{X}}^\top)^\top(X - \mathbf{1}\bar{\mathbf{X}}^\top), \quad \mathbf{S}_{\text{unbiased}} = \frac{1}{n-1}(X - \mathbf{1}\bar{\mathbf{X}}^\top)^\top(X - \mathbf{1}\bar{\mathbf{X}}^\top)$$

### 2. Ràng buộc & Điều kiện biên
- Tính $\bar{X}, S^2$ yêu cầu $n \ge 1$; tính $S'^2$ hiệu chỉnh yêu cầu $n \ge 2$ (nếu $n < 2 \to$ `ValueError`).
- Tần số $n_k \ge 0$ nguyên, tổng tần số $\sum n_k \ge 2$; các đầu mút khoảng tăng ngặt $a_k < b_k$.
