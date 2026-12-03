## Bài 6.3. Hồi quy Bình phương Bé nhất — OLS (`ols.py`)

### 1. Công thức toán học
- **Đơn biến $f(x) = a + bx$**:
  $$b = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2}, \qquad a = \bar{y} - b\bar{x}$$
- **Tổng quát nhiều biến & Đa thức bậc $p$**:
  - *Phương trình chuẩn*: $\hat{\beta} = (X^\top X)^{-1} X^\top y$ sử dụng `gauss_jordan_inverse` tự cài (Chương 1).
  - *Tối ưu Gradient*: cực tiểu hóa $J(\beta) = \frac{1}{2n}\|X\beta - y\|_2^2$ bằng gradient của Chương 3 và thuật toán tối ưu Chương 5.

### 2. Điều kiện biên
- Nếu $\sum (x_i - \bar{x})^2 = 0$ (mọi $x_i$ trùng nhau) hoặc $X^\top X$ suy biến (đa cộng tuyến hoàn hảo / $n < d$): ném `ValueError`.
