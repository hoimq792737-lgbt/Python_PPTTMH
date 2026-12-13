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
