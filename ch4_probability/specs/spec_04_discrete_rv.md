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
