# Đọc – Hiểu – Giải thích Mã nguồn Chương 6 (`CODE_EXPLANATION.md`)

Thực hiện **Bước 5 (Đọc – hiểu – giải thích)** của Khung quy trình tham chiếu.

---

## 1. `src/foundations_ch1_3_5.py` & `src/quantiles.py` — Tự chủ hoàn toàn giải tích số
- **Nghịch đảo Gauss–Jordan (`gauss_jordan_inverse`, Chương 1)**:
  Ghép $[A \mid I_n]$ và khử từng cột `col = 0..n-1`. Bước chọn phần tử trụ lớn nhất `pivot_row = col + np.argmax(np.abs(aug[col:, col]))` (partial pivoting) đảm bảo thuật toán không chia cho `0` khi phần tử đường chéo bằng `0` (nhưng ma trận vẫn khả nghịch) và giảm tối đa sai số làm tròn. Nếu $|\text{pivot}| \le 10^{-12}$, ma trận suy biến.
- **Sai phân trung tâm (`numerical_gradient`, Chương 3) & Gradient Ascent Armijo (Chương 5)**:
  Xấp xỉ đạo hàm riêng bằng $\frac{f(\theta + h e_j) - f(\theta - h e_j)}{2h}$ khử được số hạng bậc hai của khai triển Taylor nên đạt sai số $O(h^2) \approx 10^{-11}$. Trong `gradient_ascent`, vòng lặp Armijo giảm một nửa bước nhảy `step *= 0.5` cho đến khi hàm mục tiêu tăng đủ lượng $10^{-4} \cdot \text{step} \cdot \|\nabla f\|^2$.
- **Phân vị thống kê tự cài (`normal_ppf`, `student_t_ppf`, `chi2_ppf`)**:
  - `normal_ppf(q)`: dùng xấp xỉ hữu tỷ 3 miền của Acklam rồi tinh chỉnh 3 bước Newton–Raphson $z \leftarrow z - \frac{\Phi(z) - q}{\phi(z)}$ (chú ý $\Phi(z) = \frac{1}{2}[1 + \text{erf}(z/\sqrt{2})]$).
  - `chi2_ppf` & `student_t_ppf`: tính CDF chính xác qua hàm Gamma bất toàn chuẩn hóa $P(\nu/2, x/2)$ và hàm Beta bất toàn $I_{\nu/(\nu+t^2)}(\nu/2, 1/2)$ (bằng liên phân số Lentz), rồi tìm nghiệm $F(x) = q$ bằng thuật toán lai Newton–chia đôi bảo toàn khoảng đóng khung `[lo, hi]`.

## 2. `src/sample_stats.py` — Đặc trưng mẫu & Độ chệch của $S^2$
- Từ dữ liệu thô, tổng bình phương độ lệch quanh trung bình mẫu `ss = sum((x - mean)**2)` chia cho `n` cho $S^2$ (`ddof=0`), chia cho `n - 1` cho $S'^2$ hiệu chỉnh (`ddof=1`).
- Với bảng phân tổ theo khoảng $[a_k, b_k)$, ta xấp xỉ tất cả $n_k$ quan sát trong khoảng bằng điểm giữa đại diện $c_k = \frac{a_k + b_k}{2}$ rồi đưa về bài toán bảng tần số có trọng số $n_k$.

## 3. `src/confidence_intervals.py` — Khoảng tin cậy 2 phía, 1 phía & Mô phỏng độ phủ
- **Ý nghĩa tần suất của khoảng tin cậy mức $\gamma = 0.95$**: Tham số thật $\theta$ cố định (không ngẫu nhiên), còn hai đầu mút $[L(X_1,\dots,X_n), U(X_1,\dots,X_n)]$ là các đại lượng ngẫu nhiên biến thiên theo mẫu. Khi sinh lặp $20,000$ mẫu độc lập, khoảng $95\%$ số khoảng thu được sẽ phủ trúng $\theta$.
- Với phương sai $\sigma^2$, thống kê trụ cột $\frac{(n-1)S'^2}{\sigma^2} \sim \chi^2_{n-1}$ nghịch biến theo $\sigma^2$, nên phân vị lớn $\chi^2_{1-\alpha/2}$ nằm ở mẫu số cận dưới, còn phân vị nhỏ $\chi^2_{\alpha/2}$ nằm ở mẫu số cận trên.

## 4. `src/ols.py` — Ba cách giải Bình phương Bé nhất
1. **Công thức đóng 1 biến**: tối thiểu hóa $\sum (y_i - a - bx_i)^2$ cho $b = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}$ và $a = \bar{y} - b\bar{x}$.
2. **Phương trình chuẩn nhiều biến / đa thức**: từ $\nabla_\beta \|X\beta - y\|_2^2 = 2X^\top(X\beta - y) = 0 \implies (X^\top X)\hat{\beta} = X^\top y$, giải bằng `gauss_jordan_inverse(X.T @ X)`.
3. **Tối ưu Gradient**: chuẩn hóa trung bình/độ lệch chuẩn từng cột của $X$ để cải thiện số điều kiện (tránh zig-zag khi bậc đa thức cao $x^3$), chạy `gradient_descent`, rồi quy đổi ngược hệ số về hệ trục gốc.

## 5. `src/mle.py` & `src/map_estimation.py` — Tham số hóa không ràng buộc & Tiên nghiệm liên hợp
- Khi kiểm chứng MLE bằng `gradient_ascent`, các tham số có miền bị chặn ($\sigma^2 > 0$, $\lambda > 0$, $p \in (0,1)$, $\sum \lambda_k = 1$, $\Lambda \succ 0$) được ánh xạ sang $\mathbb{R}^k$ không ràng buộc tương ứng qua phép biến đổi `exp(eta)`, `sigmoid(eta)`, `softmax(z)` và nhân tử Cholesky tam giác dưới có đường chéo dương.
- Trong mô hình Beta–Bernoulli, tích hợp lý $p(D \mid \theta) \propto \theta^m(1-\theta)^{n-m}$ với tiên nghiệm $p(\theta) \propto \theta^{\alpha-1}(1-\theta)^{\beta-1}$ cộng trực tiếp số mũ thành $\theta^{m+\alpha-1}(1-\theta)^{n-m+\beta-1}$. Lấy đạo hàm log-posterior bằng $0$ cho ngay mốt $\hat{\theta}_{\text{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2}$, đóng vai trò cộng thêm $(\alpha-1)$ lần "thành công ảo" và $(\beta-1)$ lần "thất bại ảo".

## 6. `src/custom_problems.py` — Nối Chương 4 & Chương 6 trong Học máy
- **`GaussianGenerativeClassifier`**: Từng lớp $k$ dùng `mle_multivariate_normal` (Chương 6) để học $\hat{\mu}_k, \hat{\Lambda}_k$; sau đó dùng khai triển Cholesky tính $\ln|\hat{\Lambda}_k|$ và nghịch đảo Gauss–Jordan tính khoảng cách bình phương Mahalanobis $(x-\hat{\mu}_k)^\top \hat{\Lambda}_k^{-1}(x-\hat{\mu}_k)$, kết hợp tiên nghiệm lớp $\ln \hat{\pi}_k$ theo công thức Bayes (Chương 4).
- **`linear_regression_mle_map_ridge`**: Đặt tiên nghiệm chuẩn $\beta \sim \mathcal{N}(0, \tau^2 I)$ biến bài toán cực đại hóa hậu nghiệm thành cực tiểu hóa $\|y - X\beta\|_2^2 + \frac{\sigma^2}{\tau^2}\|\beta\|_2^2$, chứng minh trực tiếp bản chất xác suất Bayes của **Hồi quy Ridge**!
