# Đặc tả bài toán Chương 6: Các đặc trưng mẫu và Phương pháp ước lượng (`spec.md`)

Tài liệu này thực hiện **Bước 1 (Đặc tả bài toán)** theo Khung quy trình tham chiếu (Mục 3.1). Các đặc tả riêng từng bài được tách vào [specs/](./specs/).

---

## Bài 6.0. Các thuật toán nền tảng kế thừa Chương 1, 3, 5 (`foundations_ch1_3_5.py`)

### 1. Công thức & Mục đích
Để đảm bảo tính tự chủ không phụ thuộc hàm thư viện nhanh (`np.linalg.inv`, `scipy.optimize`):
- **Chương 1 — Nghịch đảo ma trận Gauss–Jordan (`gauss_jordan_inverse`)**: Biến đổi sơ cấp hàng có chọn phần tử trụ lớn nhất theo cột (partial pivoting) trên ma trận ghép $[A \mid I_d] \to [I_d \mid A^{-1}]$. Ném `ValueError` nếu ma trận suy biến ($|\text{pivot}| \le 10^{-12}$).
- **Chương 3 — Gradient sai phân trung tâm (`numerical_gradient`)**:
  $$\frac{\partial f(\theta)}{\partial \theta_j} \approx \frac{f(\theta + h e_j) - f(\theta - h e_j)}{2h}, \quad h = 10^{-6}$$
- **Chương 5 — Gradient Ascent / Descent có tìm kiếm bước nhảy Armijo (`gradient_ascent`, `gradient_descent`)**: Cực đại hóa hàm log-hợp lý $\ell(\theta)$ hoặc cực tiểu hóa hàm mất mát bình phương OLS $L(\beta)$.

---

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

---

## Bài 6.2. Khoảng tin cậy & Mô phỏng độ phủ $\ge 10,000$ mẫu (`confidence_intervals.py`)

### 1. Công thức toán học (Hai phía `two-sided` & Một phía `left` / `right`)
Với mức tin cậy $\gamma = 1 - \alpha \in (0, 1)$:
1. **Trung bình $\mu$ khi $\sigma^2$ đã biết**:
   - Hai phía: $\left[\bar{X} - z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}, \ \bar{X} + z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}\right]$
   - Một phía trái (cận dưới): $\left[\bar{X} - z_{1-\alpha}\frac{\sigma}{\sqrt{n}}, \ +\infty\right)$; Một phía phải (cận trên): $\left(-\infty, \ \bar{X} + z_{1-\alpha}\frac{\sigma}{\sqrt{n}}\right]$.
2. **Trung bình $\mu$ khi $\sigma^2$ chưa biết** (tổng thể chuẩn, dùng phân phối Student $t_{n-1}$ và $S'$):
   - Thay $\sigma$ bởi $S'$ và $z$ bởi phân vị $t_{n-1, 1-\alpha/2}$ (hoặc $t_{n-1, 1-\alpha}$).
3. **Tỷ lệ $p$** ($\hat{p} = m/n$, xấp xỉ chuẩn Wald & tuỳ chọn Wilson):
   - Hai phía Wald: $\hat{p} \pm z_{1-\alpha/2}\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$ (cắt về $[0, 1]$).
4. **Phương sai $\sigma^2$** (dùng $\frac{(n-1)S'^2}{\sigma^2} \sim \chi^2_{n-1}$):
   - Hai phía: $\left[\frac{(n-1)S'^2}{\chi^2_{n-1, 1-\alpha/2}}, \ \frac{(n-1)S'^2}{\chi^2_{n-1, \alpha/2}}\right]$
   - Một phía trái: $\left[\frac{(n-1)S'^2}{\chi^2_{n-1, 1-\alpha}}, \ +\infty\right)$; Một phía phải: $\left(0, \ \frac{(n-1)S'^2}{\chi^2_{n-1, \alpha}}\right]$.

### 2. Tự cài đặt hàm phân vị (`quantiles.py`)
Tự cài đặt từ đầu (không gọi `scipy.stats`):
- `normal_ppf(q)`: xấp xỉ hữu tỷ Acklam + tinh chỉnh Newton–Raphson đạt độ chính xác $10^{-15}$.
- `chi2_ppf(q, df)` & `student_t_ppf(q, df)`: tự cài hàm Gamma bất toàn chuẩn hóa $P(a, x)$ và hàm Beta bất toàn chuẩn hóa $I_x(a, b)$ bằng phân số liên tục Lentz, kết hợp chia đôi + Newton tìm phân vị chính xác tới $10^{-11}$.

### 3. Mô phỏng độ phủ (Coverage Simulation)
Lặp $M \ge 10,000$ mẫu độc lập (mặc định $M = 20,000$), kiểm tra tỷ lệ khoảng tin cậy chứa tham số thật phải nằm sát mức tin cậy danh nghĩa $\gamma$ (sai số lấy mẫu cỡ $\pm 3\sqrt{\gamma(1-\gamma)/M} \approx \pm 0.005$).

---

## Bài 6.3. Hồi quy Bình phương Bé nhất — OLS (`ols.py`)

### 1. Công thức toán học
- **Đơn biến $f(x) = a + bx$**:
  $$b = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^n (x_i - \bar{x})^2}, \qquad a = \bar{y} - b\bar{x}$$
- **Tổng quát nhiều biến & Đa thức bậc $p$**:
  - *Phương trình chuẩn*: $\hat{\beta} = (X^\top X)^{-1} X^\top y$ sử dụng `gauss_jordan_inverse` tự cài (Chương 1).
  - *Tối ưu Gradient*: cực tiểu hóa $J(\beta) = \frac{1}{2n}\|X\beta - y\|_2^2$ bằng gradient của Chương 3 và thuật toán tối ưu Chương 5.

### 2. Điều kiện biên
- Nếu $\sum (x_i - \bar{x})^2 = 0$ (mọi $x_i$ trùng nhau) hoặc $X^\top X$ suy biến (đa cộng tuyến hoàn hảo / $n < d$): ném `ValueError`.

---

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

---

## Bài 6.5. Ước lượng Hậu nghiệm Cực đại — MAP (`map_estimation.py`)

### 1. Công thức toán học
Mô hình **Beta–Bernoulli**: quan sát $m$ lần thành công trong $n$ phép thử Bernoulli với tiên nghiệm liên hợp $\theta \sim \text{Beta}(\alpha, \beta)$:
- Hậu nghiệm liên hợp: $\theta \mid D \sim \text{Beta}(m + \alpha, \ n - m + \beta)$.
- Ước lượng MAP (mốt của hậu nghiệm khi $m + \alpha \ge 1, n - m + \beta \ge 1, n + \alpha + \beta > 2$):
  $$\hat{\theta}_{\text{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2}$$
- So sánh trực tiếp với $\hat{\theta}_{\text{MLE}} = \frac{m}{n}$ khi $n$ nhỏ (tiên nghiệm điều tiết mạnh, tránh quá khớp $0$ hoặc $1$) và khi $n \to \infty$ ($\hat{\theta}_{\text{MAP}} - \hat{\theta}_{\text{MLE}} = O(1/n) \to 0$).

---

## Bài 6.6. Hai bài toán tự đặt Chương 6 (`custom_problems.py`)

### Bài tự đặt 6A (Cơ bản): Khoảng tin cậy & Khảo sát độ phủ cho kiểm định dung lượng pin xe điện
- Sinh dữ liệu mẫu thực nghiệm từ $\mathcal{N}(\mu = 480.0, \sigma^2 = 225.0)$, lập khoảng tin cậy $95\%$ cho $\mu$ và $\sigma^2$, lặp $20,000$ mẫu chứng minh độ phủ thực nghiệm đạt đúng $95\%$, đồng thời chứng minh nếu dùng nhầm phân vị chuẩn $z$ thay cho Student-$t$ ở cỡ mẫu nhỏ ($n = 6$), độ phủ thực tế sụt xuống chỉ còn $\approx 89.2\%$.

### Bài tự đặt 6B (Ứng dụng ML): Bộ phân loại sinh Gaussian (QDA/LDA qua MLE + Bayes) & Liên hệ Hồi quy MAP – Ridge
- **Phần 1 — Bộ phân loại sinh Gaussian (`GaussianGenerativeClassifier`)**: Ước lượng $\hat{\pi}_k, \hat{\mu}_k, \hat{\Lambda}_k$ bằng MLE cho từng lớp $k$, tính mật độ $\ln \mathcal{N}(\mathbf{x} \mid \hat{\mu}_k, \hat{\Lambda}_k)$ bằng nghịch đảo Gauss–Jordan & Cholesky tự cài, và phân loại bằng quy tắc Bayes (nối Chương 4 với Chương 6). Đối chiếu với `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis` trên bộ dữ liệu thực tế Iris (3 lớp, 4 đặc trưng).
- **Phần 2 — Hồi quy tuyến tính theo MLE và MAP (Liên hệ Ridge)**: Chứng minh và cài đặt với nhiễu chuẩn $y \mid X, \beta \sim \mathcal{N}(X\beta, \sigma^2 I)$ và tiên nghiệm chuẩn $\beta \sim \mathcal{N}(0, \tau^2 I)$, nghiệm $\hat{\beta}_{\text{MAP}} = (X^\top X + \frac{\sigma^2}{\tau^2} I)^{-1} X^\top y$ trùng khít với hồi quy Ridge tham số phạt $\lambda = \sigma^2 / \tau^2$.
