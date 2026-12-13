# Nhật ký Gỡ lỗi & Lặp — Chương 6 (`DEBUG_LOG.md`)

Thực hiện **Bước 7 (Gỡ lỗi và lặp)**: nhật ký ghi lại trung thực 3 lỗi thực tế được bộ kiểm thử `pytest` phát hiện trong lần chạy đầu tiên và quá trình phân tích nguyên nhân gốc để sửa dứt điểm.

---

## Lỗi 1: Thiếu hệ số tỷ lệ $1/\sqrt{2}$ khi chuyển từ hàm lỗi `erf` sang hàm phân phối chuẩn tắc $\Phi(z)$
- **Thông báo lỗi từ `pytest`**:
  ```text
  AssertionError: normal_ppf(0.005) == -2.026428104442916 != stats.norm.ppf(0.005) == -2.575829303548901
  ```
  Kéo theo độ phủ của khoảng tin cậy chuẩn bị tụt từ `0.95` xuống `0.847`!
- **Đầu vào tối thiểu tái hiện lỗi**: `normal_ppf(0.005)` (kỳ vọng `-2.575829`, thực tế trả về `-2.026428`).
- **Nguyên nhân gốc**: Bước khởi tạo hữu tỷ Acklam trong `normal_ppf` đã cho giá trị đúng `-2.575829`, nhưng bước tinh chỉnh Newton–Raphson gọi `std_normal_cdf(z)` bên dưới. Trong `std_normal_cdf(z)`, ta viết nhầm `az = abs(z)` rồi tính `0.5 * (1 + erf(az))` thay vì công thức đúng $\Phi(z) = \frac{1}{2}\left[1 + \text{erf}\left(\frac{z}{\sqrt{2}}\right)\right]$, làm Newton–Raphson kéo nghiệm lệch đi một hệ số $\approx 1/\sqrt{2}$!
- **Khắc phục**: Sửa `az = abs(z) / math.sqrt(2.0)` trong `src/quantiles.py`. Sau khi sửa, `normal_ppf` khớp `scipy.stats.norm.ppf` với sai số $< 10^{-15}$ và độ phủ mọi khoảng tin cậy chuẩn lập tức đạt `0.950`.

---

## Lỗi 2: Suy biến ma trận thử nghiệm trong tìm kiếm bước nhảy Armijo của `mle_multivariate_normal`
- **Thông báo lỗi từ `pytest`**:
  ```text
  ValueError: Ma trận suy biến hoặc gần suy biến tại cột 1 (|pivot| = 2.068e-25)
  ```
- **Đầu vào tái hiện**: `mle_multivariate_normal(X_mvn, verify_numeric=True)` với cỡ mẫu $n = 250$.
- **Nguyên nhân gốc**: Hàm tổng log-likelihood tỷ lệ thuận với $n = 250$, làm chuẩn gradient $\|\nabla \ell(\theta)\|$ lớn gấp $250$ lần trung bình mẫu. Ở bước thử đầu tiên của Armijo (`cand = theta + 0.25 * grad`), tham số log-đường-chéo của nhân tử Cholesky nhảy vọt xuống âm sâu khiến $L_{00} = e^{\theta} \approx 10^{-9}$ và $\Sigma_{00} = L_{00}^2 \approx 10^{-18}$, làm `gauss_jordan_inverse(Sigma)` ném ngoại lệ `ValueError` thay vì trả về $-\infty$ để vòng lặp Armijo giảm nửa bước nhảy.
- **Khắc phục**:
  1. Chuẩn hóa hàm mục tiêu về trung bình log-likelihood $\frac{1}{n}\ell(\theta)$ (điểm cực đại không đổi nhưng biên độ gradient độc lập với cỡ mẫu $n$).
  2. Tính dạng toàn phương qua nghịch đảo tam giác $L^{-1}$ (`whitened = diff @ L_inv.T`) thay vì lập tích $L L^\top$ (giảm căn bậc hai số điều kiện $\kappa(\Sigma) = \kappa(L)^2$), và bắt `ValueError` trả về `-math.inf` để Armijo tự động giảm `step *= 0.5`.

---

## Lỗi 3: Khác biệt quy ước bậc tự do (`ddof=0` vs `ddof=1`) khi đối chiếu với `sklearn` QDA
- **Thông báo lỗi từ `pytest`**:
  `GaussianGenerativeClassifier(unbiased_cov=True)` và `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis()` cho cùng nhãn phân loại nhưng xác suất hậu nghiệm lệch nhau `7.49e-03`.
- **Nguyên nhân gốc**: Kiểm tra mã nguồn `QuadraticDiscriminantAnalysis._solve_svd` trong `scikit-learn 1.9.1` cho thấy thư viện tính phương sai suy rộng bằng `scaling = (S**2) / n_samples` (tức dùng **ước lượng hợp lý cực đại thuần túy chia cho $N_k$**, `ddof=0`), chứ không chia cho $N_k - 1$.
- **Khắc phục**: Khi đặt `GaussianGenerativeClassifier(unbiased_cov=False, reg_eps=0.0)` (đúng công thức MLE thuần túy của đề bài!), xác suất hậu nghiệm `predict_proba` trùng khít hoàn toàn với `sklearn` QDA tới sai số `3.77e-15`!
