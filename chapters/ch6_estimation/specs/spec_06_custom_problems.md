## Bài 6.6. Hai bài toán tự đặt Chương 6 (`custom_problems.py`)

### Bài tự đặt 6A (Cơ bản): Khoảng tin cậy & Khảo sát độ phủ cho kiểm định dung lượng pin xe điện
- Sinh dữ liệu mẫu thực nghiệm từ $\mathcal{N}(\mu = 480.0, \sigma^2 = 225.0)$, lập khoảng tin cậy $95\%$ cho $\mu$ và $\sigma^2$, lặp $20,000$ mẫu chứng minh độ phủ thực nghiệm đạt đúng $95\%$, đồng thời chứng minh nếu dùng nhầm phân vị chuẩn $z$ thay cho Student-$t$ ở cỡ mẫu nhỏ ($n = 6$), độ phủ thực tế sụt xuống chỉ còn $\approx 89.2\%$.

### Bài tự đặt 6B (Ứng dụng ML): Bộ phân loại sinh Gaussian (QDA/LDA qua MLE + Bayes) & Liên hệ Hồi quy MAP – Ridge
- **Phần 1 — Bộ phân loại sinh Gaussian (`GaussianGenerativeClassifier`)**: Ước lượng $\hat{\pi}_k, \hat{\mu}_k, \hat{\Lambda}_k$ bằng MLE cho từng lớp $k$, tính mật độ $\ln \mathcal{N}(\mathbf{x} \mid \hat{\mu}_k, \hat{\Lambda}_k)$ bằng nghịch đảo Gauss–Jordan & Cholesky tự cài, và phân loại bằng quy tắc Bayes (nối Chương 4 với Chương 6). Đối chiếu với `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis` trên bộ dữ liệu thực tế Iris (3 lớp, 4 đặc trưng).
- **Phần 2 — Hồi quy tuyến tính theo MLE và MAP (Liên hệ Ridge)**: Chứng minh và cài đặt với nhiễu chuẩn $y \mid X, \beta \sim \mathcal{N}(X\beta, \sigma^2 I)$ và tiên nghiệm chuẩn $\beta \sim \mathcal{N}(0, \tau^2 I)$, nghiệm $\hat{\beta}_{\text{MAP}} = (X^\top X + \frac{\sigma^2}{\tau^2} I)^{-1} X^\top y$ trùng khít với hồi quy Ridge tham số phạt $\lambda = \sigma^2 / \tau^2$.
