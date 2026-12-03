# Nhật ký Prompt AI — Chương 6: Các đặc trưng mẫu và Phương pháp ước lượng (`PROMPTS.md`)

## Khai báo công cụ AI & Môi trường (Quy định chung - Mục 2)
- **Công cụ AI hỗ trợ**: Google Antigravity Agent — Mô hình Gemini 4 Carbon (High)
- **Ngôn ngữ & Thư viện**: Python 3.14.7 (`numpy 2.5.3`, `scipy 1.18.1`, `matplotlib 3.11.1`, `pytest 9.2.0`, `sympy 1.14.0`, `scikit-learn 1.9.1`).
- **Nguyên tắc cài đặt**: Tự cài đặt toàn bộ thuật toán lõi (bao gồm cả nghịch đảo Gauss–Jordan của Chương 1, gradient số của Chương 3, Gradient Ascent/Descent của Chương 5 và các hàm phân vị thống kê `norm/t/chi2`); chỉ dùng `scipy.stats`, `np.polyfit`, `np.linalg.lstsq`, `scikit-learn` để **đối chiếu kết quả (oracle)** trong bộ test.

---

## Nhật ký thiết kế Prompt theo bước nhỏ (Bước 3 & Bước 4)

### Prompt 6.0 — Tái tạo các hàm nền tảng Chương 1, 3, 5 & Phân vị thống kê
> **Ngữ cảnh**: Đề bài Chương 6 yêu cầu dùng lại nghịch đảo của Chương 1, gradient của Chương 3 và gradient ascent của Chương 5, đồng thời tính khoảng tin cậy chuẩn, Student-$t$, $\chi^2$.  
> **Ràng buộc**:
> - Viết `src/foundations_ch1_3_5.py` gồm `gauss_jordan_inverse(A)` có chọn phần tử trụ cột (partial pivoting), `numerical_gradient(f, theta)` sai phân trung tâm bậc hai, và `gradient_ascent` / `gradient_descent` có tìm kiếm bước nhảy Armijo backtracking.
> - Viết `src/quantiles.py` tự cài `normal_ppf`, `chi2_ppf`, `student_t_ppf` bằng xấp xỉ hữu tỷ + liên phân số Lentz cho hàm Gamma/Beta bất toàn + tinh chỉnh Newton/chia đôi (không gọi `scipy.stats` trong `src/`).

### Prompt 6.1 — Đặc trưng mẫu từ dữ liệu thô, bảng tần số/bảng khoảng & Mô phỏng độ chệch $S^2$
> **Ngữ cảnh**: Viết module `src/sample_stats.py` tính $\bar{X}, S^2, S'^2$, tần suất mẫu từ dữ liệu thô, từ bảng tần số và từ bảng ghép khoảng dùng điểm giữa đại diện; tính vector trung bình $\bar{\mathbf{X}}$ và ma trận hiệp phương sai mẫu cho dữ liệu nhiều chiều; viết hàm mô phỏng $20,000$ mẫu chứng minh $E[S^2] = \frac{n-1}{n}\sigma^2$ và $E[S'^2] = \sigma^2$.

### Prompt 6.2 — Khoảng tin cậy (Hai phía & Một phía) và Mô phỏng độ phủ $\ge 10,000$ mẫu
> **Ngữ cảnh**: Viết module `src/confidence_intervals.py` hỗ trợ tham số `side in {"two-sided", "left", "right"}` cho: trung bình ($\sigma^2$ biết và chưa biết), tỷ lệ (Wald & Wilson), và phương sai ($\chi^2$). Viết hàm mô phỏng độ phủ vector hóa trên $20,000$ mẫu độc lập để kiểm chứng tỷ lệ chứa tham số thật so với $\gamma$.

### Prompt 6.3 — Hồi quy OLS (Công thức đóng, Phương trình chuẩn Chương 1 & Gradient Chương 3, 5)
> **Ngữ cảnh**: Viết module `src/ols.py` cài đặt hồi quy tuyến tính đơn $f(x) = a + bx$ bằng công thức đóng; hồi quy đa thức và hồi quy nhiều biến bằng phương trình chuẩn $\hat{\beta} = (X^\top X)^{-1}X^\top y$ (gọi `gauss_jordan_inverse`) và bằng tối ưu gradient (`gradient_descent` + gradient giải tích đối chiếu `numerical_gradient`).

### Prompt 6.4 — Ước lượng Hợp lý Cực đại (MLE) & Kiểm chứng bằng Gradient Ascent
> **Ngữ cảnh**: Viết module `src/mle.py` cài đặt nghiệm đóng MLE cho Chuẩn 1D, Chuẩn nhiều chiều, Categorical, Nhị thức, Poisson và Mũ; viết các hàm cực đại hóa log-hợp lý bằng số (`gradient_ascent` của Chương 5 trên tham số không ràng buộc) để kiểm tra nghiệm số hội tụ về đúng công thức đóng; khảo sát tốc độ giảm sai số $O(1/\sqrt{n})$.

### Prompt 6.5 — Ước lượng Hậu nghiệm Cực đại (MAP) & Tiên nghiệm liên hợp Beta–Bernoulli
> **Ngữ cảnh**: Viết module `src/map_estimation.py` cài đặt $\hat{\theta}_{\text{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2}$, mật độ tiên nghiệm/hậu nghiệm $\text{Beta}$, kiểm tra nghiệm bằng tối ưu hóa số log-posterior, và khảo sát sự hội tụ của MAP về MLE khi $n$ tăng từ mẫu nhỏ ($n=5$) lên mẫu lớn ($n=5000$).

### Prompt 6.6 — Hai bài toán tự đặt (Độ phủ Pin EV & Bộ phân loại sinh Gaussian + Hồi quy MAP-Ridge)
> **Ngữ cảnh**: Viết module `src/custom_problems.py`:
> 1. Bài 6A (Cơ bản): Khoảng tin cậy 95% trên mẫu dung lượng pin xe điện tự sinh & mô phỏng độ phủ 20,000 mẫu so sánh việc dùng đúng Student-$t$ so với dùng sai phân vị chuẩn $z$ khi mẫu nhỏ.
> 2. Bài 6B (Ứng dụng ML): Lớp `GaussianGenerativeClassifier` ước lượng $\hat{\pi}_k, \hat{\mu}_k, \hat{\Lambda}_k$ bằng MLE từng lớp rồi phân loại theo quy tắc Bayes (nối Chương 4 & 6), kèm hàm `linear_regression_mle_map_ridge` chứng minh sự tương đương giữa MAP tiên nghiệm chuẩn và Hồi quy Ridge.
