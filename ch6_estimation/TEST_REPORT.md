# Báo cáo Kiểm chứng Chương 6 (`TEST_REPORT.md`)

Thực hiện **Bước 6 (Kiểm chứng)** theo Khung quy trình tham chiếu.

- **Lệnh thực thi**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest ch6_estimation/tests/test_ch6_estimation.py -v
  ```
- **Kết quả tổng hợp**: **8 / 8 nhóm kiểm thử toàn diện PASSED (100%)** trong `5.20s`.

| STT | Tên hàm kiểm thử | Nội dung & Oracle đối chiếu | Sai số thực tế | Kết quả |
|---|---|---|---|---|
| 1 | `test_gauss_jordan_and_sympy_inverse` | Nghịch đảo Gauss–Jordan có chọn trụ đối chiếu `sympy.Matrix.inv`, kiểm tra $AA^{-1}=I$ và bắt ma trận suy biến | $< 10^{-13}$ | PASS |
| 2 | `test_custom_quantiles_against_scipy` | Đối chiếu `normal_ppf`, `student_t_ppf`, `chi2_ppf` tự cài với `scipy.stats.{norm, t, chi2}.ppf` trên 9 mức phân vị $\times$ 5 bậc tự do | `norm < 1e-13`, `t/chi2 < 1e-10` | PASS |
| 3 | `test_sample_statistics_raw_table_interval_and_bias` | Dữ liệu thô, bảng tần số, bảng khoảng, ma trận hiệp phương sai vs `np.var(ddof=0/1)`, `np.cov`; mô phỏng $35,000$ mẫu kiểm chứng $E[S^2] = \frac{n-1}{n}\sigma^2$ | Khớp lý thuyết | PASS |
| 4 | `test_confidence_intervals_against_scipy_and_coverage` | Đối chiếu `scipy.stats.norm.interval`, `t.interval`, `chi2.ppf`; mô phỏng **$20,000$ mẫu** cho toàn bộ 11 cấu hình CI (2 phía & 1 phía) | Mọi độ phủ nằm trong `0.95 ± 0.006` | PASS |
| 5 | `test_ols_closed_form_normal_eq_gradient_and_numpy_oracles` | OLS đơn, đa thức bậc 3, hồi quy bội 4 biến bằng công thức đóng, phương trình chuẩn Chương 1 và `numerical_gradient` Chương 3–5 đối chiếu `np.polyfit` & `np.linalg.lstsq` | Phương trình chuẩn `< 1e-10`, Gradient `< 1e-5` | PASS |
| 6 | `test_mle_all_distributions_and_gradient_ascent` | MLE giải tích vs Gradient Ascent (Chương 5) & `scipy.stats.{norm, expon}.fit` cho Chuẩn 1D, Chuẩn 2D, Categorical, Nhị thức, Poisson, Mũ + quy luật RMSE $\sim 1/\sqrt{n}$ | Nghiệm đóng vs số khớp `< 1e-4 .. 1e-6` | PASS |
| 7 | `test_map_beta_bernoulli_properties_and_numeric_oracle` | MAP trùng MLE khi $\alpha=\beta=1$; đối chiếu `scipy.optimize.minimize_scalar`; hội tụ MAP $\to$ MLE khi $n: 5 \to 5000$ | `< 1e-6` | PASS |
| 8 | `test_custom_problems_ch6` | Bài 6A (pin EV & sai lệch khi dùng nhầm $z$ ở $n=6$) + Bài 6B (`GaussianGenerativeClassifier` vs `sklearn` QDA trên Iris, Hồi quy MAP vs `sklearn` Ridge) | Xác suất QDA & hệ số Ridge khớp `< 1e-11` | PASS |
