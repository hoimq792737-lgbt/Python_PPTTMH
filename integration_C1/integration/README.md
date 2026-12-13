# Phần C1 – Mini-pipeline tích hợp End-to-End ML

Thư mục `integration/` kết nối các thuật toán tự cài đặt từ Chương 1, 2, 3, 5 và 6 thành một quy trình học máy hoàn chỉnh. Pipeline được triển khai bằng Python/NumPy; các thư viện chuẩn chỉ được dùng ở bước Oracle trong demo để đối chiếu độc lập.

## 1. Kiến trúc tổng thể

```text
Dữ liệu đầu vào X (n × d), nhãn y
             │
             ▼
┌────────────────────────────────────────────┐
│ BƯỚC 1 – CH6: ĐẶC TRƯNG MẪU & CHUẨN HÓA    │
│ raw_sample_stats() theo từng cột            │
│ Xz = (X - mean) / std_mẫu                   │
└────────────────────────────────────────────┘
             │ Xz (n × d)
             ▼
┌────────────────────────────────────────────┐
│ BƯỚC 2 – CH1 + CH2: PCA TỰ CÀI             │
│ Covariance mẫu (CH6; kiểm tra bằng CH1)     │
│ Chéo hóa Jacobi: Σ = W Λ Wᵀ (CH2)          │
│ Z = X_centered × W[:, 0:2] (CH1)            │
└────────────────────────────────────────────┘
             │ Z (n × 2)
             ▼
┌────────────────────────────────────────────┐
│ BƯỚC 3 – CH3 + CH5 + CH6: HỌC MÔ HÌNH      │
│                                            │
│  Hồi quy:                                  │
│  Ch1 inverse_gj + Ch6 ols_normal_equation  │
│  Ch3 gradient + Ch5 gradient_descent       │
│                                            │
│  Phân loại:                                │
│  Ch5 logistic_regression_gd + L2           │
│  Ch6 Beta-Bernoulli MAP cho tỷ lệ lớp      │
└────────────────────────────────────────────┘
             │ dự đoán ŷ
             ▼
┌────────────────────────────────────────────┐
│ BƯỚC 4 – CH6: ĐÁNH GIÁ & SUY LUẬN          │
│ MLE phân phối chuẩn của residual           │
│ CI 95% cho MAE / mean residual             │
│ Wilson CI 95% cho accuracy                 │
└────────────────────────────────────────────┘
             │
             ▼
       Báo cáo + biểu đồ + Oracle
```

> Pipeline fit scaler và PCA chỉ trên tập train. Tập test được biến đổi bằng đúng tham số đã fit nhằm tránh rò rỉ dữ liệu (*data leakage*).

## 2. Sơ đồ kích thước ma trận

Ký hiệu: `n` là số quan sát train, `d` là số đặc trưng ban đầu, `k=2` là số thành phần PCA, `p=k+1=3` là số hệ số hồi quy/logistic gồm intercept.

| Bước | Thành phần | Kích thước | Diễn giải |
|---|---|---:|---|
| Đầu vào | `X_train` | `n × d` | Ma trận dữ liệu gốc |
| Bước 1 | `mean`, `std` | `1 × d` | Trung bình và độ lệch chuẩn mẫu theo cột |
| Bước 1 | `X_standardized` | `n × d` | Dữ liệu sau chuẩn hóa Z-score |
| Bước 2 | `X_centered` | `n × d` | Trừ vector trung bình của dữ liệu chuẩn hóa |
| Bước 2 | `Σ = XᵀX/(n−1)` | `d × d` | Ma trận hiệp phương sai mẫu |
| Bước 2 | `W` | `d × d` | Ma trận vector riêng trực chuẩn, sắp theo trị riêng giảm dần |
| Bước 2 | `W_k` | `d × 2` | Hai vector riêng đầu tiên |
| Bước 2 | `Z = X_centered W_k` | `n × 2` | Dữ liệu sau PCA |
| Bước 3 | `A = [1, Z]` | `n × 3` | Ma trận thiết kế có intercept |
| Bước 3 | `AᵀA` | `3 × 3` | Ma trận phương trình chuẩn OLS |
| Bước 3 | `β` | `3 × 1` | Vector hệ số mô hình |
| Bước 3 | `ŷ` | `n × 1` | Giá trị dự đoán hồi quy hoặc xác suất logistic |

Với tập test có `m` quan sát, các shape tương ứng là `X_test: m×d`, `Z_test: m×2`, `A_test: m×3` và `ŷ_test: m×1`.

## 3. Các module nguồn được tích hợp

`pipeline.py` kiểm tra và nạp các file có sẵn trong repo bằng đường dẫn tuyệt đối tương đối với vị trí `integration/pipeline.py`:

| Chương | File nguồn | Hàm thực tế được gọi |
|---|---|---|
| Ch1 | `ch1_linear_algebra/src/mlmath/ch1.py` | `transpose`, `multiply`, `inverse_gj` |
| Ch2 | `chap2-vector spaces/src/Cthucp.py` | `orthogonal_diagonalization_jacobi` |
| Ch3 | `ch3_matrix_calculus/cthuc.py` | `get_common_gradients`, `numerical_gradient_nd` |
| Ch5 | `ch5_optimization/src/mlmath/code1.py` | `gradient_descent` |
| Ch5 | `ch5_optimization/src/mlmath/code2.py` | `logistic_regression_gd` |
| Ch6 | `ch6_estimation/src/sample_stats.py` | `raw_sample_stats`, `multivariate_sample_stats` |
| Ch6 | `ch6_estimation/src/ols.py` | `ols_normal_equation` |
| Ch6 | `ch6_estimation/src/mle.py` | `mle_normal_1d` |
| Ch6 | `ch6_estimation/src/map_estimation.py` | `map_beta_bernoulli` |
| Ch6 | `ch6_estimation/src/confidence_intervals.py` | `ci_mean_unknown_var`, `ci_variance_chi2`, `ci_proportion` |

### Vì sao dùng `importlib`?

- Thư mục Chương 2 có tên `chap2-vector spaces`, chứa dấu gạch ngang và dấu cách nên không thể import như một tên package Python thông thường.
- Chương 1 và Chương 5 cùng có package tên `mlmath`. Nếu chỉ thêm cả hai `src/` vào `sys.path`, Python có thể nạp nhầm `mlmath` theo thứ tự đường dẫn.
- Chương 6 dùng relative import giữa các file trong `src/`. Pipeline nạp thư mục này dưới namespace riêng `_pptmh_ch6`, giữ nguyên khả năng import tương đối.

## 4. Các nhánh mô hình

### 4.1. Hồi quy tuyến tính

Pipeline lập `A = [1, Z]` và tính nghiệm đóng bằng các phép toán tự cài ở Chương 1:

\[
\hat\beta=(A^T A)^{-1}A^T y.
\]

Nghiệm được đối chiếu với `ols_normal_equation()` của Chương 6. Tiếp theo, Chương 3 cung cấp gradient giải tích của hàm bình phương sai số và `numerical_gradient_nd()` dùng để kiểm tra gradient; Chương 5 thực thi Gradient Descent có backtracking.

`predict(X, method="ols")` dùng nghiệm đóng; `predict(X, method="gd")` dùng nghiệm Gradient Descent.

### 4.2. Phân loại nhị phân

Chương 5 cung cấp `logistic_regression_gd()` với regularization L2, không phạt intercept. Hàm mục tiêu sử dụng negative log-likelihood trung bình cộng với `λ ||w||²/2`. Có thể diễn giải thành MAP khi đặt tiên nghiệm Gaussian độc lập lên các hệ số (ngoại trừ intercept).

Chương 6 cung cấp thêm `map_beta_bernoulli()` để ước lượng MAP của **tỷ lệ lớp dương** theo prior Beta(2,2). Đây là MAP cho tỷ lệ nền của lớp, không phải MAP của vector trọng số Logistic Regression.

## 5. Oracle và quy tắc đối chiếu

`demo_integration.py` đối chiếu pipeline với:

- `numpy.linalg.eigh`, `numpy.linalg.inv`/`solve` cho trị riêng và OLS.
- `sklearn.preprocessing.StandardScaler` và `sklearn.decomposition.PCA` cho chuẩn hóa/PCA.
- `sklearn.linear_model.LinearRegression` cho hồi quy.
- `sklearn.linear_model.LogisticRegression` cho phân loại.

**Lưu ý về độ lệch chuẩn:** `raw_sample_stats()` của nhóm trả về độ lệch chuẩn mẫu hiệu chỉnh (`ddof=1`), còn `StandardScaler` của scikit-learn dùng độ lệch chuẩn tổng thể (`ddof=0`). Với cùng tập train, các cột được nhân thêm cùng hệ số `sqrt(n/(n−1))`; do đó hướng thành phần chính thường trùng nhau (sai khác dấu có thể xảy ra), nhưng trị số tọa độ PCA có thể khác một hệ số tỷ lệ chung. Demo báo cosine căn chỉnh trị riêng-véc tơ và không đòi hỏi tọa độ PCA trùng tuyệt đối.

Với Logistic Regression, demo chọn `C = 1/(n_train × λ)` để quy đổi gần tương đương giữa loss trung bình + `λ/2 ||w||²` của mã nhóm và quy ước regularization của scikit-learn. Sai khác nhỏ vẫn có thể xuất hiện do thuật toán tối ưu, tiêu chuẩn dừng và phiên bản thư viện.

## 6. Cài đặt và chạy

Thực hiện từ thư mục gốc `Python_PPTTMH-main/`:

```bash
python -m pip install --upgrade pip
pip install numpy scipy sympy scikit-learn matplotlib
python integration/demo_integration.py
```

Sau khi chạy thành công, demo in bảng đối chiếu và lưu biểu đồ tại:

```text
integration/integration_results.png
```

Có thể kiểm tra riêng khả năng import và fit pipeline bằng:

```bash
python -c "from integration.pipeline import EndToEndMLPipeline; print('Import pipeline OK')"
```

## 7. Kết quả đầu ra

- Bảng thống kê kích thước ma trận qua các bước.
- Sai lệch covariance Ch1–Ch6.
- Sai lệch hệ số OLS Ch1–Ch6 và OLS–Gradient Descent.
- Sai số kiểm tra gradient giải tích–sai phân trung tâm.
- So sánh PCA, Linear Regression và Logistic Regression với Oracle.
- MLE của phân phối chuẩn phần dư hồi quy.
- Khoảng tin cậy 95% cho MAE, mean residual, residual variance và accuracy (Wilson).
- Biểu đồ hội tụ loss của Gradient Descent và Logistic Regression; biểu đồ chiếu PCA 2D.

## 8. Giới hạn diễn giải

Khoảng tin cậy cho trung bình sai số và phương sai phần dư được tính bằng các công thức Chương 6; cách diễn giải thống kê cổ điển phụ thuộc giả định mẫu độc lập và phân phối phù hợp. Khoảng Wilson cho accuracy là khoảng tin cậy nhị thức trên tập test, không phải bảo đảm hiệu năng tổng quát trên mọi phân phối dữ liệu.
