# Phần C1 – Mini-Pipeline Học Máy Tích Hợp (Chương 1 → Chương 6)

Mini-pipeline đầu–cuối nối trực tiếp các thuật toán tự cài đặt từ cả **6 chương** trên bộ dữ liệu y sinh thực tế `breast_cancer` (`569` mẫu, `30` đặc trưng, chia phân tầng `456` train / `113` test, tuyệt đối chống rò rỉ dữ liệu).

![Kết quả Mini-pipeline tích hợp Ch.1 → Ch.6](pipeline_summary.png)

## 1. Luồng xử lý liên chương

| Giai đoạn | Chương liên kết | Thành phần tự cài được gọi | Kiểm chứng Oracle độc lập |
|---|---|---|---|
| **1. Tiền xử lý chống Data Leakage** | Ch.6 | `raw_sample_stats` (chỉ fit `mean`/`std` trên `X_train`, sau đó `transform` `X_test`) | Đảm bảo không rò rỉ thống kê tập test |
| **2. Giảm chiều 30D → 5D** | Ch.2 | `pca_from_scratch` (Jacobi), `check_sylvester`, `cholesky_decomposition` | Khớp `sklearn.PCA` sai số **`1.25e-10`**; Cholesky $\Sigma_Z$ sai số **`6.28e-16`** |
| **3. Kiểm chứng đạo hàm & tính lồi** | Ch.3 + Ch.2 | `numerical_gradient_nd`, `check_sylvester` trên Hessian $H(w)$ | Gradient checking sai số tương đối **`9.21e-11`**; $H(w) \succ 0$ |
| **4. Huấn luyện Logistic + L2** | Ch.5 + Ch.1 | `gradient_descent` (Armijo) vs Newton giải $Hd=-g$ bằng `solve_gj` (Gauss–Jordan Ch.1) | Khớp `scipy.optimize.minimize(BFGS)`: GD **`1.91e-6`** (`236` vòng), Newton **`3.10e-9`** (**`7` vòng** — nhanh gấp ~34×) |
| **5. Suy diễn thống kê & So sánh mô hình sinh** | Ch.4 + Ch.6 | `map_beta_bernoulli`, `ci_proportion` (Wilson/Wald), `GaussianGenerativeClassifier` | Test accuracy **`109/113 = 96.46%`** (MLE), **`95.65%`** (MAP Beta(2,2)), CI 95% Wilson **`[91.25%, 98.61%]`**; GGC đạt **`96.46%`** |

## 2. Bản mở rộng hỗ trợ cả Hồi quy & Phân loại (`end_to_end_pipeline.py` & `demo_integration.py`)

Bên cạnh `pipeline.py` chạy trên tập y sinh thực tế `breast_cancer`, thư mục `integration/` còn bao gồm lớp `EndToEndMLPipeline` (`end_to_end_pipeline.py` + `demo_integration.py` + `integration_results.png`) cho phép chạy cả hai nhánh **Hồi quy tuyến tính (OLS Ch.1/Ch.6 vs GD Ch.5)** và **Phân loại nhị phân (Logistic GD + L2 Ch.5)** đối chiếu trực tiếp với `sklearn` (sai số `0.000000`).

## 3. Cách chạy demo & kiểm thử

```bash
# Chạy pipeline Breast Cancer (Ch.1 -> Ch.6) và tái tạo pipeline_summary.png
python3 -m integration.pipeline

# Chạy demo EndToEndMLPipeline (Hồi quy + Phân loại) và tái tạo integration_results.png
python3 integration/demo_integration.py

# Chạy kiểm thử tự động
pytest -v integration/test_pipeline.py
```
