# LẬP TRÌNH PHƯƠNG PHÁP TOÁN CHO MÁY HỌC BẰNG PYTHON VỚI VIBE CODING

> **Môn học:** Phương pháp toán cho Máy học  
> **Ngôn ngữ:** Python  
> **Thư viện chính:** NumPy, SciPy, SymPy, Pandas, Matplotlib, Scikit-learn  
> **Giao diện minh họa:** Streamlit  
> **Kiểm thử:** Pytest  
> **Phần tích hợp:** C1 – Mini-pipeline End-to-End ML  
> **Phương pháp phát triển:** Vibe Coding có kiểm soát và kiểm chứng Oracle

---

## 1. Giới thiệu và mục tiêu đồ án

### 1.1. Giới thiệu

Đồ án **“Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding”** tập trung chuyển hóa các kiến thức toán học nền tảng phục vụ Machine Learning thành các chương trình Python có khả năng tính toán, kiểm thử và minh họa.

Thay vì chỉ gọi các hàm có sẵn để nhận kết quả, nhóm triển khai các phương pháp toán học bằng mã nguồn Python, sử dụng NumPy và những thư viện phù hợp để hỗ trợ xử lý dữ liệu, tính toán và đối chiếu. Các nội dung được chia thành những chương độc lập, đi kèm mã nguồn, ví dụ, đặc tả và kiểm thử theo mức độ triển khai của từng chương.

Ở **Phần C1 – Mini-pipeline tích hợp**, các thuật toán từ Chương 1, 2, 3, 5 và 6 được kết nối thành một quy trình Machine Learning hoàn chỉnh: chuẩn hóa dữ liệu, giảm chiều PCA, huấn luyện mô hình hồi quy/phân loại và đánh giá thống kê. Kết quả tự cài đặt được đối chiếu với NumPy và Scikit-learn.

### 1.2. Mục tiêu

- **Vận dụng kiến thức toán học:** Chuyển công thức, định lý và phương pháp toán học thành thuật toán có thể thực thi.
- **Tự cài đặt thuật toán:** Làm rõ các bước tính toán bên trong, hạn chế phụ thuộc hoàn toàn vào hàm thư viện có sẵn.
- **Ứng dụng Vibe Coding có kiểm soát:** Sử dụng AI để hỗ trợ phân tích, viết mã, gỡ lỗi và cải tiến, đồng thời thành viên phải đọc hiểu và chịu trách nhiệm với sản phẩm.
- **Kiểm chứng Oracle:** Đối chiếu kết quả triển khai với lời giải tính tay, công thức độc lập hoặc kết quả từ thư viện toán học phù hợp.
- **Đảm bảo chất lượng:** Kiểm tra dữ liệu đầu vào, trường hợp biên, sai số số học và kết quả thông qua kiểm thử tự động.
- **Tích hợp End-to-End:** Kết nối kiến thức từ nhiều chương để tạo thành luồng xử lý dữ liệu và học máy có thể chạy thực nghiệm.
- **Minh họa trực quan:** Xây dựng các ví dụ và giao diện để người dùng quan sát hoạt động của thuật toán.

### 1.3. Quy trình Vibe Coding có kiểm soát

1. **Phân tích bài toán:** Xác định yêu cầu, công thức, điều kiện đầu vào và kết quả mong đợi.
2. **Đặc tả:** Mô tả thuật toán, kiểu dữ liệu, kích thước đầu vào/đầu ra và các trường hợp biên.
3. **Thiết lập Oracle:** Xây dựng kết quả tính tay hoặc phương pháp đối chiếu độc lập.
4. **Phát triển:** Triển khai thuật toán bằng Python/NumPy; AI có thể hỗ trợ trong quá trình viết và rà soát mã nguồn.
5. **Kiểm thử:** So sánh kết quả với Oracle, chạy kiểm thử tự động và xử lý sai lệch.
6. **Tích hợp và đánh giá:** Kết nối các module, kiểm tra luồng dữ liệu xuyên suốt và ghi nhận giới hạn của hệ thống.

Các tài liệu `flow/checklist.md` và `flow/risks.md` hỗ trợ kiểm soát quy trình và nhận diện rủi ro trong quá trình phát triển.

---

## 2. Phân công thành viên và công cụ AI

### 2.1. Bảng phân công

| STT | Thành viên | MSSV | Phần công việc phụ trách | Công cụ AI sử dụng | Tỷ lệ đóng góp |
|:---:|---|---|---|---|:---:|
| 1 | ................................ | ................ | `ch4_probability/` và `ch6_estimation/` | ................................ | ......% |
| 2 | ................................ | ................ | `README.md`, `ch1_linear_algebra/` và `integration/` | ................................ | ......% |
| 3 | ................................ | ................ | `prompt_templates.md`, `ch3_matrix_calculus/` và `reflection.pdf` | ................................ | ......% |
| 4 | ................................ | ................ | `flow.png`, `chap2-vector spaces/` và `PROMPT_LOG.md` | ................................ | ......% |
| 5 | ................................ | ................ | `flow/checklist.md`, `ch5_optimization/` và `flow/risks.md` | ................................ | ......% |
| | **Tổng cộng** | | | | **100%** |

**Lưu ý:** Bảng trên thể hiện gói công việc theo kế hoạch phân công của nhóm. Các thành viên tự điền họ tên, MSSV, công cụ AI thực tế đã sử dụng và tỷ lệ đóng góp. Tỷ lệ đóng góp cần được nhóm thống nhất và tổng cộng bằng 100%.

### 2.2. Nguyên tắc sử dụng AI

- Không mặc định nội dung do AI tạo ra là chính xác.
- Kiểm tra công thức và giả thiết toán học trước khi chấp nhận mã nguồn.
- Đọc hiểu và có khả năng giải thích thuật toán được triển khai.
- Đối chiếu bằng dữ liệu hoặc phương pháp độc lập, không dùng câu trả lời của AI làm bằng chứng duy nhất.
- Ghi nhận prompt, lỗi phát sinh và cách khắc phục trong tài liệu nhật ký tương ứng.

---

## 3. Cấu trúc thư mục dự án

Cây thư mục dưới đây phản ánh các thành phần chính trong bản dự án đã tích hợp `integration/`. Các thư mục tạm như `__pycache__/`, môi trường ảo và file `.pyc` không được liệt kê.

```text
Python_PPTTMH-main/
│
├── README.md
├── app.py
├── requirement.txt
│
├── flow/
│   ├── checklist.md
│   └── risks.md
│
├── ch1_linear_algebra/
│   ├── src/mlmath/
│   │   ├── __init__.py
│   │   └── ch1.py
│   ├── tests/
│   │   ├── test_applications.py
│   │   ├── test_determinant.py
│   │   ├── test_inverse.py
│   │   ├── test_matrix_operations.py
│   │   ├── test_matrix_types.py
│   │   └── test_rank.py
│   ├── examples/
│   │   ├── _common.py
│   │   ├── benchmark_determinant.py
│   │   ├── custom_basic_problem.py
│   │   ├── lecture_examples.py
│   │   └── linear_regression.py
│   ├── docs/
│   │   ├── outputs/
│   │   │   ├── custom_basic_problem.txt
│   │   │   ├── lecture_examples.txt
│   │   │   ├── linear_regression.txt
│   │   │   └── pytest_verbose.txt
│   │   ├── benchmark_determinant.csv
│   │   ├── benchmark_determinant.md
│   │   ├── benchmark_determinant.png
│   │   ├── results.md
│   │   └── viva_notes.md
│   ├── PROMPT_LOG.md
│   ├── README.md
│   ├── analysis.md
│   ├── prompts.md
│   ├── pyproject.toml
│   ├── requirements.txt
│   └── spec.md
│
├── chap2-vector spaces/
│   ├── src/
│   │   ├── Cthuc.py
│   │   ├── Cthucp.py
│   │   └── Cthucpp.py
│   └── test/
│       ├── Slove.py
│       └── Test.py
│
├── ch3_matrix_calculus/
│   ├── bt.py
│   ├── ch3.py
│   ├── ch3 - Sao ch#U00e9p.py
│   ├── cthuc.py
│   ├── import numpy as np.py
│   ├── import sympy as sp.py
│   └── test.py
│
├── ch4_probability/
│   ├── src/
│   │   ├── __init__.py
│   │   ├── bayes.py
│   │   ├── bivariate_discrete.py
│   │   ├── combinatorics.py
│   │   ├── custom_problems.py
│   │   ├── discrete_rv.py
│   │   ├── distributions.py
│   │   ├── inequalities_limit.py
│   │   └── multivariate_normal.py
│   ├── tests/
│   │   ├── conftest.py
│   │   └── test_ch4_probability.py
│   ├── specs/
│   │   ├── spec_01_combinatorics.md
│   │   ├── spec_02_bayes.md
│   │   ├── spec_03_distributions.md
│   │   ├── spec_04_discrete_rv.md
│   │   ├── spec_05_inequalities_limit.md
│   │   ├── spec_06_bivariate_discrete.md
│   │   ├── spec_07_multivariate_normal.md
│   │   └── spec_08_custom_problems.md
│   ├── figures/
│   │   ├── fig1_distributions_and_bayes_mc.png
│   │   ├── fig2_lln_and_clt.png
│   │   ├── fig3_bounds_and_portfolio.png
│   │   └── fig4_multivariate_normal_cholesky.png
│   ├── .gitignore
│   ├── CODE_EXPLANATION.md
│   ├── DEBUG_LOG.md
│   ├── ORACLE_AND_HAND_SOLUTIONS.md
│   ├── PROMPTS.md
│   ├── README.md
│   ├── REFLECTION.md
│   ├── SELF_STUDY_GUIDE.md
│   ├── TEST_REPORT.md
│   ├── __init__.py
│   ├── demo_ch4.py
│   ├── pytest.ini
│   ├── requirements.txt
│   └── spec.md
│
├── ch5_optimization/
│   ├── src/mlmath/
│   │   ├── __init__.py
│   │   ├── code1.py
│   │   ├── code2.py
│   │   └── code3.py
│   ├── tests/
│   │   ├── conftest.py
│   │   └── test_ch5.py
│   ├── examples/
│   │   ├── app_ch5.py
│   │   └── ve_quydao.py
│   ├── docs/
│   │   ├── checklist.md
│   │   └── risks.md
│   ├── PROMPT_LOG.md
│   ├── README.md
│   ├── analysis.md
│   ├── prompts.md
│   ├── pyproject.toml
│   ├── requirements.txt
│   └── spec.md
│
├── ch6_estimation/
│   ├── src/
│   │   ├── __init__.py
│   │   ├── confidence_intervals.py
│   │   ├── custom_problems.py
│   │   ├── foundations_ch1_3_5.py
│   │   ├── map_estimation.py
│   │   ├── mle.py
│   │   ├── ols.py
│   │   ├── quantiles.py
│   │   └── sample_stats.py
│   ├── tests/
│   │   ├── conftest.py
│   │   └── test_ch6_estimation.py
│   ├── specs/
│   │   ├── spec_00_foundations.md
│   │   ├── spec_01_sample_stats.md
│   │   ├── spec_02_confidence_intervals.md
│   │   ├── spec_03_ols.md
│   │   ├── spec_04_mle.md
│   │   ├── spec_05_map.md
│   │   └── spec_06_custom_problems.md
│   ├── figures/
│   │   ├── fig1_variance_bias_and_ci_coverage.png
│   │   ├── fig2_ols_and_ridge_map.png
│   │   ├── fig3_mle_rate_and_map_posterior.png
│   │   └── fig4_gaussian_generative_classifier.png
│   ├── .gitignore
│   ├── CODE_EXPLANATION.md
│   ├── DEBUG_LOG.md
│   ├── ORACLE_AND_HAND_SOLUTIONS.md
│   ├── PROMPTS.md
│   ├── README.md
│   ├── REFLECTION.md
│   ├── TEST_REPORT.md
│   ├── __init__.py
│   ├── demo_ch6.py
│   ├── pytest.ini
│   ├── requirements.txt
│   └── spec.md
│
└── integration/
    ├── README.md
    ├── pipeline.py
    ├── demo_integration.py
    └── integration_results.png
```

### 3.1. Vai trò các thành phần chính

| Thành phần | Chức năng |
|---|---|
| `app.py` | Ứng dụng Streamlit tổng hợp, minh họa nội dung Chương 1 và Chương 2. |
| `requirement.txt` | Khai báo thư viện dùng chung tại thư mục gốc. |
| `flow/` | Tài liệu checklist quy trình và nhận diện rủi ro Vibe Coding. |
| `ch1_linear_algebra/` | Cài đặt các phép toán ma trận, định thức, hạng, ma trận nghịch đảo và ứng dụng. |
| `chap2-vector spaces/` | Cài đặt các phép toán không gian vector, cơ sở, ánh xạ tuyến tính, trị riêng và chéo hóa. |
| `ch3_matrix_calculus/` | Các chương trình minh họa giải tích ma trận, gradient, Jacobian và Hessian. |
| `ch4_probability/` | Cài đặt tổ hợp, Bayes, phân phối xác suất và biến ngẫu nhiên. |
| `ch5_optimization/` | Cài đặt các thuật toán và bài toán tối ưu, bao gồm Gradient Descent và Logistic Regression. |
| `ch6_estimation/` | Cài đặt thống kê mẫu, khoảng tin cậy, OLS, MLE và MAP. |
| `integration/` | Mini-pipeline C1 kết nối thuật toán từ Chương 1, 2, 3, 5 và 6 thành luồng học máy End-to-End. |

---

## 4. Công nghệ và thư viện

| Công nghệ / thư viện | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình chính. |
| NumPy | Xử lý mảng, ma trận và tính toán số học. |
| SciPy | Hỗ trợ tính toán khoa học và đối chiếu kết quả. |
| SymPy | Biến đổi biểu thức và tính toán ký hiệu. |
| Pandas | Tổ chức và xử lý dữ liệu dạng bảng. |
| Matplotlib | Trực quan hóa dữ liệu và kết quả. |
| Scikit-learn | Tạo dữ liệu mẫu và làm Oracle đối chiếu một số thuật toán. |
| Streamlit | Xây dựng giao diện web tương tác. |
| Pytest | Tổ chức và chạy kiểm thử tự động. |

Các thư viện đối chiếu được sử dụng như công cụ kiểm chứng hoặc hỗ trợ. Chúng không thay thế yêu cầu tự triển khai và giải thích thuật toán chính của nhóm.

---

## 5. Cài đặt môi trường

### 5.1. Yêu cầu

- Python 3.10 trở lên.
- pip.
- Terminal hoặc PowerShell.
- Visual Studio Code hoặc PyCharm (khuyến nghị).

### 5.2. Mở thư mục dự án và tạo môi trường ảo

Thực hiện các lệnh tại thư mục gốc `Python_PPTTMH-main/`:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo:

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows CMD:**

```cmd
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 5.3. Cài thư viện chung

```bash
python -m pip install --upgrade pip
pip install -r requirement.txt
```

File `requirement.txt` ở thư mục gốc hiện khai báo các thư viện chung:

- `streamlit`
- `numpy`
- `pandas`

### 5.4. Cài thư viện cho từng chương và phần tích hợp

Các chương có `requirements.txt` riêng. Cài đặt khi làm việc hoặc kiểm thử chương tương ứng:

```bash
pip install -r ch1_linear_algebra/requirements.txt
pip install -r ch4_probability/requirements.txt
pip install -r ch5_optimization/requirements.txt
pip install -r ch6_estimation/requirements.txt
```

Đối với Chương 2, có thể cài các thư viện cần cho script và bộ test bằng lệnh:

```bash
pip install numpy scipy scikit-learn matplotlib pytest
```

Đối với Chương 3:

```bash
pip install numpy sympy
```

**Để chạy `integration/demo_integration.py`**, cài các thư viện của Chương 6 và bổ sung Pandas (demo dùng Pandas để in bảng kết quả):

```bash
pip install -r ch6_estimation/requirements.txt pandas
```

Lệnh trên cài NumPy, SciPy, SymPy, Matplotlib, Pytest, Scikit-learn và Pandas cần thiết cho mini-pipeline cùng Oracle demo.

---

## 6. Chạy ứng dụng và ví dụ minh họa

Các lệnh trong mục này được chạy từ thư mục gốc `Python_PPTTMH-main/`.

### 6.1. Ứng dụng tổng hợp

```bash
streamlit run app.py
```

Sau khi khởi động, mở địa chỉ Local URL mà Streamlit hiển thị trong Terminal.

### 6.2. Giao diện Chương 2

File giao diện hiện có là `Slove.py`:

```bash
streamlit run "chap2-vector spaces/test/Slove.py"
```

### 6.3. Ứng dụng minh họa Chương 5

```bash
streamlit run ch5_optimization/examples/app_ch5.py
```

### 6.4. Demo Chương 4 – Xác suất

```bash
python ch4_probability/demo_ch4.py
```

Script chạy các ví dụ minh họa và tạo các hình kết quả trong `ch4_probability/figures/`.

### 6.5. Demo Chương 6 – Đặc trưng mẫu và Ước lượng

```bash
python ch6_estimation/demo_ch6.py
```

Script chạy các ví dụ minh họa và tạo các hình kết quả trong `ch6_estimation/figures/`.

### 6.6. Chương 3 – Giải tích ma trận

File `test.py` hiện là script minh họa, có thể chạy bằng:

```bash
python ch3_matrix_calculus/test.py
```

Các file chương trình khác có thể chạy riêng khi cần:

```bash
python ch3_matrix_calculus/ch3.py
python ch3_matrix_calculus/cthuc.py
python ch3_matrix_calculus/bt.py
```

Lưu ý: tên file `test.py` ở Chương 3 không đồng nghĩa với việc đây là một bộ test Pytest; file hiện tại được tổ chức như script Python chạy trực tiếp.

### 6.7. Mini-pipeline tích hợp Phần C1 – End-to-End ML

Phần `integration/` kết nối các thuật toán tự cài đặt từ Chương 1, 2, 3, 5 và 6 thành một quy trình học máy. Chạy demo từ thư mục gốc:

```bash
python integration/demo_integration.py
```

Demo tự sinh dữ liệu phân loại nhị phân nhiều đặc trưng có nhiễu và một biến mục tiêu hồi quy, chia dữ liệu train/test, sau đó chạy hai pipeline độc lập trên cùng cách tiền xử lý.

**Luồng xử lý chính:**

```text
X_train (n × d), y_train
          │
          ▼
CH6 – Thống kê mẫu và chuẩn hóa Z-score
          │  X_standardized (n × d)
          ▼
CH1 + CH2 – Covariance và PCA tự cài
          │  Covariance (d × d), Components (d × 2)
          ▼
Z_train (n × 2)
          │
          ├─────────────── Hồi quy ─────────────────┐
          │  CH1: nghiệm đóng OLS                  │
          │  CH3: gradient giải tích / gradient số │
          │  CH5: Gradient Descent                 │
          │  CH6: OLS đối chiếu                    │
          │                                        ▼
          │                                  Dự đoán y
          │
          └──────────── Phân loại nhị phân ────────┐
             CH5: Logistic Regression + L2         │
             CH6: MAP Beta-Bernoulli cho tỷ lệ lớp │
                                                   ▼
                                      Đánh giá và khoảng tin cậy
                                      CH6: MLE, CI 95%, Wilson CI
```

**Sơ đồ kích thước ma trận tổng quát:** với `n` quan sát train, `d` đặc trưng và `k=2` thành phần PCA:

| Bước | Ma trận / vector | Kích thước | Ý nghĩa |
|---|---|---:|---|
| Đầu vào | `X_train` | `n × d` | Dữ liệu huấn luyện gốc |
| Chuẩn hóa | `mean`, `std` | `1 × d` | Trung bình và độ lệch chuẩn mẫu theo từng đặc trưng |
| Chuẩn hóa | `X_standardized` | `n × d` | Dữ liệu sau Z-score |
| PCA | `Covariance` | `d × d` | Ma trận hiệp phương sai mẫu |
| PCA | `W` | `d × d` | Ma trận vector riêng trực chuẩn |
| PCA | `W_k` | `d × 2` | Hai thành phần chính được chọn |
| PCA | `Z_train` | `n × 2` | Dữ liệu trong không gian PCA |
| Mô hình | `A = [1, Z_train]` | `n × 3` | Ma trận thiết kế có intercept |
| Hồi quy | `AᵀA` | `3 × 3` | Ma trận trong phương trình chuẩn OLS |
| Hồi quy / Logistic | `β` hoặc `w` | `3 × 1` | Vector hệ số mô hình (2 hệ số đặc trưng và intercept) |
| Dự đoán | `ŷ` | `(n,)` trong NumPy | Vector giá trị dự đoán hoặc xác suất dự đoán |

Với demo mặc định, dữ liệu có `720` quan sát và `8` đặc trưng; tập train có `540` quan sát, tập test có `180` quan sát, PCA giữ `2` thành phần chính.

**Các nội dung Oracle được in trong demo:**

- NumPy: `numpy.linalg.eigh`, `numpy.linalg.solve` và `numpy.linalg.inv` để đối chiếu trị riêng và nghiệm OLS.
- Scikit-learn: `StandardScaler`, `PCA`, `LinearRegression` và `LogisticRegression` để đối chiếu chuẩn hóa, giảm chiều và mô hình.
- Chéo hóa Jacobi Chương 2 được so sánh trị riêng và cosine vector riêng với `numpy.linalg.eigh`.
- OLS Chương 1 được so sánh với OLS Chương 6 và nghiệm `numpy.linalg.solve`.
- Gradient giải tích Chương 3 được kiểm tra với gradient sai phân số; nghiệm OLS được so sánh với Gradient Descent Chương 5.
- Logistic Regression L2 tự cài được đối chiếu accuracy với `sklearn.linear_model.LogisticRegression`.

**Đầu ra:** demo in các bảng so sánh, chỉ số hồi quy/phân loại, MLE của phần dư, khoảng tin cậy 95% và shape ma trận. Biểu đồ được lưu tại:

```text
integration/integration_results.png
```

Biểu đồ gồm đường hội tụ loss của Gradient Descent/Logistic Regression và không gian chiếu PCA 2D.

**Kết quả chạy demo mặc định** (720 mẫu, 8 đặc trưng, `random_state=42`):

| Chỉ số kiểm chứng | Kết quả quan sát |
|---|---:|
| Sai lệch lớn nhất covariance Ch1–Ch6 | `0.000000` |
| Sai lệch trị riêng Jacobi–NumPy | `0.000000` |
| Cosine nhỏ nhất giữa các thành phần PCA | `1.000000` |
| Sai lệch hệ số OLS Ch1–`numpy.linalg.solve` | `0.000000` |
| Sai lệch hệ số OLS Ch1–Ch6 | `0.000000` |
| Sai lệch hệ số OLS–Gradient Descent | `0.000000` |
| RMSE test của OLS / Gradient Descent / Scikit-learn LinearRegression | `2.202135` |
| Accuracy test của Logistic Regression tự cài | `81.11%` |
| Accuracy test của Scikit-learn LogisticRegression | `81.11%` |
| Khoảng tin cậy Wilson 95% cho accuracy | `[74.77%, 86.16%]` |

Các giá trị trên là kết quả của bộ dữ liệu giả lập với seed cố định trong demo; thay đổi dữ liệu, seed hoặc phiên bản thư viện có thể làm các chỉ số thay đổi.

**Lưu ý về đối chiếu:**

- `raw_sample_stats()` sử dụng độ lệch chuẩn mẫu hiệu chỉnh (`ddof=1`), trong khi `StandardScaler` dùng độ lệch chuẩn tổng thể (`ddof=0`). Vì vậy tỷ lệ chuẩn hóa có khác biệt hệ số; không nên yêu cầu tọa độ PCA trùng tuyệt đối.
- Dấu của vector riêng có thể đảo mà không làm thay đổi không gian riêng. Demo so sánh cosine theo trị tuyệt đối để xử lý tính bất định dấu.
- Hệ số `C` của Logistic Regression Scikit-learn được chọn để quy đổi gần tương đương với regularization L2 của mô hình tự cài. Sai khác nhỏ có thể xuất hiện do hàm mục tiêu, bộ tối ưu và điều kiện dừng.
- Scaler và PCA chỉ được fit trên tập train; tập test được biến đổi bằng các tham số đã fit để tránh rò rỉ dữ liệu (*data leakage*).
- MAP Beta-Bernoulli ở Chương 6 ước lượng tỷ lệ lớp dương (*class prevalence*), không phải MAP của vector trọng số Logistic Regression. Regularization L2 của Logistic Regression có diễn giải MAP với prior Gaussian trên hệ số (không phạt intercept).

Xem `integration/README.md` để biết chi tiết kiến trúc, các module được nạp, API và giới hạn thống kê của mini-pipeline.

---

## 7. Kiểm thử (Testing)

Dự án sử dụng Pytest cho các chương đã có bộ test tự động. Chạy lệnh tại thư mục gốc, sau khi đã cài thư viện cần thiết.

### 7.1. Chương 1 – Đại số tuyến tính

```bash
pip install -r ch1_linear_algebra/requirements.txt
python -m pytest ch1_linear_algebra/tests -v
```

Thư mục `tests/` gồm các nhóm kiểm thử phép toán ma trận, định thức, ma trận nghịch đảo, hạng và ứng dụng.

### 7.2. Chương 2 – Không gian vector và Ánh xạ tuyến tính

Chương 2 dùng thư mục `test/` (không phải `tests/`) và tên file `Test.py` viết hoa. Bộ test cần NumPy, SciPy, Scikit-learn, Matplotlib và Pytest.

Cài thư viện:

```bash
pip install numpy scipy scikit-learn matplotlib pytest
```

**Windows PowerShell:**

```powershell
$env:PYTHONPATH = "chap2-vector spaces/src"
python -m pytest -q "chap2-vector spaces/test/Test.py" -o "python_files=Test.py"
```

**macOS / Linux:**

```bash
PYTHONPATH="chap2-vector spaces/src" python -m pytest -q "chap2-vector spaces/test/Test.py" -o "python_files=Test.py"
```

Tham số `python_files=Test.py` giúp Pytest nhận diện tên file viết hoa đúng như cấu trúc hiện tại.

### 7.3. Chương 3 – Giải tích ma trận

Chương 3 hiện có `test.py` là script minh họa, chưa phải bộ kiểm thử Pytest theo quy ước `test_*.py` và các hàm `test_*`.

```bash
python ch3_matrix_calculus/test.py
```

Không xem lệnh `pytest ch3_matrix_calculus/test.py` là cách chạy bộ test chuẩn của chương này ở trạng thái hiện tại.

### 7.4. Chương 4 – Xác suất

```bash
pip install -r ch4_probability/requirements.txt
python -m pytest ch4_probability/tests -v
```

Bộ kiểm thử chính: `ch4_probability/tests/test_ch4_probability.py`.

### 7.5. Chương 5 – Các bài toán tối ưu

```bash
pip install -r ch5_optimization/requirements.txt
python -m pytest ch5_optimization/tests -v
```

Bộ kiểm thử chính: `ch5_optimization/tests/test_ch5.py`.

### 7.6. Chương 6 – Đặc trưng mẫu và Ước lượng

```bash
pip install -r ch6_estimation/requirements.txt
python -m pytest ch6_estimation/tests -v
```

Bộ kiểm thử chính: `ch6_estimation/tests/test_ch6_estimation.py`.

### 7.7. Mini-pipeline tích hợp

Thư mục `integration/` hiện cung cấp chương trình demo end-to-end dùng để kiểm tra tương tác giữa các module và đối chiếu Oracle; chưa có thư mục test Pytest riêng.

```bash
pip install -r ch6_estimation/requirements.txt pandas
python integration/demo_integration.py
```

Nếu chương trình chạy đến cuối, demo sẽ in các bảng kiểm chứng và tạo/cập nhật `integration/integration_results.png`.

### 7.8. Bảng tổng hợp lệnh chạy

| Thành phần | Cấu trúc hiện tại | Lệnh |
|---|---|---|
| Chương 1 | `tests/` | `python -m pytest ch1_linear_algebra/tests -v` |
| Chương 2 | `test/Test.py` | Thiết lập `PYTHONPATH`, sau đó chạy `python -m pytest -q "chap2-vector spaces/test/Test.py" -o "python_files=Test.py"` |
| Chương 3 | `test.py` là script | `python ch3_matrix_calculus/test.py` |
| Chương 4 | `tests/` | `python -m pytest ch4_probability/tests -v` |
| Chương 5 | `tests/` | `python -m pytest ch5_optimization/tests -v` |
| Chương 6 | `tests/` | `python -m pytest ch6_estimation/tests -v` |
| Tích hợp C1 | `demo_integration.py` | `python integration/demo_integration.py` |

**Phân biệt tên thư mục và file kiểm thử:**

- Chương 1, 4, 5 và 6 dùng thư mục `tests/`.
- Chương 2 dùng thư mục `test/`, file `Test.py` viết hoa.
- Chương 3 dùng file `test.py` viết thường nhưng hiện là script minh họa, không phải bộ test Pytest.
- `integration/` hiện kiểm tra luồng tích hợp thông qua demo end-to-end, chưa có bộ test Pytest độc lập.

Do cấu trúc và cấu hình kiểm thử giữa các chương khác nhau, nên chạy từng lệnh riêng theo hướng dẫn thay vì giả định một lệnh Pytest tại thư mục gốc có thể kiểm thử toàn bộ dự án.

---

## 8. Nguyên tắc kiểm chứng Oracle

Oracle là cơ sở đối chiếu độc lập dùng để đánh giá kết quả của thuật toán tự cài đặt.

| Phương pháp đối chiếu | Mục đích |
|---|---|
| Tính tay | Xác nhận kết quả trên các ví dụ có thể giải trực tiếp. |
| Công thức toán học độc lập | Kiểm tra tính đúng đắn dựa trên biểu thức hoặc định lý đã biết. |
| NumPy | Đối chiếu các phép toán mảng, ma trận, trị riêng và nghiệm phương trình tuyến tính. |
| SciPy | Đối chiếu một số phép tính khoa học và phương pháp số. |
| SymPy | Đối chiếu đạo hàm và biểu thức đại số dạng ký hiệu. |
| Scikit-learn | Đối chiếu chuẩn hóa, PCA, hồi quy tuyến tính và Logistic Regression. |
| Trường hợp biên | Kiểm tra dữ liệu rỗng, kích thước không hợp lệ, ma trận suy biến hoặc tình huống đặc biệt. |

### 8.1. Oracle trong mini-pipeline C1

Trong `integration/demo_integration.py`, các phép đối chiếu chính gồm:

1. **Thống kê và chuẩn hóa:** so sánh tỷ lệ độ lệch chuẩn mẫu của nhóm với độ lệch chuẩn tổng thể của `StandardScaler`.
2. **PCA:** so sánh trị riêng Jacobi với `numpy.linalg.eigh`; so sánh hướng vector riêng bằng cosine trị tuyệt đối.
3. **OLS:** so sánh hệ số từ phép nhân/nghịch đảo Gauss–Jordan Chương 1 với OLS Chương 6 và `numpy.linalg.solve`.
4. **Gradient:** so sánh gradient giải tích Chương 3 với sai phân số; so sánh nghiệm đóng OLS với Gradient Descent Chương 5.
5. **Mô hình:** đối chiếu hồi quy với `LinearRegression`, Logistic Regression tự cài với `LogisticRegression` của Scikit-learn.
6. **Đánh giá thống kê:** dùng Chương 6 để ước lượng phân phối chuẩn của phần dư và tính khoảng tin cậy cho sai số/accuracy.

Nguyên tắc chung:

- Oracle cần độc lập với phần thuật toán đang kiểm thử.
- So sánh số thực cần sử dụng dung sai phù hợp.
- Kiểm tra nhiều bộ dữ liệu, không chỉ một ví dụ thuận lợi.
- Bổ sung các trường hợp biên và dữ liệu không hợp lệ.
- Ghi nhận kết quả kiểm thử và giải thích sai lệch nếu có.
- Kết quả test thành công không thay thế yêu cầu hiểu và giải thích bản chất toán học.

---

## 9. Tài liệu dự án

Một số tài liệu đáng chú ý được tổ chức cùng mã nguồn:

| Tài liệu | Nội dung |
|---|---|
| `spec.md` | Đặc tả bài toán, công thức, dữ liệu đầu vào và đầu ra. |
| `analysis.md` | Phân tích thuật toán, kết quả và hạn chế. |
| `PROMPT_LOG.md` / `PROMPTS.md` | Nhật ký hoặc tập hợp prompt đã sử dụng. |
| `CODE_EXPLANATION.md` | Giải thích cách triển khai mã nguồn. |
| `ORACLE_AND_HAND_SOLUTIONS.md` | Lời giải tính tay và phương pháp đối chiếu. |
| `TEST_REPORT.md` | Báo cáo kiểm thử. |
| `DEBUG_LOG.md` | Nhật ký phát hiện và xử lý lỗi. |
| `REFLECTION.md` | Phản tư về quá trình thực hiện. |
| `SELF_STUDY_GUIDE.md` | Tài liệu tự học và chuẩn bị vấn đáp. |
| `flow/checklist.md` | Checklist kiểm tra quá trình thực hiện. |
| `flow/risks.md` | Rủi ro và phương án kiểm soát. |
| `integration/README.md` | Kiến trúc mini-pipeline, module nguồn, sơ đồ shape, API, Oracle và giới hạn diễn giải. |

---

## 10. Các hạng mục cần rà soát trước khi nộp

Các thành phần sau nằm trong kế hoạch/phân công ban đầu nhưng chưa xuất hiện trong bản ZIP đã tích hợp:

- `prompt_templates.md` ở thư mục gốc.
- `reflection.pdf`.
- `flow.png`.

Nhật ký prompt hiện được lưu trong một số thư mục chương như `ch1_linear_algebra/PROMPT_LOG.md` và `ch5_optimization/PROMPT_LOG.md`; Chương 4 và Chương 6 đang có `PROMPTS.md`. Nếu yêu cầu nộp bài cần một file `PROMPT_LOG.md` duy nhất ở thư mục gốc thì nhóm cần tổng hợp và bổ sung riêng.

Trước khi nộp, nên chạy lại demo tích hợp và các bộ test của từng chương trên một môi trường Python mới, sau đó cập nhật tài liệu nếu cấu trúc hoặc kết quả thực thi thay đổi.

---

## 11. Kết luận

Đồ án hướng đến việc kết hợp kiến thức Phương pháp toán cho Máy học với kỹ năng lập trình Python và quy trình phát triển phần mềm có sự hỗ trợ của AI. Giá trị của dự án không chỉ nằm ở chương trình chạy được, mà còn ở khả năng giải thích công thức, hiểu thuật toán, kiểm chứng kết quả và chịu trách nhiệm với mã nguồn.

Phần mini-pipeline C1 thể hiện khả năng kết nối các nội dung toán học thành một luồng xử lý học máy có thể thực nghiệm. Việc kết hợp Vibe Coding có kiểm soát với Oracle Verification giúp nhóm sử dụng AI như một công cụ hỗ trợ, đồng thời rèn luyện tư duy toán học, kỹ năng lập trình và năng lực giải quyết vấn đề trong lĩnh vực Machine Learning.

---

**Tên dự án:** Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding  
**Thư mục gốc:** `Python_PPTTMH-main/`  
**Ngôn ngữ:** Python  
**Phương pháp:** Vibe Coding có kiểm soát – Oracle Verification
