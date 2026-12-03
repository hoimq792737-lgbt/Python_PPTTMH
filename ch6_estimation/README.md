# Chương 6: Các đặc trưng mẫu và Phương pháp ước lượng (`ch6_estimation/`)

Thư mục triển khai trọn vẹn phần lập trình, kiểm thử, biểu đồ và phản tư của **Chương 6** theo đúng Khung quy trình 9 bước (Phần A — Mục 3.1) và Quy định chung (Mục 2).

## Cấu trúc thư mục

```text
ch6_estimation/
├── spec.md                       # Bước 1: Đặc tả tổng hợp toàn bộ bài toán Chương 6
├── specs/                        # Đặc tả tách riêng từng bài (spec_00 .. spec_06)
├── ORACLE_AND_HAND_SOLUTIONS.md  # Bước 2: Bài tập giải tay & danh sách Oracle kiểm chứng
├── PROMPTS.md                    # Bước 3: Khai báo AI & Nhật ký thiết kế Prompt
├── src/                          # Bước 4: Mã nguồn tự cài đặt theo từng module nhỏ
│   ├── foundations_ch1_3_5.py    # Nghịch đảo Gauss–Jordan (Ch.1), Cholesky (Ch.2), Gradient số (Ch.3), Gradient Ascent/Descent (Ch.5)
│   ├── quantiles.py              # Phân vị chuẩn, Student-t và Chi-bình phương tự cài đặt từ đầu
│   ├── sample_stats.py           # Đặc trưng mẫu từ dữ liệu thô, bảng tần số, bảng khoảng, vector mẫu & mô phỏng độ chệch S^2
│   ├── confidence_intervals.py   # Khoảng tin cậy 2 phía & 1 phía (trung bình, tỷ lệ, phương sai) + mô phỏng độ phủ >= 10,000 mẫu
│   ├── ols.py                    # Hồi quy OLS đơn, đa thức & nhiều biến (công thức đóng, PT chuẩn Ch.1, Gradient Ch.3-5)
│   ├── mle.py                    # MLE giải tích & đối chiếu Gradient Ascent cho Chuẩn 1D/nD, Categorical, Nhị thức, Poisson, Mũ
│   ├── map_estimation.py         # Mô hình liên hợp Beta–Bernoulli MAP & khảo sát hội tụ về MLE khi n tăng
│   └── custom_problems.py        # 2 bài tự đặt: Kiểm định CI pin EV & Bộ phân loại sinh Gaussian (QDA) + Hồi quy MAP-Ridge
├── CODE_EXPLANATION.md           # Bước 5: Giải thích từng thuật toán đối chiếu công thức toán
├── tests/
│   └── test_ch6_estimation.py    # Bước 6: Bộ kiểm thử pytest đối chiếu numpy, scipy, sympy, scikit-learn
├── TEST_REPORT.md                # Báo cáo kết quả kiểm thử chi tiết
├── DEBUG_LOG.md                  # Bước 7: Nhật ký gỡ lỗi thực tế & nguyên nhân gốc
├── demo_ch6.py                   # Bước 8: Script chạy toàn bộ ví dụ và xuất biểu đồ vào figures/
├── figures/                      # 4 bộ biểu đồ kiểm chứng trực quan
└── REFLECTION.md                 # Bước 9: Phản tư & trả lời 3 Câu hỏi phản biện Chương 6
```

## Hướng dẫn chạy độc lập (chỉ cần thư mục `ch6_estimation/`)

Thư mục được cấu hình hoàn toàn khép kín (có sẵn `requirements.txt`, `pytest.ini`, `conftest.py`), chạy trực tiếp dù đứng bên trong `ch6_estimation/` hay đứng từ thư mục gốc repo GitHub:

```bash
# Cài đặt thư viện (nếu máy mới chưa cài)
pip install -r requirements.txt

# Cách 1: Đứng trực tiếp bên trong thư mục ch6_estimation/
cd ch6_estimation
pytest -v
python demo_ch6.py

# Cách 2: Đứng ở thư mục cha chứa 2 folder ch4_probability/ và ch6_estimation/
pytest ch6_estimation/tests -v
python ch6_estimation/demo_ch6.py
```
