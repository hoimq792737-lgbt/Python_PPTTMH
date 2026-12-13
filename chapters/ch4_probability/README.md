# Chương 4: Tổ hợp và Xác suất (`ch4_probability/`)

Thư mục triển khai trọn vẹn phần lập trình, kiểm thử, biểu đồ và tài liệu tự học của **Chương 4 (Tổ hợp và Xác suất)** theo đúng Khung quy trình 9 bước (Phần A — Mục 3.1) và Quy định chung (Mục 2).

## Cấu trúc thư mục

```text
ch4_probability/
├── spec.md                       # Bước 1: Đặc tả tổng hợp toàn bộ 8 bài toán Chương 4
├── specs/                        # Đặc tả tách riêng từng bài (spec_01 .. spec_08)
├── ORACLE_AND_HAND_SOLUTIONS.md  # Bước 2: Bài tập giải tay & danh sách Oracle kiểm chứng
├── PROMPTS.md                    # Bước 3: Khai báo AI & Nhật ký thiết kế Prompt
├── src/                          # Bước 4: Mã nguồn tự cài đặt theo từng module nhỏ
│   ├── combinatorics.py          # Hoán vị, chỉnh hợp, tổ hợp (truy hồi & Lanczos log-gamma), Nhị thức, Siêu bội
│   ├── bayes.py                  # Xác suất đầy đủ, Bayes & khảo sát hội tụ Monte Carlo O(1/sqrt(N))
│   ├── distributions.py          # PMF/PDF/CDF cho Nhị thức, Poisson, Chuẩn, Đều, Mũ + sinh mẫu biến đổi ngược
│   ├── discrete_rv.py            # EX, DX, ModX, MedX & so sánh rủi ro hai phương án cùng kỳ vọng
│   ├── inequalities_limit.py     # Cận Markov, Chebyshev, Luật số lớn (LLN) & Xấp xỉ chuẩn (CLT)
│   ├── bivariate_discrete.py     # Vector rời rạc 2D, phân phối biên, Cov, Corr, E(Y|X), tối ưu Var(sX+(1-s)Y)
│   ├── multivariate_normal.py    # Khai triển Cholesky tự cài (Chương 2), Box-Muller & N(mu, Lambda)
│   └── custom_problems.py        # 2 bài tự đặt: Chẩn đoán y khoa Bayes & Categorical Naive Bayes (Laplace)
├── CODE_EXPLANATION.md           # Bước 5: Giải thích từng thuật toán đối chiếu công thức toán
├── tests/
│   └── test_ch4_probability.py   # Bước 6: Bộ kiểm thử pytest đối chiếu scipy, sympy, scikit-learn
├── TEST_REPORT.md                # Báo cáo kết quả kiểm thử chi tiết
├── DEBUG_LOG.md                  # Bước 7: Nhật ký gỡ lỗi & xử lý ổn định số học
├── demo_ch4.py                   # Bước 8: Script chạy toàn bộ ví dụ và xuất biểu đồ vào figures/
├── figures/                      # Các biểu đồ histogram, LLN/CLT, cận xác suất, Cholesky MVN
├── REFLECTION.md                 # Bước 9: Phản tư & trả lời 3 Câu hỏi phản biện Chương 4
└── SELF_STUDY_GUIDE.md           # Khung hướng dẫn tự học 1–2 trang & 5 câu hỏi tự đặt kèm đáp án
```

## Hướng dẫn chạy độc lập (chỉ cần thư mục `ch4_probability/`)

Thư mục được cấu hình hoàn toàn khép kín (có sẵn `requirements.txt`, `pytest.ini`, `conftest.py`), chạy trực tiếp dù đứng bên trong `ch4_probability/` hay đứng từ thư mục gốc repo GitHub:

```bash
# Cài đặt thư viện (nếu máy mới chưa cài)
pip install -r requirements.txt

# Cách 1: Đứng trực tiếp bên trong thư mục ch4_probability/
cd ch4_probability
pytest -v
python demo_ch4.py

# Cách 2: Đứng ở thư mục cha chứa 2 folder ch4_probability/ và ch6_estimation/
pytest ch4_probability/tests -v
python ch4_probability/demo_ch4.py
```
