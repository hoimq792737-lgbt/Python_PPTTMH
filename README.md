# Bài Tập Lớn: Lập Trình Phương Pháp Toán Cho Máy Học Bằng Python Với Vibe Coding

Kho mã nguồn tổng hợp cho học phần **Phương pháp Toán cho Máy học** (Chương 1 → Chương 6), được tổ chức **đúng chuẩn cây sản phẩm nộp Mục 6** kèm cụm thư viện hợp nhất `solvers/` và ứng dụng web tương tác Streamlit `app.py` (34 dạng bài).

---

## 1. Cấu trúc kho mã (theo đúng thứ tự nộp Mục 6)

```text
Python_PPTTMH/
├── README.md                          # Giới thiệu, cài đặt, chạy test 1 lệnh & bảng thành viên
├── requirements.txt                   # Thư viện Python 3.10+ (numpy, scipy, sympy, matplotlib, scikit-learn, pytest, streamlit)
├── pytest.ini                         # Cấu hình chạy TOÀN BỘ 346 tests bằng 1 lệnh `pytest`
├── flow/                              # Phần A — Thiết lập quy trình Vibe Coding (20% điểm)
│   ├── flow.png                       # Sơ đồ 9 bước Vibe Coding & 4 Cổng chất lượng (A1)
│   ├── flow.mmd                       # Mã Mermaid sơ đồ flow (A1)
│   ├── flow.md                        # Giải thích thứ tự 9 bước & Quality Gates (A1)
│   ├── RULES.md                       # Bộ quy tắc cho AI & danh sách thư viện bị cấm (A2)
│   ├── prompt_templates.md            # 5 mẫu prompt tái sử dụng (A3)
│   ├── checklist.md                   # Checklist Definition of Done (A4)
│   ├── risks.md                       # 10 rủi ro đặc thù toán/ML & biện pháp phòng ngừa (A6)
│   ├── pilot.md                       # Chạy thử flow 9 bước trên bài pilot Welford/Matmul (A7)
│   ├── pilot_demo.py                  # Mã nguồn Pilot A7
│   └── test_pilot.py                  # Kiểm thử Pilot A7 (4 tests)
├── chapters/                          # Phần B — Áp dụng flow vào 6 chương (60% điểm)
│   ├── ch1_linear_algebra/            # spec.md, src/, tests/, prompts.md, analysis.md (263 tests)
│   ├── ch2_vector_spaces/             # spec.md, src/, tests/, prompts.md, analysis.md, examples/Solve.py (16 tests)
│   ├── ch3_matrix_calculus/           # spec.md, src/, tests/, prompts.md, analysis.md (6 tests)
│   ├── ch4_probability/               # spec.md, src/, tests/, prompts.md, analysis.md, selfstudy.md (13 tests)
│   ├── ch5_optimization/              # spec.md, src/, tests/, prompts.md, analysis.md (27 tests)
│   └── ch6_estimation/                # spec.md, src/, tests/, prompts.md, analysis.md (8 tests)
├── integration/                       # Phần C1 — Mini-pipeline ML tích hợp Ch.1 → Ch.6
│   ├── README.md                      # Mô tả luồng pipeline & kết quả thực nghiệm
│   ├── pipeline.py                    # Pipeline Breast Cancer (Ch.1→Ch.6: PCA, Grad Check, GD/Newton, MLE/MAP/CI, GGC)
│   ├── end_to_end_pipeline.py         # EndToEndMLPipeline hỗ trợ cả Hồi quy (OLS/GD) & Phân loại (từ bản C1 của nhóm)
│   ├── demo_integration.py            # Demo đối chiếu Oracle cho EndToEndMLPipeline
│   ├── test_pipeline.py               # Kiểm thử tự động toàn luồng (1 test end-to-end)
│   ├── pipeline_summary.png           # Biểu đồ 3 khung cho pipeline.py
│   └── integration_results.png        # Biểu đồ đối chiếu cho demo_integration.py
├── PROMPT_LOG.md                      # Nhật ký prompt & gỡ lỗi đầy đủ chuẩn 8 trường (Phụ lục 9.1)
├── reflection.pdf                     # Phần C2 — Báo cáo phản tư Vibe Coding (4 trang A4)
├── docs/
│   ├── architecture.png               # Sơ đồ kiến trúc liên kết thuật toán giữa 6 chương
│   └── reflection.md                  # Bản nguồn Markdown của reflection.pdf
├── solvers/                           # Cụm thư viện hợp nhất 6 chương (12/12 Oracle PASS)
├── tests/
│   └── test_solvers_unified.py        # Kiểm thử cụm solvers/ (8 tests)
└── app.py                             # Ứng dụng Streamlit tương tác toàn bộ 6 chương (34 dạng bài)
```

---

## 2. Cài đặt môi trường & Chạy kiểm chứng

```bash
# 1. Cài đặt thư viện (Python >= 3.10)
pip install -r requirements.txt

# 2. Chạy TOÀN BỘ kiểm thử 6 chương + Flow Pilot + Integration + Solvers bằng MỘT LỆNH DUY NHẤT:
pytest

# 3. Chạy kiểm chứng nhanh 12/12 nhóm Oracle liên chương:
python3 -m solvers.runner

# 4. Chạy Mini-pipeline ML tích hợp (Phần C1):
python3 -m integration.pipeline
python3 integration/demo_integration.py

# 5. Khởi chạy ứng dụng web tương tác Streamlit (6 chương, 34 dạng bài):
streamlit run app.py
```

---

## 3. Kết quả kiểm chứng thực tế trên toàn kho mã

| Hạng mục | Lệnh chạy | Kết quả đo thực tế |
|---|---|---|
| **Toàn bộ kiểm thử (1 lệnh duy nhất)** | `pytest` | **346 / 346 PASSED** (`~30s`) |
| — Phần A Pilot (`flow/`) | `pytest flow/test_pilot.py` | **4 passed** |
| — Chương 1 (`ch1_linear_algebra`) | `pytest chapters/ch1_linear_algebra/tests` | **263 passed** |
| — Chương 2 (`ch2_vector_spaces`) | `pytest chapters/ch2_vector_spaces/tests` | **16 passed** |
| — Chương 3 (`ch3_matrix_calculus`) | `pytest chapters/ch3_matrix_calculus/tests` | **6 passed** |
| — Chương 4 (`ch4_probability`) | `pytest chapters/ch4_probability/tests` | **13 passed** |
| — Chương 5 (`ch5_optimization`) | `pytest chapters/ch5_optimization/tests` | **27 passed** |
| — Chương 6 (`ch6_estimation`) | `pytest chapters/ch6_estimation/tests` | **8 passed** |
| — Phần C1 (`integration/`) | `pytest integration/test_pipeline.py` | **1 passed** (Test acc `96.46%`, CI 95% `[91.25%, 98.61%]`) |
| — Cụm hợp nhất (`tests/`) | `pytest tests/test_solvers_unified.py` | **8 passed** |
| **Bộ kiểm chứng nhanh liên chương** | `python3 -m solvers.runner` | **12 / 12 PASS** |
| **Giao diện tương tác Streamlit** | `streamlit run app.py` | **34 / 34 dạng bài PASS** |

---

## 4. Khai báo Công cụ AI & Bảng phân công thành viên (Mục 2)

- **Công cụ AI & phiên bản đã sử dụng:** Claude (`claude-sonnet-5-5` cho Chương 1 & phiên rà soát Chương 5), Google Antigravity Agent / Gemini 4 Carbon High (cho Phần A, Chương 4, Chương 6, rà soát/chuẩn hóa Chương 2 & Chương 3, Phần C1 & C2). Chi tiết xem [`PROMPT_LOG.md`](PROMPT_LOG.md).
- **Bảng phân công & tỷ lệ % đóng góp thành viên *(các thành viên điền họ tên, MSSV, công cụ AI và % thực tế tổng = 100% trước khi nộp)*:**

| STT | Thành viên | MSSV | Phần công việc phụ trách | Công cụ AI sử dụng | Tỷ lệ đóng góp |
|:---:|---|---|---|---|:---:|
| 1 | ................................ | ................ | `chapters/ch4_probability/` và `chapters/ch6_estimation/` | ................................ | ......% |
| 2 | ................................ | ................ | `README.md`, `chapters/ch1_linear_algebra/` và `integration/` | ................................ | ......% |
| 3 | ................................ | ................ | `flow/prompt_templates.md`, `chapters/ch3_matrix_calculus/` và `reflection.pdf` | ................................ | ......% |
| 4 | ................................ | ................ | `flow/flow.png`, `chapters/ch2_vector_spaces/` và `PROMPT_LOG.md` | ................................ | ......% |
| 5 | ................................ | ................ | `flow/checklist.md`, `chapters/ch5_optimization/` và `flow/risks.md` | ................................ | ......% |
| | **Tổng cộng** | | | | **100%** |