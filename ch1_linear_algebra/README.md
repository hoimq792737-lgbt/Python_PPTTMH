# Chương 1 – Ma trận và Định thức (thư viện `mlmath`)

Bài tập lớn môn *Phương pháp toán cho Máy học*. Thư viện Python **tự cài đặt** các phép toán và thuật toán của Chương 1 (nhân ma trận, định thức bằng Laplace và Gauss, hạng, nghịch đảo bằng Gauss–Jordan và adj/det), có bộ kiểm thử `pytest` đối chiếu độc lập với NumPy, các bài tập mẫu, bài tự đặt và đo thời gian.

## Chức năng
- **Phép toán:** `transpose`, `conjugate_transpose`, `add`, `multiply` (c_ij = Σ a_ik·b_kj), `matrix_power`.
- **Nhận dạng dạng:** `is_row_echelon`, `is_upper_triangular`, `is_lower_triangular`, `is_diagonal`, `is_identity`, `is_symmetric`, `is_hermitian` (có dung sai).
- **Định thức:** `det_laplace` (O(n!)), `det_gauss` (O(n³)), `minor_matrix`, `cofactor`.
- **Hạng:** `row_echelon_form` (có ghi từng bước), `rank`.
- **Nghịch đảo & hệ phương trình:** `inverse_gj`, `inverse_adj`, `cofactor_matrix`, `adjugate`, `inverse_residual`, `solve_gj`, `classify_linear_system`.
- Ma trận suy biến ⇒ `SingularMatrixError`; dữ liệu sai ⇒ `TypeError`/`ValueError` có thông báo rõ.

## Cấu trúc thư mục
```
ch1_linear_algebra/
├── README.md  requirements.txt  pyproject.toml  .gitignore
├── spec.md          # đặc tả (viết trước khi code)
├── analysis.md      # phân tích ~1 trang
├── prompts.md  PROMPT_LOG.md
├── src/mlmath/      # __init__.py, ch1.py (thư viện)
├── tests/           # 6 file pytest (263 test)
├── examples/        # lecture_examples.py, custom_basic_problem.py, linear_regression.py, benchmark_determinant.py
└── docs/            # results.md (kết quả thật), viva_notes.md, benchmark_determinant.{png,csv,md}, outputs/
```

## Yêu cầu môi trường
Python ≥ 3.10; `numpy`, `matplotlib` (chỉ để vẽ biểu đồ benchmark), `pytest` (xem `requirements.txt`). Đã chạy thực tế trên Python 3.13 (NumPy 2.5, pytest 9.1). Python 3.10–3.12 chưa chạy thử được trong môi trường làm bài (chỉ kiểm tra cú pháp tương thích 3.10).

## Cài đặt
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # tùy chọn; pytest và examples vẫn chạy được không cần bước này
```

## Chạy test (một lệnh)
```bash
python -m pytest
```
Kết quả mong đợi: `263 passed`.

## Chạy chương trình
```bash
python examples/lecture_examples.py        # Bài mẫu 1–5
python examples/custom_basic_problem.py    # Bài cơ bản 4×4 có tham số
python examples/linear_regression.py       # Bài ứng dụng ML
python examples/benchmark_determinant.py   # Đo thời gian (~15 giây); ghi vào docs/
```
Kết quả đã chạy thật: `docs/results.md`.

## Ví dụ sử dụng
```python
import numpy as np
from mlmath import det_laplace, det_gauss, inverse_gj, inverse_adj, rank, multiply, SingularMatrixError

A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)
det_laplace(A), det_gauss(A)        # (2.0, 2.0)
inverse_gj(A)                        # [[-1.5 -1.5  2.], [1. 1. -1.], [-0.5 0.5 0.]]
rank([[1, 2], [2, 4]])               # 1
try:
    inverse_gj([[1, 2], [2, 4]])
except SingularMatrixError as e:
    print(e)                         # Ma trận suy biến ...
```

## Giới hạn hiện tại
- Cài bằng vòng lặp Python nên chậm; `det_laplace` chỉ dùng cho n ≲ 10.
- Số học `float64`, ngưỡng "bằng 0" tương đối 1e-12 (xem `spec.md`); ma trận điều kiện rất xấu có thể bị báo suy biến.
- Chưa có số học hữu tỉ/chính xác, chưa hỗ trợ ma trận thưa hay nhiều chiều > 2.
- Chưa kiểm chứng trên Python 3.10–3.12 và chưa cài từ môi trường sạch có Internet (xem phần bàn giao).
- `PROMPT_LOG.md` chỉ ghi các sự kiện có thật trong phiên làm bài này; bạn cần bổ sung nhật ký của riêng mình.

## Đưa lên GitHub
```bash
git init && git add . && git commit -m "Chương 1: thư viện ma trận - định thức, test, ví dụ, tài liệu"
git branch -M main
git remote add origin https://github.com/<tên-bạn>/<tên-repo>.git
git push -u origin main
```
(Đề yêu cầu commit nhỏ, thường xuyên: hãy commit theo từng nhóm chức năng khi bạn đọc/hiểu mã.)
