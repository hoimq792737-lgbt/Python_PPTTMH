# Prompts – Chương 2: Không gian Vector & Ánh xạ Tuyến tính

- **Công cụ AI & phiên bản đã sử dụng:**
  - Giai đoạn sinh mã ban đầu (`src/Cthuc.py`, `src/Cthucp.py`, `src/Cthucpp.py`, `examples/Solve.py`): Trợ lý AI tạo sinh (nhóm chưa lưu nguyên văn bản ghi hội thoại thô lúc sinh mã ban đầu).
  - Giai đoạn rà soát, kiểm chứng, sửa lỗi & chuẩn hóa (2026-12-08 → 2026-12-13): **Google Antigravity Agent** (trên môi trường Python 3.12.16, NumPy 2.5.5, Matplotlib 3.11.2, pytest 9.2.0).

> **Lưu ý trung thực (Mục 2 – Liêm chính học thuật):**
> - **Mục 1** trình bày các *prompt đặc tả tái lập từ mã nguồn* phản ánh đúng kiến trúc và mã công thức `CH2_F01`–`CH2_F17` trong `src/` (nhóm có thể bổ sung thêm nguyên văn hội thoại gốc nếu còn lưu trữ).
> - **Mục 2** ghi lại **3 lỗi thực tế đã xảy ra và được kiểm chứng bằng `pytest`** trình bày đầy đủ theo **khung 8 trường của Phụ lục 9.1**.

---

## 1. Prompt đặc tả theo 3 module lõi trong `src/` (`[ĐẶC TẢ TÁI LẬP TỪ MÃ NGUỒN]`)

### Prompt 2.1 — Chuẩn, Đổi cơ sở, Gram–Schmidt & Cholesky (`src/Cthuc.py`)
> **Vai trò:** Trợ giảng lập trình Toán cho Học máy.  
> **Ngữ cảnh:** Cài đặt `src/Cthuc.py` kèm `FORMULA_CATALOG` (`CH2_F01`–`CH2_F08`) và `Chapter2SolverSystem`.  
> **Ràng buộc:** Xếp vector theo **cột**; tự cài `_det_gauss`, `change_of_basis_matrix` theo `(B* | S*) -> (I | P)`, `transform_coordinates`, `gram_schmidt` (CGS) + `gram_schmidt_modified` (MGS), `check_sylvester`, `cholesky_decomposition` ($A = L L^T$, kiểm tra đối xứng & xác định dương), `matrix_trace`.

### Prompt 2.2 — Ánh xạ tuyến tính, Chéo hóa trực giao Jacobi & PCA (`src/Cthucp.py`)
> **Ngữ cảnh:** Mở rộng `src/Cthucp.py` (`CH2_F09`–`CH2_F13` và `Chapter2SolverPart2`).  
> **Yêu cầu:** Tự cài `_rref`, `_inverse_gj`, `verify_linearity`, `standard_matrix_of_linear_map`, `im_and_ker_basis` (kiểm $\dim\operatorname{Im} + \dim\operatorname{Ker} = n$), `linear_map_change_basis` ($A'=P^{-1}AP$), phép xoay Givens–Jacobi (`orthogonal_diagonalization_jacobi`, `matrix_power_diag`) và `pca_from_scratch` đối chiếu `sklearn.decomposition.PCA`.

### Prompt 2.3 — Hệ vector, Hình cầu $\ell_p$, Faddeev–LeVerrier, Cholesky Hermitian & Bài $P_2[x]$ (`src/Cthucpp.py`)
> **Ngữ cảnh:** Bổ sung `src/Cthucpp.py` (`CH2_F14`–`CH2_F17`).  
> **Yêu cầu:** `analyze_vector_system`, `verify_same_span`, `plot_unit_balls_r2`, `characteristic_polynomial` (Faddeev–LeVerrier), `eigenspace_basis` ($N_\lambda = \operatorname{Ker}(A-\lambda I)$), `cholesky_hermitian` ($A = L L^H$) và `solve_custom_basic_p2x` cho $T(p)=p'+2p$ trên $P_2[x]$.

---

## 2. Nhật ký phát hiện & sửa lỗi thực tế (Chuẩn 8 trường – Phụ lục 9.1)

### [Ch2-R1] Lỗi API Matplotlib ≥ 3.10 trong `plot_unit_balls_r2` (`src/Cthucpp.py`) — *AI sinh mã dùng API đã bị loại bỏ*
- **Mục tiêu:** Vẽ đường đồng mức hình cầu đơn vị $\|x\|_p = 1$ trong $\mathbb{R}^2$ cho $p \in \{1, 2, 4, \infty\}$ có chú thích từng đường.
- **Prompt:** *"Tích hợp toàn bộ các hàm Chương 2 vào cụm `solvers/` & `app.py`, đồng thời kiểm thử tự động `plot_unit_balls_r2` xuất ảnh PNG."*
- **Kết quả AI (mã gốc):** Mã gốc viết `cs = plt.contour(...); cs.collections[0].set_label(label)`.
- **Kiểm chứng:** Chạy `test_plot_unit_balls_r2_saves_png` trên Matplotlib `3.11.2` → **SAI**, ném `AttributeError: 'QuadContourSet' object has no attribute 'collections'`.
- **Nguyên nhân:** Thuộc tính `.collections` của `QuadContourSet` đã bị loại bỏ từ Matplotlib 3.10; mã AI sinh theo API cũ chưa được chạy test đồ thị trên môi trường mới.
- **Prompt sửa lỗi:** *"Thay `cs.collections[0].set_label(label)` bằng đối tượng chú thích tương thích Matplotlib 3.10+ (`Line2D`) và bổ sung unit test xuất PNG bằng backend `Agg`."*
- **Kết quả cuối:** ĐÚNG — `test_plot_unit_balls_r2_saves_png` PASS, xuất PNG sắc nét không cảnh báo trên Matplotlib 3.11.2.
- **Bài học:** Không bao giờ bỏ qua unit test cho hàm vẽ biểu đồ; luôn chạy test với backend `Agg` trên đúng phiên bản thư viện trong `requirements.txt`.

### [Ch2-R2] Thiếu kiểm tra tính đối xứng khi gọi độc lập `cholesky_decomposition` (`src/Cthuc.py`) — *Lỗi bỏ sót tiền điều kiện toán học*
- **Mục tiêu:** Đảm bảo khai triển Cholesky thực $A = L L^T$ từ chối mọi ma trận không đối xứng.
- **Prompt:** *"Đọc kỹ yêu cầu đề bài và rà soát toàn bộ hàm lõi Chương 2 cùng các trường hợp biên còn thiếu."*
- **Kết quả AI (mã gốc):** Hàm `cholesky_decomposition(A)` chỉ lặp qua phần tam giác dưới $j \le i$ mà không gọi `_is_symmetric(A)`, nên với ma trận không đối xứng `A = [[4, 100], [1, 9]]` hàm vẫn trả về ma trận $L$ sao cho $L L^T \ne A$ thay vì báo lỗi.
- **Kiểm chứng:** Viết test trường hợp biên `cholesky_decomposition([[4, 100], [1, 9]])` kỳ vọng `ValueError` → **SAI** trước khi vá (không ném ngoại lệ).
- **Nguyên nhân:** Chỉ kiểm tra `_is_symmetric(A)` ở lớp bao ngoài `Chapter2SolverSystem.analyze()` mà quên kiểm tra ngay bên trong hàm lõi `cholesky_decomposition()`.
- **Prompt sửa lỗi:** *"Bổ sung kiểm tra `_is_symmetric(A, tol)` ngay đầu `cholesky_decomposition`, ném `ValueError` khi không đối xứng và thêm test cho các ca 2×2 & 3×3."*
- **Kết quả cuối:** ĐÚNG — `test_sylvester_2x2_and_3x3_and_cholesky_symmetry` PASS.
- **Bài học:** Mọi hàm lõi phải tự bảo vệ tiền điều kiện toán học của chính nó, không phụ thuộc vào lớp gọi bên ngoài.

### [Ch2-R3] `pytest` lỗi `ModuleNotFoundError` & thiếu cấu trúc thư mục chuẩn nộp bài
- **Mục tiêu:** Chạy `pytest` độc lập cho Chương 2 và chạy chung toàn kho bằng 1 lệnh duy nhất.
- **Prompt:** *"Điều chỉnh thư mục Chương 2 chuẩn hóa `spec.md`, `src/`, `tests/`, `prompts.md`, `analysis.md` và đối chiếu yêu cầu nộp bài."*
- **Kết quả AI (ban đầu):** Thư mục tên `chap2-vector spaces/` (có khoảng trắng), thư mục kiểm thử đặt tên `test/` thiếu `conftest.py`, file Streamlit `Slove.py` viết sai chính tả nằm lẫn trong `test/`, chạy `pytest` từ thư mục gốc báo `ModuleNotFoundError: No module named 'Cthucpp'`.
- **Kiểm chứng:** Chạy `pytest "chap2-vector spaces/test/test_ch2_vector_spaces.py"` → **SAI** (`ModuleNotFoundError`).
- **Nguyên nhân:** Thiếu `src/__init__.py` và `tests/conftest.py` tự động thêm `src/` vào `sys.path`; đặt tên chưa khớp Mục 6.
- **Prompt sửa lỗi:** *"Chuẩn hóa sang `chapters/ch2_vector_spaces/` với `src/`, `tests/` (`conftest.py`), chuyển `Slove.py` sang `examples/Solve.py`, mở rộng test kiểm chứng toàn bộ đề mẫu và câu hỏi phản biện."*
- **Kết quả cuối:** ĐÚNG — `pytest -v chapters/ch2_vector_spaces/tests/test_ch2_vector_spaces.py` đạt **16/16 PASSED**.
- **Bài học:** Chuẩn hóa cấu trúc thư mục và `conftest.py` ngay từ Bước 8 giúp dự án tái lập dễ dàng trên mọi máy chấm bài.
