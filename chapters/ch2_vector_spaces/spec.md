# Đặc tả (spec) – Chương 2: Không gian Vector, Ánh xạ Tuyến tính & Chéo hóa

> Tài liệu đặc tả chuẩn theo Phụ lục 9.4 cho thư mục `chapters/ch2_vector_spaces/`, ánh xạ đầy đủ 7 nhóm cài đặt bắt buộc, 5 đề mẫu bài giảng và 2 bài tự đặt vào `src/` (`Cthuc.py`, `Cthucp.py`, `Cthucpp.py`), `examples/Solve.py` và bộ kiểm thử `tests/test_ch2_vector_spaces.py`.

## 0. Bảng đối chiếu yêu cầu đề bài → mã nguồn & kiểm thử

| Nhóm yêu cầu (Đề bài Mục 4 – Chương 2) | Mã công thức | File & Hàm thực hiện | Kiểm thử trong `tests/test_ch2_vector_spaces.py` |
|---|---|---|---|
| 1. ĐLTT, hạng, trích cơ sở & số chiều hệ vector | `CH2_F14` | `src/Cthucpp.py`: `analyze_vector_system`, `verify_same_span` | `test_vector_system_rank_and_basis` |
| 2. Chuẩn $\ell_2, \ell_\infty, \ell_p$, Frobenius & hình cầu $\ell_p$ trong $\mathbb{R}^2$ | `CH2_F01`, `CH2_F02`, `CH2_F15` | `src/Cthuc.py`: `vector_norm`, `frobenius_norm`; `src/Cthucpp.py`: `plot_unit_balls_r2` | `test_norms_vs_numpy`, `test_plot_unit_balls_r2_saves_png` |
| 3. Đổi cơ sở $P(B \to S)$ bằng $(B^* \mid S^*) \to (I \mid A)$ & $[u]_B = A[u]_S$ | `CH2_F03`, `CH2_F04` | `src/Cthuc.py`: `change_of_basis_matrix`, `transform_coordinates` | `test_change_of_basis_vd2`, `test_change_of_basis_direction_not_swapped`, `test_edge_cases_errors` |
| 4. Gram–Schmidt (CGS & MGS), kiểm $Q^TQ = I$ & cùng không gian sinh | `CH2_F05` | `src/Cthuc.py`: `gram_schmidt`, `gram_schmidt_modified`; `src/Cthucpp.py`: `verify_same_span` | `test_gram_schmidt_ortho_and_same_span`, `test_classical_vs_modified_gram_schmidt_orthogonality_loss`, `test_edge_cases_errors` |
| 5. Ánh xạ tuyến tính: kiểm tuyến tính, ma trận $A$, $\operatorname{Im} f$, $\operatorname{Ker} f$, $\dim\operatorname{Im}+\dim\operatorname{Ker}=n$, $A'=P^{-1}AP$ | `CH2_F09`, `CH2_F10`, `CH2_F11` | `src/Cthucp.py`: `verify_linearity`, `standard_matrix_of_linear_map`, `im_and_ker_basis`, `linear_map_change_basis` | `test_linear_map_im_ker_and_change_basis`, `test_linear_map_linearity_proof_example3` |
| 6. Đa thức đặc trưng $\det(A-\lambda I)$, $N_\lambda$, chéo hóa trực giao Jacobi & $A^k$ | `CH2_F12`, `CH2_F16` | `src/Cthucpp.py`: `characteristic_polynomial`, `eigenspace_basis`; `src/Cthucp.py`: `orthogonal_diagonalization_jacobi`, `matrix_power_diag` | `test_char_poly_eigenspace_and_ortho_diag`, `test_edge_cases_errors` |
| 7. Xác định dương: tiêu chuẩn Sylvester (2×2 & 3×3) & Cholesky $A = L L^H$ | `CH2_F06`, `CH2_F07`, `CH2_F08`, `CH2_F17` | `src/Cthuc.py`: `check_sylvester`, `cholesky_decomposition`, `matrix_trace`; `src/Cthucpp.py`: `cholesky_hermitian` | `test_sylvester_and_cholesky_real_and_hermitian`, `test_sylvester_2x2_and_3x3_and_cholesky_symmetry` |
| 8. Bài tự đặt cơ bản trên $P_2[x]$ ($T(p)=p'+2p$) | `CH2_F14`, `CH2_F16` | `src/Cthucpp.py`: `solve_custom_basic_p2x` | `test_custom_basic_p2x` |
| 9. Bài tự đặt ứng dụng ML: PCA từ đầu | `CH2_F12`, `CH2_F13` | `src/Cthucp.py`: `pca_from_scratch` | `test_pca_vs_sklearn` |
| 10. Hệ thống phân tích → chọn công thức → giải & Demo UI | `CH2_F01`–`CH2_F13` | `src/Cthuc.py`: `Chapter2SolverSystem`; `src/Cthucp.py`: `Chapter2SolverPart2`; `examples/Solve.py` | `test_solver_systems_end_to_end` |

---

## 1. Quy ước chung, Ràng buộc & Trường hợp biên

- **Quy ước biểu diễn vector:** Mọi hệ vector trong $\mathbb{R}^m$ (cơ sở $B^*, S^*$, hệ sinh $V$, cơ sở $\operatorname{Im} f$, $\operatorname{Ker} f$, không gian riêng $N_\lambda$, ma trận trực giao $P$) luôn xếp **theo CỘT**.
- **Ràng buộc tự cài đặt (`flow/RULES.md`):**
  - Toàn bộ lõi (RREF, Gauss–Jordan, định thức, Gram–Schmidt CGS/MGS, Sylvester, Cholesky thực/Hermitian, Faddeev–LeVerrier, phép xoay Givens–Jacobi, PCA) tự cài bằng NumPy cơ bản.
  - Không sửa mảng đầu vào tại chỗ (`copy=True`).
  - Chỉ dùng `np.linalg.qr`, `np.linalg.eigh`, `np.linalg.cholesky`, `scipy.linalg.null_space`, `sklearn.decomposition.PCA` làm **Oracle đối chiếu độc lập** trong `tests/test_ch2_vector_spaces.py`.
- **Dung sai số học mặc định:** `tol = 1e-10` (RREF, đổi cơ sở, Sylvester, Cholesky, Jacobi); `tol = 1e-12` (`_det_gauss`); `tol = 1e-8` (`eigenspace_basis`).
- **Trường hợp biên bắt buộc xử lý (`ValueError` hoặc trả cờ `False`):**
  1. Hệ cơ sở $B$ suy biến ($\det(B^*) = 0$) trong `change_of_basis_matrix` → ném `ValueError`.
  2. Hệ vector phụ thuộc tuyến tính ($\|u'_k\|_2 < \text{tol}$) trong `gram_schmidt` / `gram_schmidt_modified` → ném `ValueError`.
  3. Ma trận **không đối xứng** hoặc **không Hermitian** hoặc **bán xác định dương ($\det = 0$)** / **bất định** trong `cholesky_decomposition`, `cholesky_hermitian`, `orthogonal_diagonalization_jacobi` → ném `ValueError`; trong `check_sylvester` → trả `(False, ...)`.
  4. Ánh xạ phi tuyến trong `verify_linearity` → trả `(False, max_err)`.
  5. Ma trận chuyển $P$ suy biến trong `linear_map_change_basis` hoặc $k \notin [1, d]$ trong `pca_from_scratch` → ném `ValueError`.
  6. Ma trận điều kiện xấu (Hilbert $H_8$) → kiểm định độ mất trực giao CGS vs MGS.

---

## 2. Đặc tả chi tiết & Oracle kiểm chứng theo từng nhóm

1. **Chuẩn & Hình cầu đơn vị:** `vector_norm(x, p)`, `frobenius_norm(A)`, `plot_unit_balls_r2(p_values, save_path)`.  
   - *Oracle:* `np.linalg.norm(x, p)`, `np.linalg.norm(A, "fro")`; xuất file PNG hợp lệ trên Matplotlib $\ge 3.10$.
2. **Hệ vector, Đổi cơ sở & Gram–Schmidt:** `analyze_vector_system`, `change_of_basis_matrix`, `transform_coordinates`, `gram_schmidt`, `gram_schmidt_modified`, `verify_same_span`.  
   - *Oracle:* `np.linalg.matrix_rank`, `np.linalg.inv(B) @ S`, bất biến $B[u]_B = S[u]_S$, `np.linalg.qr`, $Q^T Q = I$.
3. **Ánh xạ tuyến tính & Đề mẫu 3 ($f(x,y,z) = (2x, x+y, x-y, x+z)$):** `verify_linearity`, `standard_matrix_of_linear_map`, `im_and_ker_basis`, `linear_map_change_basis`.  
   - *Chứng minh tuyến tính (giải tích):* Với mọi $u = (x_1, y_1, z_1), v = (x_2, y_2, z_2) \in \mathbb{R}^3$ và $\alpha, \beta \in \mathbb{R}$, từng thành phần của $f$ đều là tổ hợp tuyến tính bậc nhất không hằng số tự do nên $f(\alpha u + \beta v) = \alpha f(u) + \beta f(v)$.
   - *Oracle:* `verify_linearity` ($\text{max\_err} < 10^{-12}$), `np.linalg.matrix_rank`, `scipy.linalg.null_space`, $\dim\operatorname{Im} + \dim\operatorname{Ker} = 3$, `np.linalg.inv(P) @ A @ P`.
4. **Đa thức đặc trưng, $N_\lambda$, Chéo hóa trực giao & $A^k$:** `characteristic_polynomial`, `eigenspace_basis`, `orthogonal_diagonalization_jacobi`, `matrix_power_diag`.  
   - *Oracle:* `(-1)**n * np.poly(B)`, $Av = \lambda v$, `np.linalg.eigh(B)`, $\sum \lambda_i = \operatorname{tr}(B)$, $\prod \lambda_i = \det(B)$, `np.linalg.matrix_power(B, 4)`.
5. **Sylvester (2×2 & 3×3) & Cholesky thực/Hermitian:** `check_sylvester`, `cholesky_decomposition`, `cholesky_hermitian`, `matrix_trace`.  
   - *Oracle:* Định thức con góc trái tính tay (2×2 PD/PSD/indefinite & 3×3 PD/non-PD), `np.linalg.cholesky` (thực & phức), $L L^H = A$.
6. **Hai bài tự đặt:**
   - *Cơ bản (`solve_custom_basic_p2x`):* $T(p(x)) = p'(x) + 2p(x)$ trên $P_2[x]$ cơ sở $\{1, x, x^2\}$ → đa thức đặc trưng $-\lambda^3 + 6\lambda^2 - 12\lambda + 8 = (2-\lambda)^3$, $\dim N_2 = 1$.
   - *Ứng dụng ML (`pca_from_scratch`):* Tâm hóa $X_c \to \Sigma = \frac{1}{n-1}X_c^T X_c \to$ Jacobi $\to Z = X_c W_k$; đối chiếu `explained_variance_ratio_` với `sklearn.decomposition.PCA` ($< 10^{-6}$).

---

## 3. Tiêu chí xong (Definition of Done — Phụ lục 9.4)

- Toàn bộ **16/16** test trong `tests/test_ch2_vector_spaces.py` đạt **PASS** với sai số khớp Oracle theo ngưỡng (`< 1e-8` cho đại số, `< 1e-6` cho Jacobi/$A^k$/PCA).
- Mọi trường hợp biên (`B` suy biến, hệ phụ thuộc tuyến tính, ma trận không đối xứng/không xác định dương, ánh xạ phi tuyến) đều được xử lý và kiểm thử tự động.
- Trả lời đầy đủ **3 câu hỏi phản biện** đúng đề bài trong [`analysis.md`](analysis.md) kèm số liệu thí nghiệm thật; ghi nhận trung thực lỗi & cách sửa theo chuẩn 8 trường trong [`prompts.md`](prompts.md).
- Chạy độc lập hoặc chạy chung toàn kho bằng 1 lệnh đều xanh:
  ```bash
  pytest -v chapters/ch2_vector_spaces/tests/test_ch2_vector_spaces.py
  ```
