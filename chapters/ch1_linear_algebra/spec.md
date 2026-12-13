# Đặc tả (spec) – Chương 1: Ma trận và Định thức

> Tài liệu này được viết **trước khi viết mã** (Bước 2 của quy trình). Mọi hàm nằm trong `src/mlmath/ch1.py`.
> Ký hiệu: `A ∈ ℝ^{m×n}` (hoặc ℂ^{m×n}); `aᵢⱼ` là phần tử hàng i, cột j (đánh số từ 1 trong công thức, từ 0 trong mã).

## 0. Bảng đối chiếu yêu cầu đề bài → sản phẩm

| Yêu cầu đề bài | Hàm / file thực hiện | Kiểm thử |
|---|---|---|
| A. Chuyển vị, chuyển vị liên hợp, cộng, nhân, lũy thừa | `transpose`, `conjugate_transpose`, `add`, `multiply`, `matrix_power` | `tests/test_matrix_operations.py` |
| B. Nhận dạng dạng ma trận | `is_row_echelon`, `is_upper_triangular`, `is_lower_triangular`, `is_diagonal`, `is_symmetric`, `is_hermitian` (+ `is_identity`) | `tests/test_matrix_types.py` |
| C1. Định thức Laplace O(n!) | `det_laplace`, `minor_matrix`, `cofactor` | `tests/test_determinant.py` |
| C2. Định thức đưa về dạng tam giác O(n³) | `det_gauss` | `tests/test_determinant.py` |
| C3. Đo thời gian | `examples/benchmark_determinant.py` → `docs/` | chạy thực tế, `docs/results.md` |
| D. Hạng ma trận | `row_echelon_form`, `rank` | `tests/test_rank.py` |
| E1. Nghịch đảo Gauss–Jordan | `inverse_gj` (+ `solve_gj`) | `tests/test_inverse.py` |
| E2. Nghịch đảo adj(A)/det(A) | `cofactor_matrix`, `adjugate`, `inverse_adj` | `tests/test_inverse.py` |
| Bài mẫu 1–5 | `examples/lecture_examples.py` | `tests/test_applications.py` |
| Bài cơ bản tự đặt (4×4 có tham số) | `examples/custom_basic_problem.py` | `tests/test_applications.py` |
| Bài ứng dụng ML (hồi quy tuyến tính) | `examples/linear_regression.py` | `tests/test_applications.py` |

## 1. Quy ước chung (áp dụng cho mọi hàm)

**Đầu vào.** Ma trận là `numpy.ndarray` 2 chiều hoặc "array-like" (list lồng nhau). Kiểu phần tử hợp lệ: số nguyên, số thực, số phức.

**Kiểm tra đầu vào (ném lỗi rõ ràng):**
- `TypeError`: phần tử không phải số (chuỗi, `None`, `bool`, object); `k` của lũy thừa không phải số nguyên.
- `ValueError`: không phải mảng 2 chiều, rỗng, danh sách các hàng có độ dài khác nhau, chứa `NaN`/`inf`, sai kích thước (không cùng cỡ để cộng, không khớp để nhân, không vuông khi cần vuông), `k < 0`, tham số `tol` âm.
- `SingularMatrixError` (lớp con của `ValueError`): ma trận không khả nghịch khi tìm nghịch đảo / giải hệ.

**Không sửa dữ liệu vào.** Mọi hàm làm việc trên bản sao.

**Ràng buộc cài đặt.** Trong `ch1.py` **không** dùng `@`, `np.dot`, `np.matmul`, `np.linalg.*`, `np.einsum`. NumPy chỉ để lưu mảng và kiểm tra kiểu/hữu hạn. Một test tĩnh (AST) kiểm tra ràng buộc này.

**Dung sai (tolerance).**
- Hàm nhận dạng dạng ma trận: `tol=None` ⇒ `tol = 1e-9 · max(1, max|aᵢⱼ|)`; phần tử "bằng 0" nếu `|a| ≤ tol`.
- `row_echelon_form`, `rank`, `inverse_gj`, `solve_gj`: `tol=None` ⇒ `tol = 1e-12 · max|aᵢⱼ|` (ngưỡng **tương đối**, bất biến khi nhân cả ma trận với hằng số). Pivot có `|p| ≤ tol` bị coi là 0.
- `det_gauss`: mặc định `tol = 0.0` (chỉ coi pivot bằng đúng 0 là 0; định thức là hàm liên tục nên không cần ngưỡng).
- `inverse_adj`: coi `det = 0` nếu `|det| ≤ 1e-12 · (max|aᵢⱼ|)ⁿ`.

## 2. Phép toán ma trận (Mục A)

### 2.1 `transpose(A)`
- **Công thức:** `Aᵀ = (bᵢⱼ)`, `bᵢⱼ = aⱼᵢ`. A cỡ m×n ⇒ Aᵀ cỡ n×m.
- **Vào/ra:** A (m×n) → ndarray (n×m), giữ nguyên dtype.
- **Thuật toán:** hai vòng lặp, đổi chỉ số. O(mn).
- **Biên:** ma trận 1×1; vector hàng/cột (1×n, m×1); ma trận chữ nhật.
- **Oracle:** `A.T`; tính chất `(Aᵀ)ᵀ = A`; `(AB)ᵀ = BᵀAᵀ`.

### 2.2 `conjugate_transpose(A)`
- **Công thức:** `Aᴴ = (b̄ᵢⱼ)`, `bᵢⱼ = conj(aⱼᵢ)`.
- **Biên:** ma trận thực ⇒ trùng `transpose`.
- **Oracle:** `A.conj().T`.

### 2.3 `add(A, B)`
- **Công thức:** `cᵢⱼ = aᵢⱼ + bᵢⱼ`; yêu cầu A, B cùng cỡ.
- **Lỗi:** khác cỡ ⇒ `ValueError`.
- **Oracle:** `A + B`; giao hoán `A+B = B+A`.

### 2.4 `multiply(A, B)`
- **Công thức:** `cᵢⱼ = Σₖ₌₁ᵖ aᵢₖ·bₖⱼ`, A cỡ m×p, B cỡ p×n ⇒ C cỡ m×n.
- **Thuật toán:** ba vòng lặp lồng nhau (i, j, k), cộng dồn. O(m·p·n).
- **Lỗi:** số cột A ≠ số hàng B ⇒ `ValueError` (thông báo nêu cả hai cỡ).
- **Biên:** nhân với ma trận đơn vị, ma trận 0, vector cột, `AB ≠ BA`, số nguyên lớn (tràn int64 ⇒ `OverflowError` kèm gợi ý đổi sang float).
- **Oracle:** `A @ B` (chỉ trong test); tính chất kết hợp `(AB)C = A(BC)`.

### 2.5 `matrix_power(A, k)`
- **Công thức:** `A⁰ = I`, `Aᵏ = A·A·…·A` (k thừa số).
- **Thuật toán:** bình phương liên tiếp (binary exponentiation), O(n³ log k) thay vì O(n³ k).
- **Đầu vào:** A vuông; k số nguyên ≥ 0.
- **Lỗi:** A không vuông, k âm (gợi ý dùng `inverse_gj`), k không nguyên (kể cả `float`, `bool`).
- **Biên:** k = 0 (ra I, kể cả khi A = 0: quy ước `0⁰ = I`), k = 1, A đường chéo.
- **Oracle:** `np.linalg.matrix_power`; với A đường chéo: `diag(dᵢᵏ)`.

## 3. Nhận dạng dạng ma trận (Mục B)

Mọi hàm trả `bool`, nhận `tol` (xem §1). Với ma trận **không vuông**, các hàm tam giác/chéo/đối xứng/Hermitian trả `False` (theo bài giảng các dạng này định nghĩa cho ma trận vuông).

| Hàm | Điều kiện |
|---|---|
| `is_row_echelon` | (a) hàng toàn 0 (nếu có) nằm dưới mọi hàng khác 0; (b) phần tử khác 0 đầu tiên của hàng trên nằm **chặt về bên trái** cột chứa phần tử khác 0 đầu tiên của hàng dưới. Cho phép ma trận chữ nhật; ma trận 0 là bậc thang. |
| `is_upper_triangular` | vuông và `aᵢⱼ = 0` ∀ i > j |
| `is_lower_triangular` | vuông và `aᵢⱼ = 0` ∀ i < j |
| `is_diagonal` | vừa tam giác trên vừa tam giác dưới |
| `is_identity` | chéo và `aᵢᵢ = 1` |
| `is_symmetric` | vuông và `A = Aᵀ` (|aᵢⱼ − aⱼᵢ| ≤ tol) |
| `is_hermitian` | vuông và `A = Aᴴ` (|aᵢⱼ − conj(aⱼᵢ)| ≤ tol, gồm cả đường chéo ⇒ đường chéo thực) |

- **Quan hệ để kiểm thử:** chéo ⇒ đối xứng; thực đối xứng ⇒ Hermitian; Hermitian có phần ảo ≠ 0 thì không đối xứng; ma trận đơn vị thỏa mọi dạng.
- **Oracle:** tự dựng ma trận đúng dạng bằng `np.triu`, `np.tril`, `np.diag`, `B + B.T`, `B + B.conj().T` rồi kiểm; thêm nhiễu 1e-12 (phải vẫn nhận) và nhiễu 1e-3 (phải loại).

## 4. Định thức (Mục C)

### 4.1 `minor_matrix(A, i, j)` và `cofactor(A, i, j)`
- **Công thức:** `Mᵢⱼ` = ma trận con bỏ hàng i, cột j; phần bù đại số `Aᵢⱼ = (−1)^{i+j}·det(Mᵢⱼ)`.
- **Lỗi:** A không vuông, chỉ số ngoài phạm vi, A cỡ 1×1 (`minor_matrix`: không có ma trận con 0×0).

### 4.2 `det_laplace(A, axis="row", index=0)`
- **Công thức:** khai triển theo hàng i: `det A = Σⱼ aᵢⱼ·Aᵢⱼ` (1.2); theo cột j: `det A = Σᵢ aᵢⱼ·Aᵢⱼ` (1.2b).
- **Trường hợp cơ sở:** 1×1: `det = a₁₁`; 2×2: `det = a₁₁a₂₂ − a₁₂a₂₁`.
- **Thuật toán:** đệ quy; mỗi cấp n gọi n định thức con cấp n−1.
- **Độ phức tạp:** `T(n) = n·T(n−1) + O(n²)` ⇒ **O(n!)** (số phép nhân ≈ n!). Bỏ qua `aᵢⱼ = 0` chỉ giảm chi phí trên ma trận thưa, **không** đổi bậc ở trường hợp xấu nhất.
- **Biên:** n = 1, 2; hàng/cột chứa nhiều số 0; ma trận phức.
- **Oracle:** `np.linalg.det`; khai triển theo các hàng/cột khác nhau phải cùng kết quả.

### 4.3 `det_gauss(A, tol=0.0, pivoting="partial")`
- **Công thức:** đưa A về tam giác trên U bằng phép biến đổi "hàng j ← hàng j − λ·hàng i" (không đổi định thức) và đổi chỗ hai hàng (đổi dấu): `det A = (−1)^s · Πᵢ uᵢᵢ`, s = số lần đổi hàng.
- **Chọn pivot:** `"partial"`: phần tử có |giá trị| lớn nhất trong cột (từ hàng đang xét trở xuống) – giảm sai số làm tròn; `"first_nonzero"`: phần tử khác 0 đầu tiên (để minh họa cách kém ổn định).
- **Pivot = 0:** nếu cả cột (từ hàng đang xét trở xuống) bằng 0 ⇒ trả `0.0` ngay; nếu chỉ pivot hiện tại bằng 0 ⇒ đổi hàng và đảo dấu.
- **Độ phức tạp:** ~ (2/3)n³ phép toán ⇒ **O(n³)**.
- **Biên:** hàng 0 / cột 0, ma trận suy biến, `[[0,1],[1,0]]` (det = −1), ma trận đã tam giác.
- **Oracle:** `np.linalg.det`; `det(AB) = det A·det B`; `det Aᵀ = det A`; đổi 2 hàng ⇒ đổi dấu; nhân 1 hàng với c ⇒ nhân det với c.

### 4.4 Đo thời gian (`examples/benchmark_determinant.py`)
- Với n = 2…9 (Laplace) và n lên tới 100 (Gauss): lấy **trung vị** của nhiều lần đo bằng `time.perf_counter`; ma trận ngẫu nhiên với hạt giống cố định.
- Xuất bảng (CSV + Markdown) và biểu đồ (thang log) vào `docs/`. Mọi số liệu trong tài liệu phải đến từ lần chạy thực tế.

## 5. Hạng ma trận (Mục D)

### 5.1 `row_echelon_form(A, tol=None, pivoting="partial", steps=None) -> (U, pivot_columns, n_swaps)`
- **Cơ sở:** biến đổi sơ cấp theo hàng (đổi chỗ, nhân hàng với λ ≠ 0, cộng bội của hàng này vào hàng khác) không đổi hạng.
- **Thuật toán:** duyệt cột c = 0…n−1 với hàng đích r: chọn pivot trong cột c từ hàng r trở xuống; nếu toàn ≤ tol thì bỏ qua cột (và gán các phần tử đó = 0); ngược lại đổi hàng, khử các phần tử bên dưới, r += 1. Dừng khi hết hàng/cột. Hoạt động cho ma trận **chữ nhật**.
- **Đầu ra:** `U` (dạng bậc thang, các phần tử dưới bậc thang bằng đúng 0), danh sách cột pivot, số lần đổi hàng. `steps` (list tùy chọn) nhận mô tả từng phép biến đổi bằng tiếng Việt để trình bày bài tập.

### 5.2 `rank(A, tol=None, pivoting="partial") -> int`
- **Công thức:** `rank A = số pivot = số hàng khác 0 của dạng bậc thang`. Luôn `0 ≤ rank A ≤ min(m, n)`.
- **Biên:** ma trận 0 ⇒ 0; hạng đầy đủ; thiếu hạng; ma trận ngang/dọc; `rank A = rank Aᵀ`.
- **Oracle:** `np.linalg.matrix_rank`; `rank(AB) ≤ min(rank A, rank B)`; ma trận dựng sẵn hạng r bằng tích `U(m×r)·V(r×n)`.

## 6. Nghịch đảo (Mục E)

### 6.1 `inverse_gj(A, tol=None, pivoting="partial")`
- **Công thức:** biến đổi `(A | I) → (I | A⁻¹)` bằng phép biến đổi hàng sơ cấp.
- **Thuật toán:** với mỗi cột c: chọn pivot (|max| trong cột c từ hàng c trở xuống); `|p| ≤ tol` ⇒ `SingularMatrixError`; đổi hàng; chia hàng pivot cho p; khử cột c ở **mọi** hàng khác (cả trên và dưới). O(n³).
- **Lỗi:** không vuông ⇒ `ValueError`; suy biến ⇒ `SingularMatrixError`. **Không** bao giờ trả kết quả sai.
- **Biên:** 1×1; phải đổi hàng (`[[0,1],[1,0]]`); ma trận phức; gần suy biến.
- **Oracle:** `np.linalg.inv`; `A·A⁻¹ ≈ I`.

### 6.2 `cofactor_matrix(A)`, `adjugate(A)`, `inverse_adj(A, method="gauss")`
- **Công thức:** `adj(A) = (Aᵢⱼ)ᵀ` (chuyển vị ma trận phần bù đại số); `A⁻¹ = adj(A)/det(A)` khi `det A ≠ 0`.
- **Thuật toán:** n² định thức con cấp n−1 (tính bằng `det_gauss` hoặc `det_laplace` tùy `method`) ⇒ O(n⁵) với Gauss.
- **Lỗi:** như `inverse_gj`; khi `|det| ≤ ngưỡng` ⇒ `SingularMatrixError` nêu giá trị det.
- **Biên:** 1×1 (`A⁻¹ = 1/a`, `adj = [[1]]`), 2×2.
- **Oracle:** `np.linalg.inv`; `A·adj(A) = det(A)·I`; hai phương pháp phải cho cùng kết quả.

### 6.3 `inverse_residual(A, A_inv)`
- Trả `max|A·A_inv − I|` (dùng `multiply` tự cài) để kiểm chứng.

### 6.4 `solve_gj(A, b)` và `classify_linear_system(A, b)`
- `solve_gj`: giải `Ax = b` (A vuông, b là vector hoặc ma trận n×k) bằng khử Gauss–Jordan trên `(A | b)`; suy biến ⇒ `SingularMatrixError`. Dùng cho phương trình chuẩn của hồi quy.
- `classify_linear_system`: theo định lý Kronecker–Capelli: `rank A < rank (A|b)` ⇒ vô nghiệm; `rank A = rank (A|b) = số ẩn` ⇒ nghiệm duy nhất; `rank A = rank (A|b) < số ẩn` ⇒ vô số nghiệm. Trả `LinearSystemInfo(status, rank_A, rank_Ab, n_unknowns)`.
- **Oracle:** `np.linalg.solve`, `np.linalg.lstsq`, `np.linalg.matrix_rank`.

## 7. Bài tập (Mục 4 của đề)

| Bài | Nội dung | Oracle đối chiếu |
|---|---|---|
| Mẫu 1 | A = [[1,2,−1],[1,2,1],[2,3,0]]: det = 2 (tính tay: khai triển hàng 1), A⁻¹ bằng GJ và adj/det | `np.linalg.inv`; tính tay adj(A) |
| Mẫu 2 | Hạng ma trận 3×5, in từng bước biến đổi | `np.linalg.matrix_rank`; tính tay |
| Mẫu 3 | A(m) = [[1,1,m],[1,m,1],[m,1,1]]: `det = −(m−1)²(m+2)`, khả nghịch ⇔ m ≠ 1 và m ≠ −2. Hệ số đa thức tìm bằng nội suy qua `det_laplace` + `solve_gj` | `np.roots`; công thức tính tay |
| Mẫu 4 | (X − A)Aᵀ = B ⇒ X = B(Aᵀ)⁻¹ + A (cần det A ≠ 0) | thay lại vào phương trình; `np.linalg.inv` |
| Mẫu 5 | Aᵏ của ma trận đường chéo = diag(dᵢᵏ) | công thức, `np.linalg.matrix_power` |
| Tự đặt – cơ bản | Ma trận 4×4 có tham số m: tìm m để suy biến, phân loại hệ `A(m)x = b` (duy nhất / vô nghiệm / vô số nghiệm) | `np.linalg.det`, `np.linalg.matrix_rank` |
| Tự đặt – ML | Hồi quy tuyến tính: `(XᵀX)w = Xᵀy` bằng `solve_gj`, dự đoán, đối chiếu `np.linalg.lstsq`, phân tích sai số và số điều kiện | `np.linalg.lstsq` |

## 8. Tiêu chí hoàn thành (Definition of Done)

1. Toàn bộ hàm ở §2–§6 có type hint, docstring, kiểm tra đầu vào; không có TODO/hardcode.
2. `pytest` chạy **một lệnh** và toàn bộ test PASS; test dùng oracle độc lập (NumPy hoặc tính tay), không dùng hàm đang kiểm tra để sinh đáp án.
3. Sai số đối chiếu: `allclose` với `rtol ≈ 1e-9` cho ma trận điều kiện tốt; riêng ma trận ngẫu nhiên lớn so sánh theo sai số tương đối.
4. Test tĩnh xác nhận `ch1.py` không dùng `@`, `np.dot`, `np.linalg`.
5. Bảng và biểu đồ so sánh thời gian được tạo từ lần chạy thật.
6. Có `README.md`, `analysis.md`, `prompts.md`, `PROMPT_LOG.md`, `docs/results.md`, `requirements.txt`, `.gitignore`.
7. Người làm giải thích được (vấn đáp): vì sao Laplace là O(n!), vì sao chọn pivot lớn nhất, vì sao `adj/det` không dùng cho n lớn.
