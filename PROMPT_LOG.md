# PROMPT_LOG.md — Nhật ký Prompt, Kiểm chứng & Gỡ lỗi Toàn Dự Án

- **Học phần:** Phương pháp Toán cho Máy học (Python với Vibe Coding)
- **Kho mã nguồn:** `hoimq792737-lgbt/Python_PPTTMH`
- **Cập nhật lần cuối:** 2026-12-13

---

## 0. Khai báo Công cụ AI, Tỷ lệ Đóng góp Nhóm & Nguyên tắc Trung thực (Mục 2)

### 0.1. Công cụ AI và phiên bản đã sử dụng
| Phạm vi | Công cụ AI & Phiên bản | Vai trò sử dụng |
|---|---|---|
| **Phần A (`flow/`) & Pilot** | Google Antigravity Agent (Python 3.12.16) | Thiết kế quy trình 9 bước, bộ quy tắc, pilot Welford/matmul & sơ đồ `flow.png` |
| **Chương 1 (`ch1_linear_algebra`)** | Claude (`claude-sonnet-5-5`, Claude Code cloud, 2026-12-04) | Sinh thư viện `mlmath.ch1`, 263 unit tests, 4 ví dụ & benchmark |
| **Chương 2 (`ch2_vector_spaces`)** | Trợ lý AI tạo sinh (bản gốc `Cthuc*.py`) + Google Antigravity Agent (rà soát, sửa lỗi & chuẩn hóa 2026-12-08→13) | Cài đặt 17 công thức, sửa lỗi Matplotlib 3.11 & Cholesky, thí nghiệm CGS vs MGS |
| **Chương 3 (`ch3_matrix_calculus`)** | Trợ lý AI tạo sinh (các script SymPy gốc) + Google Antigravity Agent (chuẩn hóa `matrix_calculus.py` & tests) | Bảng 10 công thức đạo hàm, sai phân tiến/trung tâm, Taylor 2D, 2 bài tự đặt |
| **Chương 4 (`ch4_probability`)** | Google Antigravity Agent (Gemini 4 Carbon High) | Gia sư tự học, sinh 8 module xác suất không dùng hàm tắt, 4 biểu đồ & 13 test suites |
| **Chương 5 (`ch5_optimization`)** | Trợ lý AI tạo sinh (bản gốc `code1..3.py`) + Claude (phiên rà soát & vá 5 lỗi thực tế) | Kiểm tra lồi, LP/QP, GD/Newton, Lagrange, Logistic L2 & 27 tests |
| **Chương 6 (`ch6_estimation`)** | Google Antigravity Agent (Gemini 4 Carbon High) | Tái tạo nền tảng Ch.1–5, phân vị tự cài, CI, OLS, MLE, MAP, GGC & 8 test suites |
| **Tích hợp (`integration/`, `solvers/`, `app.py`)** | Google Antigravity Agent (2026-12-08 → 2026-12-13) | Mini-pipeline C1 nối Ch.1→Ch.6, hợp nhất `solvers/` & `app.py` (34 dạng bài), `reflection.pdf` |

### 0.2. Bảng tỷ lệ % đóng góp của các thành viên trong nhóm *(Mục 2 — nhóm điền họ tên, MSSV & % thực tế tổng = 100% trước khi nộp)*
| STT | Thành viên | MSSV | Phần công việc phụ trách | Công cụ AI sử dụng | Tỷ lệ đóng góp |
|:---:|---|---|---|---|:---:|
| 1 | ................................ | ................ | `chapters/ch4_probability/` và `chapters/ch6_estimation/` | ................................ | ......% |
| 2 | ................................ | ................ | `README.md`, `chapters/ch1_linear_algebra/` và `integration/` | ................................ | ......% |
| 3 | ................................ | ................ | `flow/prompt_templates.md`, `chapters/ch3_matrix_calculus/` và `reflection.pdf` | ................................ | ......% |
| 4 | ................................ | ................ | `flow/flow.png`, `chapters/ch2_vector_spaces/` và `PROMPT_LOG.md` | ................................ | ......% |
| 5 | ................................ | ................ | `flow/checklist.md`, `chapters/ch5_optimization/` và `flow/risks.md` | ................................ | ......% |
| | **Tổng cộng** | | | | **100%** |

> **Nguyên tắc trung thực:** Mọi mục ghi nhận dưới đây đều theo **khung 8 trường của Phụ lục 9.1**. Những phần mã ban đầu ở Chương 2 và Chương 3 chưa lưu lịch sử hội thoại thô được đánh dấu minh bạch là `[ĐẶC TẢ TÁI LẬP TỪ MÃ NGUỒN]`; toàn bộ các mục lỗi & gỡ lỗi (`-R*`, `-DEBUG`) đều là **lỗi có thật phát hiện khi chạy kiểm thử thực tế**.

---

## 1. Phần A — Pilot Run (`flow/pilot_demo.py`)

### [Pilot-01] Lỗi triệt tiêu chữ số có nghĩa (Catastrophic Cancellation) trong công thức phương sai 1-pass ngây thơ
- **Mục tiêu:** Cài đặt hàm tính trung bình và phương sai mẫu từ mảng NumPy 1D không dùng `np.mean`/`np.var`, vượt qua bài test bất biến tịnh tiến $10^9 + [1, 2, 3, 4, 5]$.
- **Prompt:** *"Cài đặt hàm tính trung bình và phương sai mẫu 1-pass không dùng `np.mean`/`np.var` theo `flow/RULES.md`, kiểm thử với đáp án tính tay và dữ liệu dịch hằng số $10^9 + [1, 2, 3, 4, 5]$."*
- **Kết quả AI:** Bản đầu dùng công thức $\operatorname{Var}(x) = (\sum x_i^2 - n\bar{x}^2)/(n - \text{ddof})$ (`mean_variance_naive_two_sum`).
- **Kiểm chứng:** Chạy `test_pilot_welford_beats_naive_on_shifted_data` trên $10^9 + [1..5]$ (đáp án đúng $= 2.5$) → **SAI**, sai lệch $> 1.0$.
- **Nguyên nhân:** Với $x_i \approx 10^9$, $x_i^2 \approx 10^{18}$ vượt độ chính xác nguyên của `float64` ($2^{53} \approx 9 \times 10^{15}$), phép trừ hai số lớn gần bằng nhau gây triệt tiêu chữ số có nghĩa.
- **Prompt sửa lỗi:** *"Thay công thức $\sum x_i^2 - n\bar{x}^2$ bằng thuật toán Welford 1-pass chỉ tích lũy độ lệch nhỏ $\delta = x_k - \bar{x}_{k-1}$, thêm kiểm tra `np.isfinite` và giữ bản ngây thơ để làm test đối chứng."*
- **Kết quả cuối:** ĐÚNG — `mean_variance_welford` trả chính xác `2.5` (sai số `< 1e-10`), `flow/test_pilot.py` đạt **4/4 PASS**.
- **Bài học:** Luôn đưa test bất biến tịnh tiến / miền cực trị vào Oracle trước khi sinh mã.

---

## 2. Chương 1 — Ma trận và Định thức (`chapters/ch1_linear_algebra/`)

*(Chi tiết đầy đủ xem thêm tại [`chapters/ch1_linear_algebra/PROMPT_LOG.md`](chapters/ch1_linear_algebra/PROMPT_LOG.md) và [`prompts.md`](chapters/ch1_linear_algebra/prompts.md).)*

### [Ch1-01] Giao toàn bộ đặc tả & ràng buộc thư viện Chương 1
- **Mục tiêu:** Xây dựng thư viện `mlmath.ch1` (28 hàm/lớp: phép toán ma trận, nhận dạng 7 dạng, Laplace $O(n!)$ & Gauss $O(n^3)$, REF & rank, Gauss–Jordan & `adj/det`, 4 ví dụ + benchmark).
- **Prompt:** *"HOÀN THÀNH BÀI TẬP LỚN CHƯƠNG 1 – MA TRẬN VÀ ĐỊNH THỨC theo quy trình 12 bước; cấm dùng `@`, `np.dot`, `np.matmul`, `np.linalg.*`, `np.einsum` trong `ch1.py` (kiểm bằng AST static test); viết `spec.md` trước mã và chỉ báo PASS sau khi chạy."*
- **Kết quả AI:** Hoàn thiện `ch1.py`, 6 file test (263 test), 4 file ví dụ và báo cáo benchmark (`n = 9`: Laplace chậm hơn Gauss `~8,626×`).
- **Kiểm chứng:** `pytest` đạt **263/263 PASS**; kiểm thử đột biến 5 lỗi cố ý → cả 5 bị test bắt.
- **Nguyên nhân:** Không có lỗi ở mục tổng thể (các lỗi phát sinh chi tiết ở `[Ch1-02]`–`[Ch1-05]`).
- **Prompt sửa lỗi:** Không cần.
- **Kết quả cuối:** ĐÚNG — 263/263 PASS.
- **Bài học:** Ràng buộc cứng bằng AST test và yêu cầu *"chỉ báo PASS sau khi chạy"* ngăn AI dùng hàm tắt hoặc báo cáo ảo.

### [Ch1-02] AI viết test với kỳ vọng sai về tác động của ngưỡng `tol` lên pivot nhỏ (`1e-20`)
- **Mục tiêu:** Viết test chứng minh `pivoting="first_nonzero"` sai số lớn trên hệ `[[1e-20, 1], [1, 1]]x = [1, 2]` so với `partial`.
- **Prompt:** *(Nằm trong phiên `[Ch1-01]` sinh bộ test kiểm chứng ổn định số học).*
- **Kết quả AI:** Test khẳng định `assert not np.allclose(x_first, exact)` với `tol` mặc định.
- **Kiểm chứng:** Chạy `pytest` → **SAI (`1 failed`)**: `x_first` lại ra đúng `[1., 1.]`.
- **Nguyên nhân:** Ngưỡng tương đối mặc định `tol = 1e-12 * max|a|` đã coi `1e-20` là `0`, nên `first_nonzero` tự động đổi hàng bỏ qua pivot xấu.
- **Prompt sửa lỗi:** *(AI tự điều tra nguyên nhân trong phiên chạy test và truyền tường minh `tol=0.0` cho thí nghiệm minh họa).*
- **Kết quả cuối:** ĐÚNG — với `tol=0.0`, `first_nonzero` trả `[0., 1.]` (sai), `partial` trả `[1., 1.]` (đúng); **263/263 PASS**.
- **Bài học:** Không bao giờ tin test AI viết nếu chưa chạy thực tế; phải xét tác động của tham số mặc định `tol`.

### [Ch1-03] AI chọn ma trận 4×4 tham số $m$ mà định thức không phụ thuộc $m$
- **Mục tiêu:** Thiết kế bài tự đặt cơ bản: ma trận $A(m)$ cỡ 4×4 có $\det A(m)$ phụ thuộc tham số $m$.
- **Prompt:** *"Tạo bài tự đặt cơ bản với ma trận 4×4 chứa tham số $m$, biện luận khả nghịch và hệ tuyến tính theo 3 trường hợp."*
- **Kết quả AI:** Hai ma trận đầu tiên AI đề xuất đều đặt $m$ ở ô có phần bù đại số bằng `0`.
- **Kiểm chứng:** Chạy `det_laplace` tại $m = 0, 1, 2$ đều cho cùng kết quả `−4` → **SAI yêu cầu bài toán**.
- **Nguyên nhân:** $\det A(m) = C_{ij}\cdot m + \text{const}$; khi $C_{ij} = 0$, $m$ bị triệt tiêu hoàn toàn do AI không kiểm tra số trước khi đề xuất.
- **Prompt sửa lỗi:** *(Tự kiểm tra bằng số và đổi sang ma trận mới có $\det A(m) = 2m - 8$).*
- **Kết quả cuối:** ĐÚNG — $\det A(m) = 2m - 8$ khớp tính tay & NumPy, phân loại đủ 3 trường hợp ($m=3$ duy nhất; $m=4$ vô nghiệm & vô số nghiệm).
- **Bài học:** Luôn chạy kiểm tra bằng số trước khi chốt đề tự đặt.

---

## 3. Chương 2 — Không gian Vector, Ánh xạ Tuyến tính & Chéo hóa (`chapters/ch2_vector_spaces/`)

*(Chi tiết xem thêm tại [`chapters/ch2_vector_spaces/prompts.md`](chapters/ch2_vector_spaces/prompts.md).)*

### [Ch2-01] `[ĐẶC TẢ TÁI LẬP TỪ MÃ NGUỒN]` Hệ thống giải 17 công thức (`Cthuc.py`, `Cthucp.py`, `Cthucpp.py`)
- **Mục tiêu:** Cài đặt trọn vẹn 7 nhóm yêu cầu Chương 2 (ĐLTT/hạng/cơ sở, chuẩn & hình cầu $\ell_p$, đổi cơ sở $P(B\to S)$, Gram–Schmidt, ánh xạ tuyến tính $\operatorname{Im}/\operatorname{Ker}/P^{-1}AP$, Faddeev–LeVerrier + $N_\lambda$ + Jacobi & $A^k$, Sylvester + Cholesky thực/Hermitian) + 2 bài tự đặt ($P_2[x]$ và PCA từ đầu).
- **Prompt:** *(Nhóm chưa lưu bản ghi thô ban đầu; xem đặc tả tái lập chi tiết tại `chapters/ch2_vector_spaces/prompts.md` Mục 1).*
- **Kết quả AI:** Sinh 3 module lõi + giao diện `examples/Solve.py` + `tests/Test.py`.
- **Kiểm chứng:** Đối chiếu `np.linalg.qr`, `eigh`, `cholesky`, `scipy.linalg.null_space`, `sklearn.PCA` → đạt yêu cầu toán học, lộ 2 lỗi ở `[Ch2-R1]` và `[Ch2-R2]`.
- **Nguyên nhân / Prompt sửa lỗi / Kết quả cuối:** Xem chi tiết 2 mục gỡ lỗi bên dưới; sau chuẩn hóa đạt **16/16 PASS**.
- **Bài học:** Bắt buộc lưu lại prompt gốc ngay trong quá trình làm bài và khóa quy ước xếp vector theo **cột**.

### [Ch2-R1] Lỗi API Matplotlib ≥ 3.10 trong `plot_unit_balls_r2` (`src/Cthucpp.py`)
- **Mục tiêu:** Vẽ đường đồng mức hình cầu đơn vị $\|x\|_p = 1$ trong $\mathbb{R}^2$ với chú thích từng chuẩn.
- **Prompt:** *"Tích hợp Chương 2 vào `solvers/` & `app.py` và chạy kiểm thử tự động `plot_unit_balls_r2` xuất ảnh PNG."*
- **Kết quả AI (mã gốc):** Dùng `cs.collections[0].set_label(label)`.
- **Kiểm chứng:** Chạy trên Matplotlib `3.11.2` → **SAI**, ném `AttributeError: 'QuadContourSet' object has no attribute 'collections'`.
- **Nguyên nhân:** API `.collections` bị loại bỏ từ Matplotlib 3.10; hàm vẽ chưa từng có test tự động trên môi trường mới.
- **Prompt sửa lỗi:** *"Thay `cs.collections[0]` bằng danh sách proxy `matplotlib.lines.Line2D` cho `plt.legend(handles=...)` và viết unit test xuất PNG qua backend `Agg`."*
- **Kết quả cuối:** ĐÚNG — `test_plot_unit_balls_r2_saves_png` PASS sạch không cảnh báo.
- **Bài học:** Luôn có test tự động chạy thật cho cả các hàm trực quan hóa (dùng backend `Agg`).

### [Ch2-R2] Thiếu kiểm tra tính đối xứng trong `cholesky_decomposition` (`src/Cthuc.py`)
- **Mục tiêu:** Đảm bảo `cholesky_decomposition(A)` từ chối mọi ma trận không đối xứng khi gọi độc lập.
- **Prompt:** *"Đối chiếu Chương 2 với đề bài tập lớn và kiểm tra mọi tiền điều kiện, đề mẫu 2×2/3×3 và 3 câu hỏi phản biện."*
- **Kết quả AI (mã gốc):** `cholesky_decomposition` chỉ đọc phần tam giác dưới $j \le i$ mà không gọi `_is_symmetric(A)`, nên chấp nhận ma trận không đối xứng `[[4, 100], [1, 9]]` và trả $L$ thỏa $LL^T \ne A$.
- **Kiểm chứng:** Test biên `cholesky_decomposition([[4, 100], [1, 9]])` kỳ vọng `ValueError` → **SAI** trước khi vá.
- **Nguyên nhân:** Kiểm tra đối xứng chỉ đặt ở lớp bao ngoài `Chapter2SolverSystem.analyze`, bỏ sót trong hàm lõi.
- **Prompt sửa lỗi:** *"Thêm `_is_symmetric(A, tol)` ngay đầu `cholesky_decomposition`, bổ sung `gram_schmidt_modified` và `verify_linearity`, thêm 4 test kiểm chứng trực tiếp đề mẫu 3, 5 và 3 câu phản biện."*
- **Kết quả cuối:** ĐÚNG — **16/16 PASS**; đo thực nghiệm Hilbert $H_8$ xác nhận CGS mất trực giao `1.44e+00` vs MGS `7.64e-07`.
- **Bài học:** Mọi hàm toán học lõi phải tự kiểm tra tiền điều kiện của chính nó.

---

## 4. Chương 3 — Giải tích Ma trận (`chapters/ch3_matrix_calculus/`)

### [Ch3-01] `[ĐẶC TẢ TÁI LẬP TỪ MÃ NGUỒN]` Chuẩn hóa bộ Giải tích Ma trận & Bảng 10 công thức
- **Mục tiêu:** Gom các script SymPy gốc, dọn 2 file bản sao trùng byte và bổ sung đầy đủ đạo hàm số tiến/trung tâm, Jacobian $(m\times n)$, Hessian, bảng 10 công thức đạo hàm, Taylor 2D và 2 bài tự đặt.
- **Prompt:** *"Chuẩn hóa Chương 3 đủ `spec.md`, `src/`, `tests/`, `prompts.md`, `analysis.md` bám sát yêu cầu Chương 3 (sai phân tiến/trung tâm, bảng ≥ 8 công thức, quy tắc tích/chuỗi, Taylor 2D, 2 bài tự đặt)."*
- **Kết quả AI:** Tạo `src/matrix_calculus.py` và 6 test tự động đối chiếu SymPy & sai phân trung tâm.
- **Kiểm chứng:** Toàn bộ 10/10 công thức đạo hàm đạt sai số tương đối `< 8.3e-11`; gặp 1 lỗi ở test Taylor 2D (`[Ch3-R2]`).
- **Nguyên nhân / Sửa lỗi:** Xem `[Ch3-R2]` bên dưới.
- **Kết quả cuối:** ĐÚNG — **6/6 PASS** (`0.71s`).
- **Bài học:** Khóa quy ước bố trí đạo hàm $(m \times n)$ ngay đầu module và kiểm tra bằng ánh xạ không vuông $f: \mathbb{R}^3 \to \mathbb{R}^3$, $g: \mathbb{R}^3 \to \mathbb{R}^2$.

### [Ch3-R2] Hướng thử $h = (a, a)$ trên hàm điều hòa làm Taylor bậc 1 và bậc 2 trùng sai số
- **Mục tiêu:** Kiểm chứng xấp xỉ Taylor bậc 2 ($O(h^3)$) tốt hơn hẳn bậc 1 ($O(h^2)$) cho $f(x,y) = e^x \cos y$ quanh $(0, 0)$.
- **Prompt:** *"Viết `test_taylor_2d_order1_and_order2_decay` kiểm chứng `err_order2 < err_order1` khi tiến gần tâm khai triển."*
- **Kết quả AI:** Chọn $h = (0.02, 0.02)$ tại $(0, 0)$ và `assert err_order2 < err_order1`.
- **Kiểm chứng:** Chạy `pytest` → **SAI (`1 failed`)**: `2.6934e-06 < 2.6934e-06` thất bại.
- **Nguyên nhân:** Tại $(0, 0)$, Hessian $H = \operatorname{diag}(1, -1)$ bất định (hàm điều hòa), nên trên đường chéo $h = (a, a)$ thì $\frac{1}{2} h^T H h = 0$ khiến đa thức bậc 1 và bậc 2 bằng nhau tuyệt đối.
- **Prompt sửa lỗi:** *"Đổi hướng dịch sang phương bất đối xứng $h = (0.2, 0.1)$ và $(0.02, 0.01)$ để $h^T H h \ne 0$."*
- **Kết quả cuối:** ĐÚNG — **6/6 PASS**, xác nhận đúng tốc độ giảm $O(h^2)$ và $O(h^3)$.
- **Bài học:** Khi kiểm thử hình học bậc hai, chú ý tránh các phương đẳng hướng ($h^T H h = 0$) của Hessian bất định.

---

## 5. Chương 4 — Tổ hợp và Xác suất (`chapters/ch4_probability/`)

*(Chi tiết đầy đủ 8 prompt & 4 lỗi xem tại [`chapters/ch4_probability/prompts.md`](chapters/ch4_probability/prompts.md).)*

### [Ch4-01] Xây dựng hệ thống 8 module xác suất tự cài không dùng thư viện tắt
- **Mục tiêu:** Cài đặt tổ hợp an toàn số học (Lanczos `log-gamma`), Bayes + Monte Carlo, 5 phân phối + sinh mẫu nghịch đảo, đặc trưng rời rạc, Markov/Chebyshev/LLN/CLT, vector 2D rời rạc, MVN (Cholesky + Box–Muller) và 2 bài tự đặt (bệnh hiếm Bayes tuần tự + `CategoricalNaiveBayes`).
- **Prompt:** *"Thiết kế lần lượt 8 module theo `spec_01`..`spec_08`, cấm dùng `math.factorial`, `math.comb`, `math.lgamma`, `math.erf`, `scipy.stats`, `sklearn.naive_bayes` trong `src/`; đối chiếu `scipy.stats` và `sklearn` trong `tests/`."*
- **Kết quả AI:** Sinh 8 module lõi + 4 biểu đồ + 13 bộ kiểm thử tự động; `CategoricalNaiveBayes` khớp `sklearn` sai số `0.00e+00`.
- **Kiểm chứng:** `pytest` đạt **13/13 PASS** (sau khi xử lý 4 lỗi số học ở `[Ch4-DEBUG]`).
- **Nguyên nhân / Sửa lỗi:** Xem `[Ch4-DEBUG]` bên dưới.
- **Kết quả cuối:** ĐÚNG — 13/13 PASS.
- **Bài học:** Tính tổ hợp và hợp lý trong không gian log (`log-gamma`, `log-sum-exp`) loại bỏ hoàn toàn tràn số ở $n$ lớn.

### [Ch4-DEBUG] Catastrophic Cancellation của chuỗi Maclaurin `erf(z)` khi $|z| > 3.5$ & biên $p \in \{0, 1\}$
- **Mục tiêu:** Tự cài `erf_approx(z)` đạt sai số `< 1e-13` trên toàn trục thực để tính CDF phân phối chuẩn không dùng `math.erf`.
- **Prompt:** *"Tự cài hàm `erf_approx(z)` không dùng `math.erf` hay `scipy.special.erf` và kiểm chứng với `scipy.special.erf` trên $[-6, 6]$."*
- **Kết quả AI:** Bản đầu dùng khai triển chuỗi Maclaurin đan dấu cho mọi $z$.
- **Kiểm chứng:** Khi $|z| > 3.5$ sai số bùng nổ mạnh so với `scipy.special.erf`; đồng thời tại biên $p \in \{0, 1\}$ của Nhị thức biểu thức `0 * (-inf)` sinh `NaN` → **SAI**.
- **Nguyên nhân:** Chuỗi Maclaurin đan dấu của `erf(z)` có số hạng trung gian rất lớn tại $|z| > 3.5$ gây triệt tiêu chữ số có nghĩa; tính log-space ở biên `p=0/1` chưa tách trường hợp `0*log(0)=0`.
- **Prompt sửa lỗi:** *"Chia miền tính `erf_approx`: dùng chuỗi lũy thừa cho $|z| \le 3.5$ và phân số liên tục Legendre cho $\operatorname{erfc}(|z|)$ khi $|z| > 3.5$; tách biên `p=0`, `p=1`, chặn `bool` và dùng `1 - U` cho phân phối Mũ."*
- **Kết quả cuối:** ĐÚNG — sai số `erf_approx` `< 1e-14` trên toàn trục thực, **13/13 PASS**.
- **Bài học:** Không bao giờ dùng một khai triển chuỗi lũy thừa duy nhất trên toàn miền vô hạn cho hàm đặc biệt.

---

## 6. Chương 5 — Các bài toán Tối ưu (`chapters/ch5_optimization/`)

*(Chi tiết xem thêm tại [`chapters/ch5_optimization/prompts.md`](chapters/ch5_optimization/prompts.md) và [`PROMPT_LOG.md`](chapters/ch5_optimization/PROMPT_LOG.md).)*

### [Ch5-R1] Gradient Descent + Backtracking + Momentum dừng sớm ("hội tụ giả")
- **Mục tiêu:** So sánh GD (cố định / giảm dần / backtracking + momentum) với Newton trên hàm lồi $(x-2)^2 + 2(y+1)^2$.
- **Prompt:** *"đây là nội dung phần bài làm chương 5 của mình, hãy kiểm tra và coi thử coi có bị sai ở đâu không, thiếu ở phần nào và phải bổ sung những gì"*
- **Kết quả AI (bản gốc):** Dùng điều kiện dừng theo độ dài bước $\|x_{\text{new}} - x\| < \text{tol}$ và backtracking không chuẩn Armijo.
- **Kiểm chứng:** Chạy với `lr=0.2, momentum=0.9, backtracking=True` → **SAI**: dừng sau 3 vòng tại $x = (2, -1.68)$, $f = 0.92$ (nghiệm đúng $(2, -1)$, $f = 0$).
- **Nguyên nhân:** Khi hướng momentum không còn là hướng giảm, backtracking thu nhỏ $\alpha \to 10^{-10}$ làm bước di chuyển nhỏ hơn `tol` dù gradient còn rất lớn.
- **Prompt sửa lỗi:** *"chỉ sửa lỗi thôi ko nhất thiết phải sửa hết thành 1 bài mới đâu"* (chốt sửa tiêu chí dừng theo $\|\nabla f\| < \text{tol}$, Armijo chuẩn, reset vận tốc khi $g \cdot v \le 0$, thêm `converged` & `grad_norm`).
- **Kết quả cuối:** ĐÚNG — `test_gd_backtracking_does_not_stop_early` PASS, đạt đúng $(2, -1)$.
- **Bài học:** Không bao giờ dùng $\|x_{k+1} - x_k\|$ làm tiêu chí dừng tối ưu; luôn kiểm tra $\|\nabla f(x_k)\|$.

### [Ch5-R2] Kiểm tra Hessian tại 1 điểm kết luận sai cho hàm không lồi & Oracle `SLSQP` tự sai trên Lagrange
- **Mục tiêu:** Kiểm tra tính lồi bằng Hessian trên $\ge 6$ hàm và kiểm chứng nhân tử Lagrange ($c \ne 0$).
- **Prompt:** *(Cùng phiên rà soát Chương 5 và kiểm chéo kết quả bằng Oracle `scipy.optimize.minimize`).*
- **Kết quả AI:** (1) Mã gốc chỉ tính Hessian tại 1 điểm khiến `sin(x) + y²` bị kết luận nhầm là lồi; (2) Khi kiểm thử Lagrange ($c \ne 0$), `SLSQP` mặc định của SciPy trả `(-0.5, 1.5)` khác nghiệm giải tích `(-0.25, 1.25)`.
- **Kiểm chứng:** Quét nhiều điểm lộ trị riêng âm của `sin(x) + y²` tại $x = 0.5$ (**SAI**); kiểm điều kiện KKT giải tích cho Lagrange chứng minh code tự cài **ĐÚNG** còn `SLSQP` mặc định chưa hội tụ.
- **Nguyên nhân:** (1) Tính lồi là tính chất toàn miền, không thể kết luận từ 1 điểm; (2) `SLSQP` với dung sai mặc định dừng sớm trước khi đạt KKT.
- **Prompt sửa lỗi:** *"Thêm `convexity_hessian_scan` quét 200 điểm + báo trị riêng nhỏ nhất, thêm `check_feasibility` độc lập cho LP, tăng `max_iter` cho Logistic L2 và kiểm Lagrange trực tiếp bằng điều kiện KKT."*
- **Kết quả cuối:** ĐÚNG — **27/27 PASS**.
- **Bài học:** Ngay cả Oracle số (`scipy`) cũng có thể chưa hội tụ — luôn kiểm chéo bằng điều kiện tối ưu giải tích (KKT).

---

## 7. Chương 6 — Đặc trưng Mẫu & Các Phương pháp Ước lượng (`chapters/ch6_estimation/`)

*(Chi tiết xem thêm tại [`chapters/ch6_estimation/prompts.md`](chapters/ch6_estimation/prompts.md).)*

### [Ch6-DEBUG-1] Thiếu hệ số $1/\sqrt{2}$ trong `std_normal_cdf` làm lệch phân vị `normal_ppf`
- **Mục tiêu:** Tự cài `normal_ppf`, `student_t_ppf`, `chi2_ppf` không dùng `scipy.stats.*.ppf` để tính các khoảng tin cậy.
- **Prompt:** *"Tự cài bộ tính phân vị chuẩn, Student-$t$ và $\chi^2$ bằng xấp xỉ Acklam + Newton–Raphson, đối chiếu `scipy.stats` và kiểm chứng độ phủ trên $\ge 10,000$ mẫu."*
- **Kết quả AI (bản đầu):** Trong `std_normal_cdf(z)`, viết `abs(z)` thay vì `abs(z) / math.sqrt(2.0)` khi gọi `erf_approx`.
- **Kiểm chứng:** So sánh `normal_ppf(0.975)` với `scipy.stats.norm.ppf(0.975) = 1.959964` → **SAI**, Newton–Raphson kéo lệch nghiệm khỏi giá trị đúng.
- **Nguyên nhân:** Nhầm định nghĩa $\Phi(z) = \frac{1}{2}\big(1 + \operatorname{erf}(z/\sqrt{2})\big)$ thành $\operatorname{erf}(z)$.
- **Prompt sửa lỗi:** *"Sửa `az = abs(z) / math.sqrt(2.0)` trong `std_normal_cdf`, chuẩn hóa trung bình log-likelihood $(1/n)\ell(\theta)$ cho `mle_multivariate_normal` tránh tràn bước Armijo."*
- **Kết quả cuối:** ĐÚNG — sai số `normal_ppf` `< 1e-15`, toàn bộ Chương 6 đạt **8/8 test suites PASS**.
- **Bài học:** Một hằng số chuẩn hóa nhỏ ($1/\sqrt{2}$) bị quên sẽ phá vỡ toàn bộ bộ tính khoảng tin cậy; đối chiếu điểm với `scipy.stats` bắt lỗi ngay tức thì.

### [Ch6-DEBUG-2] Nhầm quy ước `ddof=1` vs `ddof=0` khi đối chiếu `GaussianGenerativeClassifier` với `sklearn` QDA
- **Mục tiêu:** Đối chiếu xác suất hậu nghiệm của `GaussianGenerativeClassifier` tự cài trên Iris với `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis`.
- **Prompt:** *"Gom toàn bộ các chương vào `solvers/runner.py` và đối chiếu `GaussianGenerativeClassifier` với `sklearn` QDA."*
- **Kết quả AI (lần chạy đầu):** Truyền `unbiased_cov=True` (`ddof=1`) khi gọi kiểm chứng trong `runner.py`.
- **Kiểm chứng:** Chạy `python3 -m solvers.runner` → **SAI ở mục 6B**: `|GGC vs QDA| = 7.49e-03 > 1e-6`.
- **Nguyên nhân:** `sklearn` QDA ước lượng hiệp phương sai theo công thức MLE chia $N_k$ (`ddof=0`, tức `unbiased_cov=False`), không phải chia $N_k - 1$.
- **Prompt sửa lỗi:** *"Đổi tham số khởi tạo sang `GaussianGenerativeClassifier(unbiased_cov=False)` cho đúng định nghĩa MLE và chạy lại `runner.py`."*
- **Kết quả cuối:** ĐÚNG — sai số giảm từ `7.49e-03` xuống **`2.78e-15`** (**12/12 PASS**).
- **Bài học:** Trước khi kết luận thuật toán sai khi lệch Oracle thư viện, luôn kiểm tra quy ước bậc tự do (`ddof=0` vs `ddof=1`).

---

## 8. Tích hợp Hệ thống (`solvers/`, `app.py`, `integration/`, Chuẩn hóa Nộp bài)

### [INT-01] Xung đột tên gói `mlmath` giữa Ch.1 và Ch.5 làm gãy chạy 1 lệnh `pytest` (A5)
- **Mục tiêu:** Chạy toàn bộ test của cả 6 chương + `flow/` + `integration/` + `tests/` bằng **một lệnh `pytest` duy nhất** từ thư mục gốc.
- **Prompt:** *"Đọc kỹ yêu cầu bài tập lớn, bổ sung các phần thiếu và sắp xếp toàn bộ theo đúng cây nộp bài trong hình, đảm bảo chạy test một lệnh."*
- **Kết quả AI (ban đầu):** Cả `ch1_linear_algebra/src/mlmath` và `ch5_optimization/src/mlmath` đều định nghĩa gói top-level `mlmath`; chạy chung 1 lệnh `pytest` làm `sys.modules["mlmath"]` bị đè, gây `ImportError`.
- **Kiểm chứng:** Chạy `pytest` trên cả hai thư mục cùng lúc → **SAI (`ImportError`)**.
- **Nguyên nhân:** Thiếu cơ chế mở rộng namespace package (`pkgutil.extend_path`) và `ch5_optimization/tests/conftest.py` dùng `sys.path.insert(0, ...)` đè vị trí của Ch.1.
- **Prompt sửa lỗi:** *"Thêm `pkgutil.extend_path(__path__, __name__)` vào cả hai `mlmath/__init__.py`, đổi `conftest.py` Ch.5 sang `sys.path.append`, và tạo `pytest.ini` ở gốc."*
- **Kết quả cuối:** ĐÚNG — 1 lệnh `pytest` duy nhất ở gốc chạy xanh **100%** toàn bộ kho mã (`flow/` + Ch.1–6 + `integration/` + `tests/`).
- **Bài học:** Khi nhiều thành viên dùng chung tên gói thư viện (`mlmath`), cần thống nhất cấu trúc namespace và tệp cấu hình `pytest.ini` chung ngay từ Phần A.

### [INT-02] Lỗi gọi nhầm tên hàm/khóa trả về khi nối 6 chương trong Mini-pipeline C1 (`integration/pipeline.py`)
- **Mục tiêu:** Xây dựng Mini-pipeline đầu–cuối nối Ch.1 → Ch.6 trên tập `breast_cancer` (chống data leakage).
- **Prompt:** *"Bổ sung Phần C1 (`integration/`) nối các thành phần đã làm từ đầu đến cuối và chạy kiểm chứng."*
- **Kết quả AI (lần chạy đầu):** Gọi tên hàm `ch6.sample_mean` và khóa `pca_res["projected_data"]` theo trí nhớ thay vì tra chữ ký thực tế của `solvers/`.
- **Kiểm chứng:** Chạy `python3 -m integration.pipeline` → **SAI**: `AttributeError` và `KeyError`.
- **Nguyên nhân:** AI đoán tên API nội bộ thay vì inspect trực tiếp hàm export trong `solvers/ch2_vector_spaces.py` và `solvers/ch6_estimation.py`.
- **Prompt sửa lỗi:** *"Kiểm tra `inspect.signature` và khóa trả về thật của `raw_sample_stats`, `pca_from_scratch`, `numerical_gradient_nd`, `gradient_descent`, `ci_proportion`, cập nhật `integration/pipeline.py` và chạy lại."*
- **Kết quả cuối:** ĐÚNG — Pipeline chạy trọn vẹn: PCA khớp `sklearn` **`1.25e-10`**, gradient check **`9.21e-11`**, Newton (Ch.1 GJ) hội tụ sau **7 vòng** vs GD **236 vòng**, Test accuracy **96.46%** (CI 95% Wilson `[91.25%, 98.61%]`), `integration/test_pipeline.py` **PASS**.
- **Bài học:** Không bao giờ đoán tên hàm/khóa dict khi tích hợp nhiều module — luôn kiểm tra trực tiếp bằng `inspect` trước khi nối.
