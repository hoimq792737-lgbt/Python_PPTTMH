# Bộ Quy Tắc Cho AI Khi Vibe Coding (`RULES.md` — Phần A – A2)

Tài liệu này đóng vai trò "luật chơi" bắt buộc đính kèm trong ngữ cảnh mỗi khi làm việc với trợ lý AI (Claude, Gemini, ChatGPT, Copilot, Antigravity Agent...) xuyên suốt Chương 1–6 và phần Tích hợp.

---

## 1. Quy tắc về Ngôn ngữ & Phong cách mã
1. **Phiên bản Python:** Python `3.10+`, tuân thủ PEP 8, đặt tên hàm và biến rõ nghĩa toán học (ví dụ `change_of_basis_matrix`, `numerical_gradient_central`, `check_sylvester`).
2. **Type hints & Docstring bắt buộc:** Mọi hàm công khai phải có đầy đủ type hints (`np.ndarray`, `float`, `tuple[...]`) và docstring nêu rõ:
   - Công thức toán học đang cài đặt.
   - Ý nghĩa và kích thước (`shape`) của đầu vào / đầu ra (quy ước vector cơ sở xếp theo **cột** trừ khi ghi rõ khác).
   - Ngoại lệ ném ra (`ValueError`, `SingularMatrixError`, ...) khi vi phạm giả định.
3. **Không làm thay đổi đầu vào tại chỗ (no unintended mutation):** Luôn sao chép mảng (`np.array(A, dtype=float, copy=True)`) trước khi biến đổi sơ cấp hàng hoặc cập nhật vòng lặp.
4. **Tính tái lập (Reproducibility):** Mọi hàm hoặc bài test có yếu tố ngẫu nhiên (Monte Carlo, khởi tạo điểm, sinh dữ liệu mẫu) **phải** nhận tham số `seed` cố định qua `np.random.default_rng(seed)`.
5. **Tách biệt tính toán và hiển thị:** Hàm lõi toán học chỉ nhận dữ liệu và trả về kết quả số/dict/Figure; không gọi `input()` hay chặn bằng `plt.show()` bên trong hàm thư viện lõi.

---

## 2. Quy tắc về Thư viện ĐƯỢC DÙNG và BỊ CẤM DÙNG

| Mục đích | Thư viện ĐƯỢC phép dùng | Thư viện / Hàm BỊ CẤM trong mã cài đặt lõi (`src/`) |
|---|---|---|
| Lưu mảng & phép toán phần tử cơ bản | `numpy` (`np.array`, slicing, `np.zeros`, `np.sqrt`, `np.exp`, `np.log`), `math` | Không dùng hàm giải tắt thay phần tự cài đặt của chương đang làm |
| Chương 1 (Ma trận – Định thức) | Thuần Python + mảng NumPy | **Cấm:** `@`, `np.dot`, `np.matmul`, `np.einsum`, `np.linalg.*` trong `ch1.py` (kiểm bằng AST test) |
| Chương 2 (Không gian vector) | NumPy cơ bản + hàm tự cài từ Ch.1 | **Cấm:** `np.linalg.qr`, `np.linalg.eigh`, `np.linalg.eig`, `np.linalg.cholesky`, `scipy.linalg.null_space`, `sklearn.PCA` trong `src/` |
| Chương 3 (Giải tích ma trận) | NumPy cơ bản; `sympy` cho phần ký hiệu/đối chiếu | **Cấm:** `torch.autograd`, `jax.grad` thay cho phần tự cài đạo hàm số/giải tích |
| Chương 4 (Xác suất) | NumPy cơ bản, `math` | **Cấm:** `math.factorial`, `math.comb`, `math.lgamma`, `math.erf`, `scipy.stats.*`, `sklearn.naive_bayes` trong `src/` |
| Chương 5 (Tối ưu hóa) | `scipy.optimize.linprog` / `cvxopt` cho LP/QP (theo đúng đề bài) | **Cấm:** `scipy.optimize.minimize`, `sklearn.linear_model.LogisticRegression` thay cho GD/Newton tự cài |
| Chương 6 (Ước lượng thống kê) | NumPy cơ bản + tái sử dụng Ch.1–5 | **Cấm:** `scipy.stats.norm.ppf/t.ppf/chi2.ppf`, `np.polyfit`, `np.linalg.lstsq`, `sklearn.QDA` trong `src/` |
| **Kiểm thử (Oracle trong `tests/`)** | **Được phép dùng toàn bộ** `np.linalg.*`, `scipy.*`, `sympy`, `sklearn.*` để làm **đáp án đối chiếu độc lập** | **Cấm** dùng chính hàm đang kiểm tra để tạo đáp án kỳ vọng |

---

## 3. Quy tắc An toàn Toán học & Số học
1. **Giải thích công thức TRƯỚC khi viết mã:** AI phải nêu rõ công thức, giả định miền xác định, quy ước kích thước và độ phức tạp trước khi xuất code.
2. **Xử lý trường hợp biên tường minh:** Kiểm tra ma trận không vuông, ma trận suy biến ($|\text{pivot}| < \text{tol}$), không đối xứng/không xác định dương, xác suất ngoài $[0, 1]$, chia cho $0$, $n = 1$, `bool` trong Python (`isinstance(True, int)`).
3. **Ưu tiên ổn định số học:**
   - Chọn trụ từng phần (partial pivoting) trong khử Gauss / Gauss–Jordan.
   - Tính xác suất/hợp lý tích lớn trong **không gian log** (`log-gamma`, `log-sum-exp`).
   - Dừng thuật toán lặp theo chuẩn gradient $\|\nabla f(x)\| < \text{tol}$ kèm cờ `converged`, không chỉ dừng theo độ dài bước $\|x_{k+1} - x_k\|$.

---

## 4. Quy tắc Kiểm chứng & Liêm chính Học thuật
1. **Luôn sinh kèm tối thiểu 5 test case độc lập** (gồm ít nhất 1 nghiệm tính tay, 1 đối chiếu thư viện chuẩn, 2 trường hợp biên và 1 kiểm tra tính chất toán học).
2. **Không được tuyên bố "PASS" khi chưa thực thi thực tế:** Mọi kết quả test, sai số và thời gian chạy ghi trong báo cáo phải trích từ lần chạy thật.
3. **Trung thực tuyệt đối trong `PROMPT_LOG.md`:** Ghi nhận đầy đủ các lần AI trả lời sai hoặc chưa tốt, nguyên nhân gốc và cách sửa; tuyệt đối không bịa đặt lịch sử hội thoại chưa xảy ra.
