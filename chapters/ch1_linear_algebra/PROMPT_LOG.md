# PROMPT_LOG – Nhật ký prompt (Chương 1)

**Công cụ AI đã dùng:** Claude (mô hình `claude-sonnet-5-5`, chạy trong phiên Claude Code trên cloud), phiên ngày 2026-12-04.

> **Lưu ý trung thực.** Các mục [Ch1-01]–[Ch1-05] dưới đây ghi lại **những gì thực sự xảy ra trong phiên làm bài này** (lỗi được phát hiện khi chạy thật, có số liệu). Riêng [Ch1-02]–[Ch1-05] là lỗi do AI tự phát hiện trong lúc chạy test/ví dụ, **không phải** do người dùng gửi prompt sửa lỗi; cột "prompt sửa lỗi" ghi rõ điều đó.
> Nếu bạn có lịch sử trò chuyện khác với AI khi làm bài này, hãy **thêm vào mục [Ch1-06+]** bằng nội dung thật của bạn. Không ghi những gì chưa xảy ra.

---

### [Ch1-01] Giao toàn bộ đề bài và yêu cầu sản phẩm
- **Mục tiêu:** sinh toàn bộ dự án Chương 1 (thư viện, test, ví dụ, tài liệu).
- **Prompt:** người dùng gửi tệp "PROMPT: HOÀN THÀNH BÀI TẬP LỚN CHƯƠNG 1" (vai trò, mục tiêu, ràng buộc không dùng `@`/`np.dot`/`np.linalg.*` trong phần tự cài, 12 bước quy trình, tiêu chí nghiệm thu) cùng đề .docx và ảnh bài giảng.
- **Kết quả AI:** viết `spec.md` trước, rồi `ch1.py`, 6 file test, 4 file ví dụ, tài liệu.
- **Kiểm chứng:** `pytest` (263 test), so với `np.linalg.*`, kiểm thử đột biến (chèn 5 lỗi → cả 5 bị test bắt), chạy các ví dụ và đối chiếu tính tay.
- **Nguyên nhân lỗi:** (không có lỗi ở mục này)
- **Kết quả cuối:** xem `docs/results.md`.
- **Bài học:** prompt có ràng buộc và tiêu chí nghiệm thu cụ thể giúp AI tự kiểm tra; nên yêu cầu "chỉ báo PASS khi đã chạy".

### [Ch1-02] AI viết test với kỳ vọng sai về pivot nhỏ (AI trả lời chưa đúng)
- **Mục tiêu:** test chứng minh chọn pivot lớn nhất quan trọng: `[[1e-20,1],[1,1]]x=[1,2]`.
- **Prompt:** (nằm trong [Ch1-01]; không có prompt riêng).
- **Kết quả AI:** test khẳng định `solve_gj(..., pivoting="first_nonzero")` phải cho nghiệm sai.
- **Kiểm chứng:** chạy pytest ⇒ `1 failed, 251 passed`: `assert not np.allclose(x_first, exact)` thất bại vì `x_first = [1., 1.]` (đúng).
- **Nguyên nhân lỗi:** ngưỡng pivot tương đối mặc định (1e-12·max|a|) đã coi 1e-20 là "bằng 0" nên chiến lược `first_nonzero` tự bỏ qua pivot xấu. Kỳ vọng của test (viết khi chưa chạy) bỏ quên ngưỡng.
- **Prompt sửa lỗi:** không có (AI tự điều tra). Câu hỏi tự đặt: "Vì sao x_first đúng? Hàm có chạy đúng không?"
- **Kết quả cuối:** thêm `tol=0.0` vào test ⇒ `first_nonzero` cho `[0., 1.]` (sai), `partial` cho `[1., 1.]` (đúng); 263 passed.
- **Bài học:** đừng tin test AI viết nếu chưa chạy; thử cả tác động của ngưỡng dung sai.

### [Ch1-03] Ma trận 4×4 "có tham số" mà định thức không phụ thuộc tham số
- **Mục tiêu:** bài cơ bản tự đặt: A(m) 4×4 với det phụ thuộc m.
- **Kết quả AI:** hai ma trận đầu tiên AI đề xuất đặt m ở ô có phần bù đại số bằng 0.
- **Kiểm chứng:** chạy `det_laplace` tại m = 0, 1, 2 cho cùng giá trị (−4, −4, −4).
- **Nguyên nhân lỗi:** det A(m) = (phần bù đại số của m)·m + hằng; phần bù = 0 ⇒ m biến mất. AI không kiểm tra trước khi chọn.
- **Prompt sửa lỗi:** không có (AI tự phát hiện khi chạy thử).
- **Kết quả cuối:** đổi ma trận, det A(m) = 2m − 8 (khớp tính tay và NumPy), suy biến khi m = 4.
- **Bài học:** luôn thử số trước khi giao một đề bài; "tính tay một lần, máy tính kiểm một lần".

### [Ch1-04] Hồi quy đa thức bậc 8 ném `SingularMatrixError`
- **Mục tiêu:** thí nghiệm sai số theo số điều kiện, bậc 1…8.
- **Kết quả AI:** vòng lặp giả định `solve_gj` luôn trả nghiệm ⇒ chương trình dừng với traceback ở bậc 8.
- **Kiểm chứng:** chạy `python examples/linear_regression.py`; cond(XᵀX) ≈ 3,2·10¹⁸.
- **Nguyên nhân lỗi:** XᵀX gần suy biến theo ngưỡng 1e-12; thư viện (đúng thiết kế) từ chối. Lỗi nằm ở ví dụ, không ở thư viện.
- **Prompt sửa lỗi:** không có (AI tự sửa).
- **Kết quả cuối:** ví dụ bắt `SingularMatrixError` và in thông báo; đây trở thành một kết quả có giá trị phân tích.
- **Bài học:** hàm phải báo lỗi rõ khi dữ liệu xấu; code gọi nó phải xử lý ngoại lệ.

### [Ch1-05] `benchmark_determinant.py --quick` bị lỗi khi vẽ biểu đồ
- **Mục tiêu:** kiểm tra dự án trong thư mục giải nén mới (môi trường sạch).
- **Kết quả AI:** script benchmark chạy đầy đủ tốt, nhưng chế độ `--quick` (chỉ n nhỏ) chưa được thử.
- **Kiểm chứng:** chạy `python examples/benchmark_determinant.py --quick --max-laplace 5` ⇒ `IndexError: list index out of range` trong `plot()`.
- **Nguyên nhân lỗi:** panel bên phải lọc `n >= 10` nên rỗng ở chế độ nhanh.
- **Prompt sửa lỗi:** không có (AI tự sửa): nếu ít hơn 2 điểm thì vẽ tất cả điểm Gauss đã đo.
- **Kết quả cuối:** cả hai chế độ chạy được; 263 test vẫn pass. Lần chạy đầy đủ lại đã ghi đè bảng/biểu đồ, và các con số trong `analysis.md`, `docs/results.md` được cập nhật theo lần chạy mới nhất.
- **Bài học:** thử mọi tùy chọn dòng lệnh, và để test bao phủ cả chế độ đó (test hiện chỉ gọi `run`/`save`, không gọi `plot`).

---

## Khung điền nhật ký của riêng bạn (chỉ điền khi đã thực sự xảy ra)

### [Ch1-06] ………
- **Mục tiêu:**
- **Prompt:** "..."
- **Kết quả AI:** (tóm tắt / đoạn mã)
- **Kiểm chứng:** (test nào, sai số bao nhiêu, ĐÚNG hay SAI)
- **Nguyên nhân lỗi:**
- **Prompt sửa lỗi:** "..."
- **Kết quả cuối:**
- **Bài học:**
