# Phân tích – Chương 1: Ma trận và Định thức

*(Số liệu dưới đây lấy từ các lần chạy thật, xem `docs/results.md` và `docs/outputs/`.)*

**Cơ sở toán học.** Ba phép biến đổi sơ cấp theo hàng (đổi chỗ, nhân hàng với λ ≠ 0, cộng bội của hàng này vào hàng khác) là nền tảng của cả bốn thuật toán chính. Chúng không đổi hạng; đổi chỗ chỉ đổi dấu định thức, nhân hàng nhân định thức với λ, còn cộng bội hàng giữ nguyên định thức. Vì vậy `det A = (−1)^s·Πuᵢᵢ` sau khi đưa về tam giác, `rank A` = số pivot, và `(A | I) → (I | A⁻¹)` cho nghịch đảo. Công thức `A⁻¹ = adj(A)/det(A)` đến từ đồng nhất thức `A·adj(A) = det(A)·I` (khai triển Laplace theo hàng cho đường chéo; "khai triển lệch hàng" bằng 0 cho phần tử ngoài đường chéo).

**So sánh thuật toán và độ phức tạp.**

| Bài toán | Phương pháp | Độ phức tạp | Nhận xét |
|---|---|---|---|
| Định thức | Laplace | O(n!) | Chỉ dùng được n ≲ 10; minh họa định nghĩa |
| Định thức | Khử Gauss | O(n³) | Dùng trong thực tế |
| Nghịch đảo | Gauss–Jordan | O(n³) | Dùng trong thực tế |
| Nghịch đảo | adj/det | O(n⁵) với det bằng Gauss (n² định thức con), O(n²·n!) với Laplace | Chỉ có giá trị lý thuyết / n ≤ 4 |
| Hạng | Khử về bậc thang | O(mn·min(m,n)) | Cần ngưỡng để quyết định "bằng 0" |

Đo thực tế (máy ghi trong `docs/benchmark_determinant.md`): ở n = 9 Laplace mất 0,189 s, Gauss 2,2·10⁻⁵ s, tỉ lệ ≈ 8 626 lần; tỉ lệ này tăng nhanh theo n (7,4× ở n = 5; 35× ở n = 6; 1 368× ở n = 8), đúng xu hướng n!. Gauss ở n = 200 vẫn chỉ 0,10 s và đồ thị log–log gần đường thẳng độ dốc 3. Sai số tương đối của Gauss so với `np.linalg.det` ≤ 2,1·10⁻¹³ trong mọi cỡ đã đo.

**Kết quả kiểm thử.** `pytest` chạy 263 test, **263 passed** (lần chạy cuối, xem `docs/outputs/pytest_verbose.txt`). Đáp án kỳ vọng đến từ giá trị tính tay hoặc NumPy, không từ hàm đang kiểm tra. Có test tĩnh (AST) bảo đảm `ch1.py` không dùng `@`, `np.dot`, `np.linalg`. Để kiểm tra chính bộ test, tôi cố ý chèn 5 lỗi vào mã (bỏ đếm đổi hàng, sai dấu Laplace, sai dấu phần bù đại số, quên chuyển vị adj, hỏng nhận dạng bậc thang): cả 5 lần bộ test đều báo đỏ.

**Những lỗi có thể xảy ra.**
1. *Pivot nhỏ*: với `[[1e-20,1],[1,1]]·x = [1,2]` (nghiệm ≈ [1,1]), chọn "phần tử khác 0 đầu tiên" với `tol=0` cho `[0, 1]` – sai hoàn toàn; chọn pivot lớn nhất cho `[1, 1]`. Đây là lý do cần pivot một phần.
2. *Ngưỡng bằng 0*: dùng ngưỡng tuyệt đối làm hàm sai khi nhân ma trận với 1e-9 hoặc 1e9; thư viện dùng ngưỡng tương đối `1e-12·max|a|` (có test).
3. *Điều kiện xấu*: hồi quy đa thức không chuẩn hóa, sai số của `w` so với `lstsq` tăng theo cond(XᵀX) = cond(X)²: 6·10⁻¹⁶ (bậc 1) → 2,4·10⁻⁸ (bậc 7). Ở bậc 8 (cond(XᵀX) ≈ 3·10¹⁸) `solve_gj` ném `SingularMatrixError` thay vì trả nghiệm vô nghĩa.
4. *Nhầm thứ tự nhân*: (X − A)Aᵀ = B cho `X = B(Aᵀ)⁻¹ + A` (nhân bên phải), không phải `(Aᵀ)⁻¹B`.
5. *Tham số chỉ xuất hiện ở ô có phần bù đại số = 0*: ma trận 4×4 thử đầu tiên có det không phụ thuộc m (xem PROMPT_LOG).

**Hạn chế.** Chỉ cài bằng vòng lặp Python (chậm hơn NumPy hàng nghìn lần); dùng `float64`, không có số học chính xác/hữu tỉ (det nguyên chỉ chính xác trong sai số làm tròn); ngưỡng `1e-12` là lựa chọn kinh nghiệm, không thay được phân tích số điều kiện; ma trận suy biến "về mặt số học" bị từ chối dù về lý thuyết khả nghịch; hạng bằng khử Gauss kém tin cậy hơn SVD với ma trận gần thiếu hạng; chưa kiểm thử trên Python 3.10/3.11/3.12 (chỉ chạy được trên 3.13 trong môi trường làm bài; cú pháp đã kiểm tra tương thích 3.10).

**Nhận xét về việc dùng AI.** AI (Claude) viết khung mã, test và tài liệu rất nhanh, nhưng giá trị nằm ở khâu kiểm chứng: oracle độc lập, kiểm thử đột biến, và việc *chạy thật* để phát hiện sai sót (mục 1 và 5 ở trên đều bị phát hiện nhờ chạy chứ không nhờ đọc). AI có xu hướng viết test "dự đoán" kết quả mà chưa kiểm tra (xem PROMPT_LOG [Ch1-02]). Người học phải tự hiểu từng thuật toán để vấn đáp – xem `docs/viva_notes.md`.

**Trả lời câu hỏi phản biện.**
- *Vì sao Laplace không dùng được khi n lớn?* Mỗi cấp gọi n định thức con ⇒ ~n! số hạng; n = 20 ≈ 2,4·10¹⁸ phép nhân.
- *Chọn pivot lớn nhất có ý nghĩa gì?* Hệ số khử `λ = aᵢₖ/pivot` có |λ| ≤ 1, tránh nhân sai số làm tròn lên (thí nghiệm mục 1).
- *Mã AI sinh đã xử lý pivot = 0 chưa?* Có: đổi hàng khi pivot = 0; cả cột bằng 0 ⇒ det = 0 / `SingularMatrixError` / bỏ cột khi tính hạng; có test `[[0,1],[1,0]]` và các ma trận cần đổi hàng.
