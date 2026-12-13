# Danh mục rủi ro khi vibe coding trong Toán / Máy học

Mỗi rủi ro gồm: biểu hiện, cách phát hiện, cách phòng ngừa. Các ví dụ đánh dấu
**(đã gặp)** là lỗi thật đã xảy ra khi làm Chương 5.

| # | Rủi ro | Biểu hiện / ví dụ | Cách phát hiện | Cách phòng ngừa |
|---|---|---|---|---|
| R1 | AI dùng sai công thức đạo hàm / gradient | Quên hệ số 2, sai dấu, thiếu chuyển vị; đạo hàm ma trận sai chiều | So gradient giải tích với **sai phân hữu hạn** (`numerical_gradient`) ở nhiều điểm | Luôn viết test gradient check; yêu cầu AI nêu công thức rồi tự đối chiếu bài giảng |
| R2 | Nhầm chiều ma trận / broadcasting | `(n,)` lẫn `(n,1)`, nhân từng phần tử thay vì nhân ma trận; chạy không lỗi nhưng ra sai | Test với kích thước **không vuông** và khác nhau (ví dụ 2×3 · 3×4); `assert shape` | Ghi kích thước vào docstring; kiểm tra shape đầu vào/ra; tránh dùng ma trận vuông nhỏ duy nhất để test |
| R3 | Bỏ qua ổn định số học | `log(0)`, `exp` tràn số, trừ hai số gần bằng nhau, nghịch đảo ma trận gần suy biến, softmax không trừ max | Thử dữ liệu cực trị (rất lớn/rất nhỏ, gần suy biến); kiểm tra `nan`/`inf`, số điều kiện | Dùng `solve` thay `inv`; log-sum-exp; `clip`; kiểm tra số điều kiện trước khi giải |
| R4 | AI "tự bịa" API hoặc tham số | Gọi hàm/tham số không tồn tại hoặc ý nghĩa khác (ví dụ tham số `tol` của solver) | Chạy thử ví dụ nhỏ; đọc tài liệu chính thức | Mọi hàm thư viện lạ phải tra tài liệu và chạy thử trước khi dùng |
| R5 | Test tự sinh chỉ kiểm tra điều hiển nhiên | Test so hàm với chính nó, hoặc chỉ kiểm tra "chạy không lỗi" / đúng kích thước | Đọc test và hỏi: "nếu mã sai thì test này có đỏ không?" | Yêu cầu **oracle độc lập**: đáp án tính tay, công thức đóng, thư viện; thêm test đột biến (cố ý sửa mã sai xem test có bắt không) |
| R6 | Rò rỉ dữ liệu khi ước lượng | Chuẩn hóa/chọn tham số trên toàn bộ dữ liệu trước khi chia train/test | Kiểm tra thứ tự: chia dữ liệu **trước**, ước lượng chỉ trên train | Quy tắc: mọi thống kê (trung bình, phương sai) chỉ tính từ tập huấn luyện |
| R7 | Tiêu chí dừng / hội tụ sai **(đã gặp)** | GD với backtracking dừng ở (2, −1.68) thay vì (2, −1) vì dừng theo độ dài bước | In chuẩn gradient; so với nghiệm đúng; thử nhiều tham số | Dừng theo chuẩn gradient/sai số; trả về cờ `converged` và `grad_norm`; thêm test hồi quy |
| R8 | Kết luận từ lấy mẫu như thể đã chứng minh **(đã gặp)** | Kiểm tra hàm lồi chỉ tại một điểm; kiểm tra tính chất bằng vài mẫu rồi khẳng định | Thử hàm phản ví dụ (ví dụ `sin(x)+y²`) | Quét nhiều điểm, ghi rõ "kiểm tra gần đúng"; phần chứng minh phải viết bằng toán |
| R9 | Oracle (đáp án đối chiếu) sai hoặc chưa hội tụ **(đã gặp)** | `scipy` SLSQP mặc định cho kết quả khác code đúng vì dung sai lỏng | Kiểm tra bằng điều kiện tối ưu (KKT, gradient = 0), thử oracle thứ hai | Siết dung sai; không tin một oracle duy nhất; ghi rõ dung sai so sánh |
| R10 | So sánh số thực không đúng dung sai | Dùng `==` hoặc `atol` quá lớn/nhỏ làm test luôn xanh hoặc luôn đỏ | Xem dung sai trong test; thử đổi nhỏ kết quả xem test có bắt | Dùng `np.allclose` với `rtol`/`atol` có lý do, ghi chú vì sao chọn |
| R11 | Bỏ qua trường hợp biên | Ma trận suy biến, hạng thiếu, mẫu rỗng, chia 0, LP vô nghiệm/không bị chặn | Liệt kê biên ở spec; test báo lỗi đúng loại | Hàm kiểm tra đầu vào và ném `ValueError` rõ ràng thay vì trả sai lặng lẽ |
| R12 | Đúng ví dụ mẫu nhưng sai tổng quát | AI viết cứng số liệu của ví dụ; hàm chỉ đúng với một dữ liệu | Đổi số liệu đầu vào và so với oracle | Test nhiều bộ dữ liệu (ngẫu nhiên, seed cố định); cấm hằng số riêng của ví dụ trong thân hàm |
| R13 | Báo "đã kiểm tra" nhưng không có mã kiểm tra **(đã gặp)** | Giao diện ghi "đã kiểm tra ràng buộc" mà không có hàm kiểm tra | Tìm trong mã chỗ thực sự kiểm tra | Mọi câu khẳng định trong báo cáo/giao diện phải có hàm hoặc test tương ứng |
| R14 | Nhận mã mà không hiểu | Không giải thích được mã khi vấn đáp, bị trừ điểm | Tự giải thích từng hàm không nhìn AI | Chạy từng bước bằng debugger; tự viết lại phần quan trọng; ghi công thức trong docstring |
| R15 | Prompt log thiếu hoặc không trung thực | Không khai báo prompt hoặc chỉnh sửa cho đẹp | Đối chiếu lịch sử chat | Ghi prompt ngay khi dùng, kể cả lần AI sai |
| R16 | Môi trường không tái lập | Python quá mới/cũ, thư viện khác phiên bản, chạy trên máy này được máy khác lỗi | Thử cài mới ở máy khác | Ghim phiên bản trong `requirements.txt`; ghi phiên bản Python; chạy test bằng một lệnh |
