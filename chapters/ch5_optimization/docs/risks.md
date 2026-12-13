# Danh mục rủi ro – Chương 5

| # | Rủi ro | Ví dụ thật | Cách phòng |
|---|---|---|---|
| 1 | Tiêu chí dừng sai gây "hội tụ giả" | GD với backtracking + momentum dừng ở (2, −1.68) thay vì (2, −1) | Dừng theo `‖∇f‖`, có cờ `converged`, có test hồi quy |
| 2 | Kết luận lồi từ một điểm | `sin(x)+y²` có Hessian dương ở một số điểm nhưng không lồi | Quét Hessian nhiều điểm, ghi rõ chỉ là lấy mẫu |
| 3 | Báo "đã kiểm tra" mà không có code kiểm tra | Thông báo ràng buộc trên giao diện | Viết `check_feasibility` thật và hiển thị kết quả |
| 4 | Oracle (nghiệm đối chiếu) sai | `scipy` SLSQP chưa hội tụ cho kết quả khác code đúng | Đối chiếu bằng KKT, siết `tol`, thử hai oracle |
| 5 | Bước học quá lớn | `lr = 0.5 = 2/L` làm GD dao động mãi | Thử nhiều `lr`, nhớ điều kiện `lr < 2/L` |
| 6 | Xử lý vận tải mở như cân bằng | Hàm chỉ báo lỗi, chưa tự thêm điểm giả | Thêm điểm phát/thu giả, có test riêng |
| 7 | LP vô nghiệm hoặc không bị chặn không được bắt | `linprog` trả trạng thái lỗi | Ném `ValueError` rõ ràng, có test biên |
| 8 | Dữ liệu logistic tách được nên hội tụ chậm | Cần ~4600 vòng ở `lr = 0.5` | Dùng L2, báo `grad_norm`, cân nhắc Newton |
| 9 | AI bịa số liệu hoặc nhận kết quả mà không kiểm | Vector "waste" bài cắt vật liệu từng là số bịa | Tự suy ra từ dữ liệu gốc, đối chiếu tay |
| 10 | Prompt log không trung thực hoặc thiếu | Bị trừ 30% điểm chương | Ghi nguyên văn prompt thật ngay khi dùng |
| 11 | Lỗi môi trường | Python 3.14 mới, `python` trỏ về Microsoft Store | Dùng `py`, ghi phiên bản trong README |
