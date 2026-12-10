# Đặc tả Chương 5 – Tối ưu hóa

## Mục tiêu
Xây dựng chương trình hỗ trợ phân tích và giải một số bài toán tối ưu thường gặp
trong Phương pháp toán cho Máy học.

## Đầu vào
- Hàm mục tiêu và điểm bắt đầu.
- Ma trận/hệ số của các ràng buộc tuyến tính.
- Dữ liệu cung, cầu, chi phí vận tải và mẫu cắt.
- Ma trận bất đẳng thức xác định đa diện lồi.

## Đầu ra
- Công thức được chọn theo mã `CH5_Fxx`.
- Nghiệm tối ưu, giá trị hàm mục tiêu và số vòng lặp.
- Kết quả kiểm tra lồi, kiểm tra ràng buộc và so sánh các phương pháp.

## Các dạng bài hỗ trợ
1. Bài toán tối ưu tổng quát.
2. Kiểm tra tập lồi/hàm lồi bằng định nghĩa lấy mẫu và Hessian.
3. Quy hoạch tuyến tính: bài nhà xuất bản, vận tải, cắt vật liệu.
4. Gradient Descent và Newton.
5. Nhân tử Lagrange.
6. Quy hoạch toàn phương: tìm điểm gần nhất trên đa diện lồi.
7. Ứng dụng Logistic Regression có L2.

## Kiểm chứng
- Dùng pytest cho các trường hợp mẫu.
- Kiểm tra lại các ràng buộc cung/cầu và tính không âm.
- So sánh nghiệm bài toán lồi với kết quả kỳ vọng hoặc bộ giải số.
- Kiểm tra loss của Logistic Regression giảm trong ví dụ mẫu.
