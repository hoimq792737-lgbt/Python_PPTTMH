# Phân tích Chương 5 – Tối ưu hóa

> BẢN NHÁP: hãy viết lại bằng lời của bạn và bổ sung số liệu từ lần chạy của bạn.

## 1. Đã làm gì
(2-3 câu: các dạng bài đã cài đặt)

## 2. Kết quả chính và cách kiểm chứng
- Nhà xuất bản: x = (800, 0, 0, 600), chi phí 64000
- Vận tải: chi phí 340; cắt vật liệu: dư 7; thuyền đến đảo: (4, 3), khoảng cách 2.828
- Lagrange: x = (1/3, 2/3), λ = -4/3
- Logistic: w ≈ (-8.20, 3.28), đối chiếu scipy.minimize
- 27 test pass

## 3. So sánh GD và Newton
(dán bảng số vòng lặp từ `examples/ve_quydao.py` và nhận xét)

## 4. Câu hỏi phản biện
(a) Vì sao hàm lồi thì cực tiểu địa phương là toàn cục?
(b) Newton nhanh hơn GD nhưng đắt ở đâu?
(c) Vận tải mở khác cân bằng thế nào?

## 5. Hạn chế
(những gì chưa làm)
