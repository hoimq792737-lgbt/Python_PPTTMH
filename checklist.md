# Checklist kiểm chứng – Chương 5

- [ ] Mình đọc và giải thích được từng dòng của hàm (không chỉ copy từ AI).
- [ ] Có test với đáp án **tính tay**, không chỉ so với kết quả của chính hàm đó.
- [ ] Có test trường hợp biên: LP vô nghiệm, LP không bị chặn, vận tải không cân bằng, ma trận suy biến.
- [ ] Đối chiếu độc lập: nghiệm tay, `scipy.optimize`, hoặc điều kiện KKT.
- [ ] Thuật toán lặp (GD, Newton, logistic) in `converged` và `grad_norm`, không chỉ in nghiệm.
- [ ] Đã thử nhiều `learning_rate` (0.01, 0.2, 0.5) và hiểu vì sao có giá trị không hội tụ.
- [ ] LP: đã gọi `check_feasibility` trên nghiệm trả về.
- [ ] Kết luận hàm lồi dựa trên **nhiều điểm**, không dựa trên một điểm.
- [ ] Số liệu đầu vào không bị sửa cho khớp kết quả; seed ngẫu nhiên được cố định.
- [ ] `py -m pytest -q` pass toàn bộ trên máy mình.
- [ ] Đã ghi prompt thật vào `PROMPT_LOG.md`, kể cả lần AI sai.
