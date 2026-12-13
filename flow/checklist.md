# Checklist "Definition of Done" cho một hàm / một bài tập

Một hàm hoặc bài tập chỉ được coi là **xong** khi tick đủ các mục bắt buộc (★).
Các mục ★ chính là **cổng chất lượng**: không qua cổng thì không được sang bước sau.

## Cổng 1 – Trước khi nhờ AI sinh mã
- [ ] ★ Có đặc tả (`spec.md`): mục tiêu, công thức, đầu vào/đầu ra, kích thước, điều kiện hợp lệ.
- [ ] ★ Có **oracle** (cách biết kết quả đúng) viết trước khi có mã: ví dụ tính tay, công thức đóng, thư viện, điều kiện toán học (KKT, tổng xác suất = 1...).
- [ ] Đã liệt kê trường hợp biên (ma trận suy biến, kích thước 1, chia 0, mẫu rỗng, bài vô nghiệm).

## Cổng 2 – Sau khi AI sinh mã
- [ ] ★ Đã đọc từng dòng và **tự giải thích được** vì sao đúng (công thức nào, biến nào ứng với ký hiệu toán nào).
- [ ] ★ Không dùng thư viện làm bản cài đặt chính (thư viện chỉ để đối chiếu).
- [ ] Không có API/tham số lạ chưa kiểm tra trong tài liệu chính thức.

## Cổng 3 – Kiểm chứng
- [ ] ★ Test pass bằng một lệnh (`py -m pytest -q`).
- [ ] ★ Có ít nhất một test với **đáp án tính tay** hoặc **oracle độc lập** (không phải chính hàm đó).
- [ ] ★ Đã so sánh với thư viện (NumPy/SciPy/...) trên cùng dữ liệu, ghi rõ dung sai dùng để so.
- [ ] Có test trường hợp biên và test báo lỗi đúng (`ValueError`...) khi đầu vào sai.
- [ ] Với tính chất toán học: kiểm tra bằng nhiều dữ liệu ngẫu nhiên (seed cố định).
- [ ] Với thuật toán lặp: in số vòng lặp, độ lớn gradient/sai số, cờ hội tụ; đã thử vài tham số.
- [ ] Với tính toán số: không có `nan`/`inf`; đã nghĩ tới ổn định số học (log, exp, nghịch đảo).

## Cổng 4 – Chất lượng mã và hồ sơ
- [ ] Docstring ghi công thức, đầu vào/ra, kích thước, ngoại lệ.
- [ ] Tên biến bám ký hiệu trong đề/bài giảng; không số "ma thuật" (hằng số có tên).
- [ ] ★ `prompts.md` ghi prompt **thật** đã dùng, gồm ít nhất một lần AI sai và cách sửa.
- [ ] `analysis.md`: kết quả, cách kiểm chứng, hạn chế, trả lời câu hỏi phản biện.
- [ ] Đã ghi tỷ lệ đóng góp của từng thành viên.

## Cổng 5 – Sẵn sàng vấn đáp
- [ ] Người phụ trách giải thích được mã **không cần mở AI**.
- [ ] Biết mã sai khi nào (giả thiết bị vi phạm thì hàm hỏng ra sao).
