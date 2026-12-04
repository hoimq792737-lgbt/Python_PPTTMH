# prompts.md – Prompt mẫu cho Chương 1

> **Phân loại trung thực:** mục 0 là prompt *thực sự đã dùng* trong phiên này. Các mục 1–4 là **mẫu đề xuất** (template theo phụ lục 9.2 của đề) để bạn dùng khi tự làm tiếp; chúng *chưa được ghi là đã dùng*. Khi bạn dùng, hãy ghi kết quả vào `PROMPT_LOG.md`.

## 0. Prompt đã dùng
Tệp prompt tổng "HOÀN THÀNH BÀI TẬP LỚN CHƯƠNG 1 – MA TRẬN VÀ ĐỊNH THỨC" (vai trò giảng viên + kỹ sư Python; 12 bước; cấm `@`, `np.dot`, `np.linalg.det/inv/matrix_rank` trong phần tự cài; yêu cầu spec trước, test độc lập, không báo PASS khi chưa chạy). Xem `PROMPT_LOG.md` [Ch1-01].

## 1. Sinh hàm mới
```
Vai trò: trợ giảng lập trình toán cho ML.
Bối cảnh: tôi cài đặt [inverse_gj] từ đầu bằng Python + NumPy, KHÔNG dùng np.linalg.inv, @, np.dot.
Bài toán: biến đổi (A | I) -> (I | A^-1); A vuông n×n, float64.
Yêu cầu: type hint, docstring nêu công thức, chọn pivot lớn nhất, ném lỗi rõ ràng khi A suy biến hoặc không vuông.
Trước khi viết mã: nêu các bước thuật toán, giả định, độ phức tạp.
Sau khi viết mã: đề xuất 5 test, ít nhất 2 trường hợp biên; mỗi test nêu ĐÁP ÁN KỲ VỌNG lấy từ đâu (không dùng chính hàm này).
```

## 2. Giải thích mã
```
Giải thích từng dòng đoạn mã sau bằng tiếng Việt, ánh xạ mỗi dòng với bước trong công thức toán.
Chỉ ra: (1) vòng lặp nào tạo ra O(n^3); (2) chỗ nào xử lý pivot = 0; (3) có thể sai khi nào?
Sau đó hỏi tôi 3 câu để kiểm tra tôi đã hiểu chưa. [dán mã]
```

## 3. Kiểm tra / phản biện
```
Đây là mã và test của tôi. Hãy tìm: (1) test chỉ kiểm tra điều hiển nhiên; (2) test dùng chính hàm đang kiểm tra để sinh đáp án;
(3) trường hợp biên chưa được phủ (ma trận 1×1, toàn 0, không vuông, gần suy biến, số rất lớn/nhỏ). Đừng sửa; chỉ liệt kê và giải thích.
```

## 4. Gỡ lỗi
```
Hàm [tên] cho kết quả sai. Đầu vào tối thiểu tái hiện lỗi: [A = ...]. Kết quả nhận được: [...]. Kết quả đúng (tính tay/NumPy): [...].
Thông báo lỗi: [...]. Hãy: (a) nêu nguyên nhân gốc, (b) cho một test nhỏ tái hiện lỗi TRƯỚC khi sửa, (c) sửa, (d) giải thích vì sao bản cũ sai.
```

## 5. Tối ưu / tái cấu trúc
```
Tái cấu trúc [hàm] để giảm lặp mã nhưng giữ nguyên hành vi. Không đổi chữ ký hàm. Chạy lại toàn bộ test trước và sau; nêu độ phức tạp trước/sau.
```
