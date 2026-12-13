# Bộ Mẫu Prompt Tái Sử Dụng (`prompt_templates.md` — Phần A – A3)

Tất cả mẫu prompt dưới đây tuân thủ [`RULES.md`](RULES.md) và tham chiếu Phụ lục 9.2 của đề bài, phủ **5 tình huống cốt lõi** trong vòng lặp Vibe Coding.

---

## Mẫu 1: Sinh hàm toán học mới (Bước 3–4, chuẩn Phụ lục 9.2)

```text
Vai trò: Trợ giảng lập trình Phương pháp Toán cho Máy học (Python/NumPy).
Bối cảnh: Tôi đang cài đặt [tên phương pháp, ví dụ: khai triển Cholesky A = L L^T]
thuộc Chương [số chương] từ đầu theo RULES.md, KHÔNG được dùng [liệt kê hàm thư viện bị cấm,
ví dụ: np.linalg.cholesky, scipy.linalg.cholesky].

Đặc tả bài toán (từ spec.md):
- Công thức toán & ký hiệu: [ghi rõ công thức, quy ước hàng/cột]
- Đầu vào: [tên tham số, kiểu, kích thước shape, điều kiện miền xác định]
- Đầu ra: [kiểu, kích thước, ý nghĩa]
- Trường hợp biên cần xử lý: [ví dụ: ma trận không đối xứng, không xác định dương, n = 1, NaN]

Yêu cầu kỹ thuật:
- Python 3.10+, đầy đủ type hint, docstring nêu công thức và độ phức tạp thời gian.
- Không sửa mảng đầu vào tại chỗ (copy=True).
- Ném ValueError có thông báo rõ ràng khi vi phạm điều kiện.

Trình tự phản hồi bắt buộc:
1. TRƯỚC KHI VIẾT MÃ: Trình bày từng bước thuật toán, các giả định và rủi ro số học.
2. VIẾT MÃ: Chỉ sinh đúng 1 hàm/module nhỏ theo đặc tả.
3. SAU KHI VIẾT MÃ: Đề xuất ít nhất 5 test case độc lập (1 giải tay, 1 đối chiếu thư viện
   chuẩn làm Oracle, 1 bất biến toán học, 2 trường hợp biên). Không dùng chính hàm vừa viết
   để tạo đáp án kỳ vọng.
```

---

## Mẫu 2: Giải thích mã từng dòng & đối chiếu công thức (Bước 5)

```text
Vai trò: Gia sư toán học cho Máy học.
Ngữ cảnh: Tôi vừa nhận đoạn mã sau cho hàm [tên hàm] (thuộc Chương [số]):
```python
[dán đoạn mã cần hiểu]
```

Yêu cầu:
1. Ánh xạ từng khối lệnh trong mã sang đúng ký hiệu và bước trong công thức toán gốc.
2. Giải thích vì sao chọn ngưỡng dung sai `tol` hoặc kỹ thuật ổn định số học ở dòng [số dòng].
3. Chỉ ra 2 kịch bản đầu vào mà đoạn mã này có thể sai số lớn hoặc gặp lỗi nếu thiếu kiểm tra.
4. Đặt lại cho tôi 2 câu hỏi kiểm tra nhanh để tôi tự kiểm chứng rằng mình thực sự hiểu đoạn mã.
```

---

## Mẫu 3: Gỡ lỗi có kiểm soát (Bước 7 → quay lại Bước 3)

```text
Vai trò: Chuyên gia gỡ lỗi tính toán khoa học Python/NumPy.
Hàm đang lỗi: [tên hàm & đường dẫn file]

Thông tin tái hiện lỗi tối thiểu (MRE):
- Đầu vào gây lỗi: [dán mảng/giá trị cụ thể kích thước nhỏ nhất gây lỗi]
- Kết quả kỳ vọng (từ Oracle / giải tay): [giá trị đúng & nguồn đối chiếu]
- Kết quả thực tế / Thông báo lỗi (Traceback): [dán nguyên văn output pytest]

Yêu cầu:
1. Chẩn đoán NGUYÊN NHÂN GỐC (lỗi công thức toán, lỗi chiều/broadcasting, lỗi điều kiện dừng,
   lỗi tràn số hay lỗi API thư viện) — không đoán mò.
2. Giải thích vì sao lỗi đó xảy ra trên đầu vào trên.
3. Đề xuất bản sửa tối thiểu (diff rõ ràng), giữ nguyên các ràng buộc trong RULES.md.
4. Viết thêm 1 regression test trong pytest để đảm bảo lỗi này không bao giờ tái diễn.
```

---

## Mẫu 4: Tối ưu hóa & Tái cấu trúc mã (Bước 8)

```text
Vai trò: Kỹ sư phần mềm khoa học (Scientific Python Reviewer).
Ngữ cảnh: Hàm [tên hàm] đã PASS 100% bộ kiểm thử hiện tại, nhưng còn [vấn đề: lặp code giữa
các module / tốc độ chậm O(n^4) / khó đọc / thiếu kiểm tra kiểu].

Mã hiện tại:
```python
[dán mã]
```

Yêu cầu tái cấu trúc:
1. Chỉ rõ các đoạn dư thừa, điểm nghẽn độ phức tạp hoặc đoạn khó hiểu.
2. Tái cấu trúc để mã sạch hơn, tái sử dụng hàm đã cài ở các chương trước nếu phù hợp,
   NHƯNG không thay đổi chữ ký hàm (signature) và không vi phạm lệnh cấm thư viện ở RULES.md.
3. Giải thích sự thay đổi về độ phức tạp thời gian/bộ nhớ (nếu có).
4. Liệt kê lại lệnh `pytest` cần chạy để xác nhận không phá vỡ bất kỳ test nào (0 regression).
```

---

## Mẫu 5: Phản biện toán học & Soát lỗi "test cho có" (Bước 6 & Bước 9)

```text
Vai trò: Người phản biện độc lập (Red-team Reviewer) cho bài tập Toán cho Máy học.
Ngữ cảnh: Hãy đóng vai giảng viên khó tính rà soát file mã [file src] và file test [file test]
của Chương [số].

Hãy kiểm tra và chỉ ra thẳng thắn:
1. Có test nào chỉ kiểm tra điều hiển nhiên (ví dụ chỉ check shape) hoặc dùng chính hàm tự viết
   để sinh đáp án (tautological test) không?
2. Có trường hợp biên toán học nào bị bỏ sót không (ma trận suy biến, điều kiện xấu cond >> 1,
   hàm không lồi, biên xác suất p = 0 hoặc 1, n = 1)?
3. Có giả định nào mà cả mã lẫn Oracle số (ví dụ SLSQP mặc định) cùng có thể hiểu nhầm không?
4. Đề xuất đúng 3 bài kiểm thử phản ví dụ đủ sức "phá" mã nếu mã có lỗi ngầm.
```
