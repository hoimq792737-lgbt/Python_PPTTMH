# Quy trình Vibe Coding 9 Bước & Các Cổng Chất Lượng (Phần A – A1)

> Sơ đồ trực quan xem tại [`flow.png`](flow.png) và mã nguồn Mermaid tại [`flow.mmd`](flow.mmd).  
> *(Sơ đồ kiến trúc liên kết thuật toán giữa 6 chương sau khi hoàn thành Phần B được lưu riêng tại [`../docs/architecture.png`](../docs/architecture.png).)*

---

## 1. Tổng quan vòng lặp Vibe Coding 9 bước

Vòng lặp rút gọn:
> **Đặc tả → Oracle → Prompt → Sinh mã → Hiểu mã → Kiểm chứng → (Lỗi ⇒ Gỡ lỗi ⇒ quay lại Prompt) → Hoàn thiện → Phản tư**

| Bước | Tên bước | Nội dung cốt lõi | Sản phẩm đầu ra |
|---|---|---|---|
| **1** | **Đặc tả bài toán** | Ghi rõ công thức toán, ký hiệu, kích thước ma trận, kiểu dữ liệu, ràng buộc và trường hợp biên (ma trận suy biến, $n=1$, chia $0$, tràn số). | `spec.md` |
| **2** | **Xác lập Oracle trước khi sinh mã** | Chốt sẵn cách kiểm chứng độc lập *trước khi* nhờ AI viết code: bài giải tay, bất biến toán học ($AA^{-1}=I$, $Q^TQ=I$, $\sum\lambda_i=\operatorname{tr}A$, điều kiện KKT), thư viện đối chiếu (`np.linalg`, `scipy`, `sympy`, `sklearn`). | Bộ test case & đáp án đối chiếu |
| **3** | **Thiết kế Prompt có ngữ cảnh** | Áp dụng `RULES.md` + `prompt_templates.md`: nêu vai trò, ngữ cảnh, hàm thư viện bị cấm, yêu cầu trình bày thuật toán & giả định trước khi sinh mã. | `prompts.md` / `PROMPT_LOG.md` |
| **4** | **Sinh mã theo bước nhỏ** | Sinh từng hàm/module nhỏ độc lập thay vì sinh cả dự án một lần; giữ commit nhỏ, rõ ràng. | Mã nguồn trong `src/` + commit nhỏ |
| **5** | **Đọc – Hiểu – Giải thích** | Sinh viên đọc từng dòng, yêu cầu AI giải thích đoạn phức tạp, tự diễn đạt lại bằng lời của mình và đối chiếu từng dòng với công thức toán. | Ghi chú giải thích / `analysis.md` |
| **6** | **Kiểm chứng độc lập** | Chạy `pytest`: kiểm thử điểm (đáp án tay), kiểm thử đối chiếu thư viện, kiểm thử tính chất (property-based), kiểm thử biên và sai số số học. | Báo cáo test (`pytest` PASS) |
| **7** | **Gỡ lỗi và lặp có kiểm soát** | Khi FAIL: thu thập traceback, đầu vào tối thiểu tái hiện lỗi (MRE), kết quả kỳ vọng vs thực tế; tìm nguyên nhân gốc trước khi viết prompt sửa lỗi và quay lại Bước 3. | Mục gỡ lỗi 8 trường trong `PROMPT_LOG.md` |
| **8** | **Tái cấu trúc & Tài liệu hóa** | Chuẩn hóa tên hàm/biến, loại mã lặp, bổ sung docstring, ví dụ chạy, `README.md`, đảm bảo chạy toàn bộ test bằng một lệnh duy nhất. | Mã cuối sạch + `README.md` |
| **9** | **Phản tư** | Trả lời các câu hỏi phản biện của chương; tổng kết AI sai ở đâu, prompt nào hiệu quả, bài học toán học & số học rút ra. | `analysis.md` + `reflection.pdf` |

---

## 2. Vì sao thứ tự các bước phải sắp xếp như vậy?

1. **Bước 1 (Đặc tả) & Bước 2 (Oracle) PHẢI đi trước Bước 3 (Prompt) và Bước 4 (Sinh mã):**
   - Nếu hỏi AI sinh mã ngay khi chưa có đặc tả và Oracle, người học rất dễ rơi vào bẫy **thiên kiến xác nhận (confirmation bias)** — thấy code chạy ra số đẹp là tin ngay, hoặc để AI tự viết test "khớp ngược" với chính lỗi sai trong code của nó (tautological test).
   - Chốt Oracle trước (nhất là nghiệm tính tay và bất biến toán học) buộc mã sinh ra phải phục vụ toán học, không phải ngược lại.
2. **Bước 5 (Đọc – Hiểu) đặt TRƯỚC Bước 6 (Kiểm chứng) và Bước 8 (Hoàn thiện):**
   - Nhiều lỗi toán học tinh vi (như nhầm quy ước hàng/cột của ma trận chuyển cơ sở $P(B \to S)$, dùng Classical Gram–Schmidt trên dữ liệu điều kiện xấu, hay tiêu chí dừng theo bước nhảy $\|x_{k+1}-x_k\|$ thay vì $\|\nabla f\|$) chỉ bị lộ rõ khi đọc kỹ logic từng dòng trước và song song với chạy test.
   - Đáp ứng nguyên tắc cốt lõi của học phần: *"Mã chạy được nhưng sinh viên không giải thích được sẽ không được tính điểm."*
3. **Bước 7 (Gỡ lỗi) phải quay vòng về Bước 3 (Prompt) thay vì sửa mù tại Bước 4:**
   - Khi phát hiện lỗi (ví dụ tràn số `erf` ở $|z|>3.5$ ở Ch.4 hoặc dừng sớm GD+momentum ở Ch.5), phải bổ sung nguyên nhân gốc và ràng buộc mới vào ngữ cảnh prompt rồi mới sinh bản sửa — tránh tình trạng AI vá chắp vá làm hỏng chỗ khác.
4. **Bước 8 (Tái cấu trúc) luôn đi sau khi test đã xanh (Bước 6) và trước Phản tư (Bước 9):**
   - Có bộ test tự động bảo vệ giúp tái cấu trúc an toàn (regression safety), và chỉ sau khi hoàn thiện cả mã lẫn kiểm thử mới đủ số liệu thực tế để phản tư khách quan ở Bước 9.

---

## 3. Bốn "Cổng chất lượng" (Quality Gates) KHÔNG ĐƯỢC BỎ QUA

| Cổng | Vị trí | Điều kiện bắt buộc để đi tiếp | Rủi ro nếu bỏ qua |
|---|---|---|---|
| **QG1 – Cổng Đặc tả & Oracle** | Sau Bước 2 | Có `spec.md` nêu rõ công thức, miền đầu vào, trường hợp biên và ít nhất 2 Oracle độc lập (1 tính tay/bất biến + 1 thư viện chuẩn). | AI đoán sai quy ước ký hiệu (hàng/cột, `ddof=0/1`, bố trí Jacobian) mà không ai phát hiện. |
| **QG2 – Cổng Hiểu mã** | Sau Bước 5 | Thành viên phụ trách đọc hết mã, giải thích được từng bước thuật toán tương ứng công thức toán và xác nhận không dùng hàm thư viện bị cấm. | Vi phạm quy định học phần (trừ 50% điểm vấn đáp), lọt "ảo giác" công thức hoặc hàm thư viện tắt. |
| **QG3 – Cổng Kiểm chứng** | Sau Bước 6 | 100% unit test + property test + biên PASS; sai số đạt ngưỡng đã cam kết; mọi lần FAIL đều được phân tích nguyên nhân gốc qua Bước 7. | Mã chạy được trên ví dụ dễ nhưng sai ngầm trên ma trận suy biến, $n$ lớn hoặc dữ liệu lệch. |
| **QG4 – Cổng Definition of Done** | Sau Bước 8 | Thỏa mọi mục trong [`checklist.md`](checklist.md): chạy kiểm thử toàn kho bằng 1 lệnh `pytest`, có `PROMPT_LOG.md` trung thực (kể cả lỗi AI) và `analysis.md`. | Thiếu bằng chứng quá trình (−30% điểm chương) hoặc mã không tái lập được trên máy giảng viên. |
