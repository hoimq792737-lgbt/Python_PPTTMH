# Prompts – Chương 5

> Đây là bản rút gọn. Nhật ký đầy đủ và các lỗi đã sửa nằm trong `PROMPT_LOG.md`.
> **Cần bổ sung:** các prompt thật đã dùng để sinh mã ban đầu.

## Prompt 1 – Rà soát bài làm (AI chỉ ra lỗi)
- Prompt: "đây là nội dung phần bài làm chương 5 của mình, hãy kiểm tra và coi thử coi có bị sai ở đâu không, thiếu ở phần nào và phải bổ sung những gì"
- Kết quả: tìm ra GD dừng sai khi dùng backtracking + momentum, LaTeX vỡ trong giao diện, Hessian chỉ kiểm tra một điểm, logistic chưa hội tụ.
- Kiểm chứng: chạy lại bằng code, so với nghiệm tính tay và scipy; thêm test hồi quy.

## Prompt 2 – Sửa lỗi
- Prompt: "chỉ sửa lỗi thôi ko nhất thiết phải sửa hết thành 1 bài mới đâu"
- Kết quả: vá đúng các lỗi đã nêu, giữ nguyên cấu trúc; 27 test pass.

## Trường hợp AI làm sai
- AI kiểm Lagrange bằng SLSQP mặc định và nhận kết quả khác code; kiểm lại bằng điều kiện KKT thì code đúng, SLSQP chưa hội tụ. Bài học: oracle số cũng có thể sai.
