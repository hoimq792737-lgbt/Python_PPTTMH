# Prompt Log – Chương 5

> Nhóm cần thay phần dưới đây bằng prompt và phản hồi AI thực tế đã sử dụng.

## Prompt 1 – Sinh hàm
Hãy viết hàm Python giải bài toán quy hoạch tuyến tính bằng scipy.optimize.linprog.
Nêu rõ biến, hàm mục tiêu, ràng buộc và tạo test độc lập.

## Prompt 2 – Giải thích
Giải thích từng bước cách kiểm tra tính lồi bằng Hessian và nêu giới hạn của
việc chỉ kiểm tra tại một điểm.

## Prompt 3 – Gỡ lỗi / phản biện
Kiểm tra xem mô hình vận tải đã bảo đảm tổng cung bằng tổng cầu chưa.
Nếu chưa cân bằng thì phải xử lý điểm phát/thu giả như thế nào?

## Ghi nhận câu trả lời chưa tốt
Nhóm cần ghi lại ít nhất một câu trả lời AI sai hoặc chưa tốt, cách phát hiện,
và cách sửa sau khi đối chiếu lý thuyết hoặc chạy test.


---

## Nhật ký lỗi phát hiện khi rà soát (phiên làm việc với Claude)

> Lưu ý: nhóm vẫn cần ghi thêm các prompt thật đã dùng để sinh mã ban đầu.

### [Ch5-R1] Gradient descent dừng sớm khi dùng backtracking + momentum
- Phát hiện bằng: chạy thử lr=0.2, momentum=0.9, backtracking → dừng sau 3 vòng ở x=(2, -1.68), f=0.92 (nghiệm đúng (2, -1)).
- Nguyên nhân: điều kiện dừng theo độ dài bước ‖x_new − x‖; khi backtracking co alpha về ~1e-10 thì bước nhỏ nhưng chưa hội tụ. Backtracking cũng chỉ kiểm tra f giảm (chưa phải Armijo) và hướng momentum có thể không còn là hướng giảm.
- Cách sửa: dừng theo ‖∇f‖ < tol, dùng điều kiện Armijo, reset velocity nếu g·v ≤ 0, thêm cờ `converged`.
- Test: `test_gd_backtracking_does_not_stop_early`.
- Bài học: không dùng độ dài bước làm tiêu chí hội tụ; luôn in chuẩn gradient.

### [Ch5-R2] Kiểm tra Hessian tại một điểm cho kết luận sai
- Phát hiện bằng: f = sin(x) + y² có Hessian bán xác định dương tại x = 4, 5 nhưng không dương tại x = 0.5.
- Cách sửa: `convexity_hessian_scan` quét 200 điểm, báo trị riêng nhỏ nhất và điểm xấu nhất.
- Test: `test_hessian_scan_many_points`.

### [Ch5-R3] Thông báo "đã kiểm tra ràng buộc" nhưng không có code kiểm tra
- Cách sửa: thêm `check_feasibility` (độc lập với linprog), gọi trong `solve_linear_program`, `solve_cutting_stock` và hiển thị trên UI.
- Test: `test_check_feasibility_detects_violation`, `test_transportation_optimal_value_by_hand`.

### [Ch5-R4] Logistic Regression chưa hội tụ
- Phát hiện bằng: đối chiếu `scipy.optimize.minimize`: GD 1500 vòng cho w=(-7.18, 2.91), nghiệm tối ưu w=(-8.20, 3.28).
- Cách sửa: dừng theo chuẩn gradient (cần ~4600 vòng với lr=0.5), báo `converged`, `grad_norm`.
- Test: `test_logistic_converges_and_matches_scipy`.

### [Ch5-R5] Lỗi của chính phiên rà soát (AI tự kiểm sai)
- Khi đối chiếu Lagrange (c ≠ 0) bằng SLSQP mặc định, scipy trả (-0.5, 1.5) khác code (-0.25, 1.25). Kiểm tra lại bằng điều kiện KKT thì code đúng, SLSQP chưa hội tụ do tol mặc định.
- Bài học: oracle số cũng có thể sai; kiểm bằng điều kiện tối ưu (KKT) và siết tol.
- Test: `test_lagrange_with_linear_term_satisfies_kkt`.
