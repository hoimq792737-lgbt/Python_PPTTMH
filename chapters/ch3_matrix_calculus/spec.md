# Đặc tả (spec) – Chương 3: Giải tích Ma trận

> Đặc tả theo Phụ lục 9.4 cho `chapters/ch3_matrix_calculus/`, kết hợp các script ký hiệu SymPy gốc (`src/ch3.py`, `src/bt.py`, `src/cthuc.py`, `src/ch3_formulas_sympy.py`, `src/sympy_extrema_demo.py`) với module tính toán số & kiểm chứng chuẩn hóa (`src/matrix_calculus.py`).

## 1. Quy ước bố trí đạo hàm (Denominator Layout — Giáo trình 3.10)
- Hàm vô hướng $f: \mathbb{R}^n \to \mathbb{R}$: $\nabla f(x) \in \mathbb{R}^n$ (vector cột $n \times 1$, trả mảng 1D `shape (n,)`).
- Hàm vector $f: \mathbb{R}^m \to \mathbb{R}^n$: ma trận đạo hàm $\nabla_x f(x) \in \mathbb{R}^{m \times n}$ với phần tử $(i, j) = \frac{\partial f_j}{\partial x_i}$ (hàng = biến vào, cột = thành phần hàm ra).
- Quy tắc chuỗi: $\nabla_x g(f(x)) = \nabla_x f(x) \cdot \nabla_f g(f(x))$.
- Quy tắc tích: $\nabla_x \big(f(x)^T g(x)\big) = \nabla_x f(x)\cdot g(x) + \nabla_x g(x)\cdot f(x)$.

## 2. Danh mục hàm & Yêu cầu cài đặt
| Nhóm yêu cầu (Đề bài Mục 4 – Chương 3) | Hàm thực hiện (`src/matrix_calculus.py`) | Kiểm thử (`tests/test_ch3_matrix_calculus.py`) |
|---|---|---|
| 1. Đạo hàm số tiến $O(\delta)$ & trung tâm $O(\delta^2)$, khảo sát theo $\delta$ | `numerical_gradient_forward`, `numerical_gradient_central`, `benchmark_delta_errors` | `test_forward_vs_central_convergence_and_roundoff` |
| 2. Jacobian & Hessian tính bằng số | `numerical_jacobian`, `numerical_hessian` | `test_lecture_example1_grad_hess_and_sympy_oracle` |
| 3. Bảng 10 công thức đạo hàm giải tích (`a^Tx`, `Ax`, `x^TAx`, `‖Ax−b‖²`, `tr(AX)`, `tr(X^TAX)`, `a^TXb`, `‖X‖_F²`, `det X`, `‖AX−B‖_F²`) | `build_derivative_table`, `numerical_gradient_matrix` | `test_derivative_table_10_formulas` |
| 4. Quy tắc chuỗi & Quy tắc tích trên đề mẫu bài giảng | `numerical_jacobian`, `numerical_gradient_central` | `test_lecture_example2_chain_rule_and_example3_product_rule` |
| 5. Khai triển Taylor bậc 1 & bậc 2 hàm 2 biến | `taylor_2d_approx` (+ Taylor 1D trong `src/cthuc.py`) | `test_taylor_2d_order1_and_order2_decay` |
| 6. Hai bài tự đặt (hàm ma trận 3×3 + Ridge/Logistic ML) | `solve_custom_basic_matrix_fn`, `solve_custom_ml_ridge_and_logistic` | `test_custom_problems_and_edge_cases` |

## 3. Ràng buộc, Trường hợp biên & Tiêu chí xong (Definition of Done)
- **Ràng buộc:** Không dùng `torch.autograd`/`jax.grad`; không sửa mảng đầu vào tại chỗ (`copy=True`); `delta <= 0` phải ném `ValueError`.
- **Trường hợp biên:** $n = 1$, $x = [0]$, hàm trả kiểu `int`, $\delta \le 0$, $\delta$ cực nhỏ ($10^{-12}$) gây tăng sai số làm tròn, hướng bất đối xứng khi kiểm Taylor bậc 2 trên hàm điều hòa.
- **Oracle:** SymPy (`sp.diff`, `sp.hessian`), công thức giải tích đóng, tốc độ giảm sai số $O(\delta)$ vs $O(\delta^2)$ và $O(h^2)$ vs $O(h^3)$.
- **Definition of Done:** Sai số tương đối `< 1e-6` trên toàn bộ bảng 10 công thức & 2 bài tự đặt; 6/6 test trong `pytest chapters/ch3_matrix_calculus/tests/` đạt PASS.
