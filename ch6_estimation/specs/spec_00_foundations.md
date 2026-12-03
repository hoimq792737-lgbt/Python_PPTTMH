## Bài 6.0. Các thuật toán nền tảng kế thừa Chương 1, 3, 5 (`foundations_ch1_3_5.py`)

### 1. Công thức & Mục đích
Để đảm bảo tính tự chủ không phụ thuộc hàm thư viện nhanh (`np.linalg.inv`, `scipy.optimize`):
- **Chương 1 — Nghịch đảo ma trận Gauss–Jordan (`gauss_jordan_inverse`)**: Biến đổi sơ cấp hàng có chọn phần tử trụ lớn nhất theo cột (partial pivoting) trên ma trận ghép $[A \mid I_d] \to [I_d \mid A^{-1}]$. Ném `ValueError` nếu ma trận suy biến ($|\text{pivot}| \le 10^{-12}$).
- **Chương 3 — Gradient sai phân trung tâm (`numerical_gradient`)**:
  $$\frac{\partial f(\theta)}{\partial \theta_j} \approx \frac{f(\theta + h e_j) - f(\theta - h e_j)}{2h}, \quad h = 10^{-6}$$
- **Chương 5 — Gradient Ascent / Descent có tìm kiếm bước nhảy Armijo (`gradient_ascent`, `gradient_descent`)**: Cực đại hóa hàm log-hợp lý $\ell(\theta)$ hoặc cực tiểu hóa hàm mất mát bình phương OLS $L(\beta)$.
